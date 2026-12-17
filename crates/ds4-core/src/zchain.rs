//! DeepSeek V4.1 zchain: the ② anti-repair / ③ post-train / ④ over-refusal
//! calibration sidecar session tables, merged the way the engine merges them
//! at load.
//!
//! Source of truth is the C engine at `fodelf/YoungAi`: ②+③ from commit
//! `3946dbc` and the ④ (`--posttrain-cal`) extension from branch `qianwen`
//! commit `ec2a371`:
//!
//! - `core_v41_amp.c:238-266` (`ec2a371`) `v41_gr_load`: per layer, `acc`
//!   starts at 1 and every present `gr_Lnn.bin` multiplies into it (②, then
//!   ③, then ④); a layer with at least one source gets one override table.
//!   Setting directories separately would silently keep only the last - the
//!   product must be formed on the host first.
//! - `core_v41_amp.c:108-128` / `:362` `v41_rb_load`: router biases come from
//!   the ② directory only, and the device table is process-wide: every load
//!   starts by unloading all of it (`core_v41_state.c:80`).
//! - `core_v41_amp.c:354-419` (`ec2a371`) `v41_amp_load`: the `base.fnv` gate
//!   runs first for ③ (`:360`) and ④ (`:361`) against ②, then rb, then the
//!   gains, then the low-rank pair. β (`--zchain-scale`, default 1.0,
//!   non-positive clamped to 1.0 by `core_v41_api.c:122`) scales the ② A
//!   matrix only - it is the anti-repair step knob, ③ and ④ are separate.
//! - `core_v41_amp.c:367-380` (`ec2a371`): when multiple directories carry an
//!   amp file for the same layer they are concatenated by rank in ②, ③, ④
//!   order: `y += x·[B₂|B₃|B₄]·[A₂;A₃;A₄]`. A rank sum above 8192 is refused
//!   (`:376-377`).
//! - `core_v41_amp.c:408-412`: gains or biases without any amp file are a
//!   legal plugin shape; nothing at all in any directory is a refusal.
//! - `core_v41_state.c:80-89` (`ec2a371`): no directory at all is the naked
//!   base - no refusal, but the process-wide tables are still cleared.
//! - `core_v41_api.c:109-116` (`ec2a371`): `--posttrain-cal off` or `none`
//!   disables ④ (normalizes to `None`).

use std::path::{Path, PathBuf};

use crate::sidecar::{
    check_base_fnv, AmpSidecar, BaseFingerprint, GrSidecar, RbSidecar, SidecarError, AMP_MAX_RANK,
};

/// The model geometry the sidecar headers are checked against
/// (`v41_gr_accum_layer`'s header test, `core_v41_amp.c:46-48`).
#[derive(Debug, Clone, Copy)]
pub struct ZchainGeom {
    pub n_layer: u32,
    pub n_expert: u32,
    pub n_embd: u32,
}

/// One layer's merged gain factors: the product of every present source (②×③×④).
#[derive(Debug)]
pub struct GrMerge {
    pub from2: bool,
    pub from3: bool,
    pub from4: bool,
    /// `n_expert * n_embd` factors, the table the device override wants.
    pub factor: Vec<f32>,
}

/// One layer's merged low-rank correction, rows concatenated ② then ③ then ④.
#[derive(Debug)]
pub struct AmpMerge {
    /// Rows contributed by ②; the first `k2` rows of `a`/`b`.
    pub k2: u32,
    /// Rows contributed by ③.
    pub k3: u32,
    /// Rows contributed by ④.
    pub k4: u32,
    /// Storage type of each source (0 = that directory had no file).
    pub typ2: i32,
    pub typ3: i32,
    pub typ4: i32,
    /// `[k2 + k3 + k4][n_embd]` row-major, ② rows first, then ③, then ④.
    /// β scaled ②'s rows only.
    pub a: Vec<f32>,
    pub b: Vec<f32>,
}

impl AmpMerge {
    pub fn k(&self) -> u32 {
        self.k2 + self.k3 + self.k4
    }
}

/// Normalize `--posttrain-cal DIR|off|none` (`core_v41_api.c:109-112` at
/// `ec2a371`): `"off"`, `"none"`, or an empty string disables ④ (`None`).
pub fn normalize_posttrain_cal(dir: Option<&str>) -> Option<&str> {
    dir.filter(|d| !d.is_empty() && *d != "off" && *d != "none")
}

/// The merged session tables of one load. Load-time data: the caller hands
/// `gr`/`rb`/`amp` to the device and can drop the struct.
#[derive(Debug)]
pub struct V41Zchain {
    pub geom: ZchainGeom,
    /// The effective β after the non-positive clamp.
    pub beta: f32,
    /// The ③ `base.fnv` verdict (`Absent` when there is no ③ directory).
    pub base: BaseFingerprint,
    /// The ④ `base.fnv` verdict (`Absent` when there is no ④ directory).
    pub base_cal: BaseFingerprint,
    pub gr: Vec<Option<GrMerge>>,
    pub rb: Vec<Option<Vec<f32>>>,
    pub amp: Vec<Option<AmpMerge>>,
}

impl V41Zchain {
    /// C `v41_state_plugins` + `v41_amp_load` (`core_v41_state.c:78-90`,
    /// `core_v41_amp.c:354-419` at `ec2a371`): `Ok(None)` is the naked base
    /// (no directory given; the caller must still clear the process-wide
    /// tables). With at least one directory, the `base.fnv` gate runs for ③
    /// and ④ before anything is read, a broken file refuses the whole load,
    /// and an empty plugin is refused at the end.
    pub fn load(
        zchain: Option<&Path>,
        posttrain: Option<&Path>,
        posttrain_cal: Option<&Path>,
        geom: ZchainGeom,
        beta: f32,
    ) -> Result<Option<Self>, SidecarError> {
        if zchain.is_none() && posttrain.is_none() && posttrain_cal.is_none() {
            return Ok(None);
        }
        // The ③/④-alone note comes from the state attach, before the gate
        // (core_v41_state.c:82-84 at ec2a371), so a refusal still warns.
        warn_posttrain_alone(zchain, posttrain, posttrain_cal);
        let beta = if beta > 0.0 { beta } else { 1.0 };
        let base = match posttrain {
            Some(pt) => check_base_fnv(pt, zchain, geom.n_layer)?,
            None => BaseFingerprint::Absent,
        };
        let base_cal = match posttrain_cal {
            Some(cal) => check_base_fnv(cal, zchain, geom.n_layer)?,
            None => BaseFingerprint::Absent,
        };

        let nl = geom.n_layer as usize;
        let mut gr = Vec::with_capacity(nl);
        let mut rb = Vec::with_capacity(nl);
        let mut amp = Vec::with_capacity(nl);
        for il in 0..geom.n_layer {
            gr.push(merge_gr(zchain, posttrain, posttrain_cal, geom, il)?);
            rb.push(match zchain {
                Some(d) => RbSidecar::read(&d.join(format!("rb_L{il:02}.bin")), geom.n_expert)?
                    .map(|r| r.bias),
                None => None,
            });
            amp.push(merge_amp(zchain, posttrain, posttrain_cal, geom, il, beta)?);
        }

        let n_gr = gr.iter().filter(|g| g.is_some()).count();
        let n_rb = rb.iter().filter(|r| r.is_some()).count();
        let n_amp = amp.iter().filter(|a| a.is_some()).count();
        if n_amp == 0 && n_gr == 0 && n_rb == 0 {
            return Err(SidecarError::Empty);
        }
        Ok(Some(Self {
            geom,
            beta,
            base,
            base_cal,
            gr,
            rb,
            amp,
        }))
    }

    pub fn n_gr_layers(&self) -> u32 {
        self.gr.iter().filter(|g| g.is_some()).count() as u32
    }

    pub fn n_rb_layers(&self) -> u32 {
        self.rb.iter().filter(|r| r.is_some()).count() as u32
    }

    pub fn n_amp_layers(&self) -> u32 {
        self.amp.iter().filter(|a| a.is_some()).count() as u32
    }

    /// The rank range over the amp layers, for the scratch tensor sizing
    /// (`st->ampT`, `core_v41_amp.c:265`).
    pub fn k_range(&self) -> Option<(u32, u32)> {
        let ks: Vec<u32> = self.amp.iter().flatten().map(|a| a.k()).collect();
        Some((*ks.iter().min()?, *ks.iter().max()?))
    }
}

/// The ③/④-alone note (`core_v41_state.c:82-84` at `ec2a371`): ③ and ④ were
/// solved on the ①+② state, so this combination is not the verdict state.
/// Warned once per process, exactly like the engine.
fn warn_posttrain_alone(
    zchain: Option<&Path>,
    posttrain: Option<&Path>,
    posttrain_cal: Option<&Path>,
) {
    use std::sync::Once;
    static ONCE: Once = Once::new();
    if zchain.is_none() && (posttrain.is_some() || posttrain_cal.is_some()) {
        ONCE.call_once(|| {
            eprintln!(
                "ds4: post-train/cal sidecar without the anti-repair directory: it was solved \
                 on that state, this combination is not the verdict state"
            );
        });
    }
}

/// C `v41_gr_load`'s inner loop (`core_v41_amp.c:238-266` at `ec2a371`):
/// `acc = 1`, then every present source multiplies in (②, then ③, then ④).
/// `None` = none of the directories has the layer's file.
fn merge_gr(
    zchain: Option<&Path>,
    posttrain: Option<&Path>,
    posttrain_cal: Option<&Path>,
    geom: ZchainGeom,
    il: u32,
) -> Result<Option<GrMerge>, SidecarError> {
    let mut acc: Option<Vec<f32>> = None;
    let mut from2 = false;
    let mut from3 = false;
    let mut from4 = false;
    let multiply = |acc: &mut Option<Vec<f32>>, factor: Vec<f32>| match acc {
        Some(a) => {
            for (x, f) in a.iter_mut().zip(factor) {
                *x *= f;
            }
        }
        None => *acc = Some(factor),
    };
    if let Some(d) = zchain {
        if let Some(src) = GrSidecar::read(
            &d.join(format!("gr_L{il:02}.bin")),
            geom.n_expert,
            geom.n_embd,
        )? {
            multiply(&mut acc, src.factor);
            from2 = true;
        }
    }
    if let Some(d) = posttrain {
        if let Some(src) = GrSidecar::read(
            &d.join(format!("gr_L{il:02}.bin")),
            geom.n_expert,
            geom.n_embd,
        )? {
            multiply(&mut acc, src.factor);
            from3 = true;
        }
    }
    if let Some(d) = posttrain_cal {
        if let Some(src) = GrSidecar::read(
            &d.join(format!("gr_L{il:02}.bin")),
            geom.n_expert,
            geom.n_embd,
        )? {
            multiply(&mut acc, src.factor);
            from4 = true;
        }
    }
    Ok(acc.map(|factor| GrMerge {
        from2,
        from3,
        from4,
        factor,
    }))
}

/// C `v41_amp_load`'s amp loop (`core_v41_amp.c:367-380` at `ec2a371`): ② with
/// β on its A matrix, then ③ and ④ with 1.0, rows concatenated ② then ③ then
/// ④; the rank sum is capped at `AMP_MAX_RANK`.
fn merge_amp(
    zchain: Option<&Path>,
    posttrain: Option<&Path>,
    posttrain_cal: Option<&Path>,
    geom: ZchainGeom,
    il: u32,
    beta: f32,
) -> Result<Option<AmpMerge>, SidecarError> {
    let read = |dir: Option<&Path>| -> Result<Option<AmpSidecar>, SidecarError> {
        match dir {
            Some(d) => AmpSidecar::read(&d.join(format!("amp_L{il:02}.bin")), geom.n_embd),
            None => Ok(None),
        }
    };
    // Read in ② -> ③ -> ④ order: a broken file in an earlier directory stops
    // before later directories are touched (`core_v41_amp.c:371-374`).
    let mut a2 = read(zchain)?;
    let a3 = read(posttrain)?;
    let a4 = read(posttrain_cal)?;
    let (k2, k3, k4) = (
        a2.as_ref().map_or(0, |s| s.k),
        a3.as_ref().map_or(0, |s| s.k),
        a4.as_ref().map_or(0, |s| s.k),
    );
    let k = k2.saturating_add(k3).saturating_add(k4);
    if k == 0 {
        return Ok(None);
    }
    if k > AMP_MAX_RANK {
        return Err(SidecarError::RankOver {
            layer: il,
            k2,
            k3,
            k4,
        });
    }
    if beta != 1.0 {
        if let Some(s) = a2.as_mut() {
            for v in s.a.iter_mut() {
                *v *= beta;
            }
        }
    }
    let (typ2, typ3, typ4) = (
        a2.as_ref().map_or(0, |s| s.typ),
        a3.as_ref().map_or(0, |s| s.typ),
        a4.as_ref().map_or(0, |s| s.typ),
    );
    let mut a = Vec::with_capacity(k as usize * geom.n_embd as usize);
    let mut b = Vec::with_capacity(k as usize * geom.n_embd as usize);
    for s in [a2, a3, a4].into_iter().flatten() {
        a.extend_from_slice(&s.a);
        b.extend_from_slice(&s.b);
    }
    Ok(Some(AmpMerge {
        k2,
        k3,
        k4,
        typ2,
        typ3,
        typ4,
        a,
        b,
    }))
}

/// Convenience for the CLI/server flag triple (② `--zchain`, ③ `--posttrain`,
/// ④ `--posttrain-cal DIR|off|none`).
pub fn load_dirs(
    zchain: Option<&str>,
    posttrain: Option<&str>,
    posttrain_cal: Option<&str>,
    geom: ZchainGeom,
    beta: f32,
) -> Result<Option<V41Zchain>, SidecarError> {
    let z = zchain.filter(|d| !d.is_empty()).map(PathBuf::from);
    let p = posttrain.filter(|d| !d.is_empty()).map(PathBuf::from);
    let c = normalize_posttrain_cal(posttrain_cal).map(PathBuf::from);
    V41Zchain::load(z.as_deref(), p.as_deref(), c.as_deref(), geom, beta)
}
