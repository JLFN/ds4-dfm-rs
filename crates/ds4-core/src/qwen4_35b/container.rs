//! The Qwen4 hVQ part container: GVQ1 expert matrices linked to GVBC books.
//!
//! A GGUF tensor entry for these types carries only the fourcc type and the
//! logical shape; the byte span lives in the GVQ1 header at the tensor offset.
//! This reader fills `TensorInfo::bytes` from that header, links each matrix
//! to its part-local book through `qwen4exp.codebooks`, and checks the part is
//! one contiguous payload. The header layout is the emitter's
//! (`vq-gguf` `crates/vq-gguf/src/gvq1.rs`): 128 bytes, canonical offsets at
//! 32/40/48/56, gains at 128, a 12-bit row stream, and for k=8192 a 13th-bit
//! plane at `align(main_end)`.
//!
//! The payload digest at bytes 96..128 is not re-hashed at load: the release's
//! `files.json` already binds the part bytes, and a 9.4 GiB SHA-256 pass would
//! delay every open. The cheap book digest at 64..96 is checked.

use std::collections::{HashMap, HashSet};

use sha2::{Digest, Sha256};

use crate::gguf::GgufFile;
use crate::tensors::{align_up, TensorError, TensorInfo};

const GVBC: u32 = 0x4756_4342;
const GVQ1: u32 = 0x4756_5138;
const HEADER: u64 = 128;
const VECTOR: u8 = 8;
const K: u32 = 8192;
const BITS: u8 = 13;
const ALIGN: u64 = 128;
const BOOK_BYTES: u64 = 65_536;

fn fail(reason: &'static str) -> TensorError {
    TensorError::Qwen4Hvq(reason)
}

fn u32_at(data: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(data[off..off + 4].try_into().unwrap())
}

fn u64_at(data: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(data[off..off + 8].try_into().unwrap())
}

fn span(data: &[u8], off: u64, len: u64) -> Result<&[u8], TensorError> {
    let start = usize::try_from(off).map_err(|_| TensorError::Overflow)?;
    let len = usize::try_from(len).map_err(|_| TensorError::Overflow)?;
    let end = start.checked_add(len).ok_or(TensorError::Overflow)?;
    data.get(start..end).ok_or(TensorError::OutsideFile)
}

fn zeros(data: &[u8], from: u64, to: u64) -> Result<(), TensorError> {
    if from > to {
        return Err(fail("reversed padding span"));
    }
    if span(data, from, to - from)?.iter().any(|b| *b != 0) {
        return Err(fail("nonzero padding"));
    }
    Ok(())
}

/// The book id and the byte spans of one GVQ1 matrix, checked against its
/// tensor entry. `size` is the container's own padded length.
struct Matrix {
    book: u32,
    rows: u64,
    main: u64,
    plane: u64,
    size: u64,
}

fn matrix(data: &[u8], tensor: &TensorInfo) -> Result<Matrix, TensorError> {
    let h = span(data, tensor.abs_offset, HEADER)?;
    let rows = u64::from(u32_at(h, 8));
    let cols = u64::from(u32_at(h, 12));
    if &h[..4] != b"GVQ1"
        || h[4..6] != [1, 0]
        || h[6] != BITS
        || h[7] != VECTOR
        || u32_at(h, 16) != K
        || u32_at(h, 20) != 1
        || u32_at(h, 28) != 0
        || rows == 0
        || cols == 0
        || cols % 64 != 0
        || tensor.ndim != 2
        || tensor.dim[..2] != [cols, rows]
    {
        return Err(fail("invalid GVQ1 header/shape"));
    }
    let elems = rows.checked_mul(cols).ok_or(TensorError::Overflow)?;
    let main = align_up(HEADER + 2 * rows, ALIGN);
    let main_end = main
        .checked_add(elems / 16 * 3)
        .ok_or(TensorError::Overflow)?;
    // The 13th-bit plane has its own row stride (cols/64).
    let plane = align_up(main_end, ALIGN);
    let end = plane.checked_add(elems / 64).ok_or(TensorError::Overflow)?;
    let size = align_up(end, ALIGN);
    if [u64_at(h, 32), u64_at(h, 40), u64_at(h, 48), u64_at(h, 56)] != [HEADER, main, plane, size] {
        return Err(fail("noncanonical GVQ1 offsets"));
    }
    let payload = span(data, tensor.abs_offset, size)?;
    for gain in span(payload, HEADER, 2 * rows)?.chunks_exact(2) {
        let bits = u16::from_le_bytes(gain.try_into().unwrap());
        if bits == 0 || bits & 0x8000 != 0 || bits & 0x7c00 == 0x7c00 {
            return Err(fail("nonpositive/nonfinite row gain"));
        }
    }
    zeros(payload, HEADER + 2 * rows, main)?;
    zeros(payload, main_end, plane)?;
    zeros(payload, end, size)?;
    Ok(Matrix {
        book: u32_at(h, 24),
        rows,
        main,
        plane,
        size,
    })
}

/// Fill the hVQ part's tensor byte spans and check its container rules.
/// Called from the shared GGUF directory reader for a part whose metadata
/// claims this variant; every other part keeps the generic path.
pub fn validate_part(
    g: &GgufFile,
    tensors: &mut [TensorInfo],
    dir_end: usize,
    data_pos: u64,
) -> Result<(), TensorError> {
    if g.alignment != ALIGN || g.split_count() > 1 {
        return Err(fail("unsupported alignment/split"));
    }
    let bytes = g
        .get_string("qwen4exp.codebooks")
        .ok_or(fail("missing codebook map"))?;
    let value: serde_json::Value =
        serde_json::from_slice(bytes).map_err(|_| fail("invalid codebook map"))?;
    let map = value.as_object().ok_or(fail("invalid codebook map"))?;
    let mut books = HashMap::with_capacity(map.len());
    for (id, name) in map {
        let id: u32 = id.parse().map_err(|_| fail("invalid codebook id"))?;
        let name = name.as_str().ok_or(fail("invalid codebook name"))?;
        if !name.ends_with(".vq_codebook") {
            return Err(fail("invalid codebook name"));
        }
        if books.insert(id, name.to_owned()).is_some() {
            return Err(fail("duplicate codebook id"));
        }
    }
    let book_names: HashSet<&str> = books.values().map(String::as_str).collect();
    let mut names = HashSet::with_capacity(tensors.len());
    let mut matrices = Vec::new();
    for (i, t) in tensors.iter_mut().enumerate() {
        if !names.insert(t.name.clone()) || t.rel_offset % ALIGN != 0 {
            return Err(fail("invalid tensor name/alignment"));
        }
        match t.typ {
            GVBC => {
                if t.ndim != 2
                    || t.dim[..2] != [u64::from(VECTOR), u64::from(K)]
                    || !book_names.contains(t.name.as_str())
                {
                    return Err(fail("invalid GVBC book shape/name"));
                }
                t.bytes = BOOK_BYTES;
                span(g.as_bytes(), t.abs_offset, t.bytes)?;
            }
            GVQ1 => {
                let m = matrix(g.as_bytes(), t)?;
                t.bytes = m.size;
                matrices.push((i, m));
            }
            _ => {
                if t.bytes == 0 {
                    return Err(fail("unsupported tensor type"));
                }
            }
        }
    }

    // One contiguous payload from the directory end to the file end: no gap,
    // no overlap, no trailing bytes. Sorted by offset, which also catches a
    // header claiming a span that swallows the next tensor.
    let mut order: Vec<usize> = (0..tensors.len()).collect();
    order.sort_unstable_by_key(|&i| tensors[i].abs_offset);
    let mut end = data_pos;
    for &i in &order {
        let t = &tensors[i];
        if t.abs_offset != align_up(end, ALIGN) {
            return Err(fail("gap/overlap"));
        }
        zeros(g.as_bytes(), end, t.abs_offset)?;
        end = t
            .abs_offset
            .checked_add(t.bytes)
            .ok_or(TensorError::Overflow)?;
    }
    zeros(g.as_bytes(), dir_end as u64, data_pos)?;
    if end != g.as_bytes().len() as u64 {
        return Err(fail("trailing/missing bytes"));
    }

    // Each matrix's book id resolves inside this part, and the header's
    // codebook digest names the book's bytes. The digest is cheap (65 KiB per
    // book) and catches a mixed or renumbered part.
    let by_name: HashMap<&str, usize> = tensors
        .iter()
        .enumerate()
        .map(|(i, t)| (t.name.as_str(), i))
        .collect();
    let mut digests: HashMap<u32, [u8; 32]> = HashMap::new();
    for (i, m) in matrices {
        let t = &tensors[i];
        let name = books
            .get(&m.book)
            .ok_or(fail("matrix names an unknown book"))?;
        let book = tensors
            .get(
                *by_name
                    .get(name.as_str())
                    .ok_or(fail("missing book tensor"))?,
            )
            .ok_or(fail("missing book tensor"))?;
        if book.typ != GVBC || book.bytes != BOOK_BYTES {
            return Err(fail("matrix book is not a GVBC tensor"));
        }
        let digest = match digests.get(&m.book) {
            Some(d) => *d,
            None => {
                let d: [u8; 32] =
                    Sha256::digest(span(g.as_bytes(), book.abs_offset, BOOK_BYTES)?).into();
                digests.insert(m.book, d);
                d
            }
        };
        let h = span(g.as_bytes(), t.abs_offset, HEADER)?;
        if h[64..96] != digest {
            return Err(fail("GVQ1 codebook digest"));
        }
        // The header spans are already canonical; keep the row stride honest
        // against the matrix's own shape.
        if m.main != align_up(HEADER + 2 * m.rows, ALIGN)
            || m.plane != align_up(m.main + (t.dim[0] * t.dim[1]) / 16 * 3, ALIGN)
            || m.size != align_up(m.plane + (t.dim[0] * t.dim[1]) / 64, ALIGN)
        {
            return Err(fail("GVQ1 row layout"));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spans_stay_inside_the_buffer() {
        let data = [0u8; 8];
        assert!(span(&data, 0, 8).is_ok());
        assert!(span(&data, 1, 8).is_err());
        assert!(zeros(&data, 0, 8).is_ok());
    }
}
