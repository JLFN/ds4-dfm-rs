#!/usr/bin/env python3
"""Replay a Qwen4-35B prefill routing dump against slot-pool policies.

The engine writes the dump when DS4_QWEN4_ROUTE_DUMP names a file: one
record per MoE layer call, in execution order,

    u32 layer, u32 rows, u32 used, rows*used i32 expert ids

Every layer 0 starts a new prefill chunk, so the replay can separate the
first chunk (cold fills) from the steady state (cross-chunk reuse).

Two policies are scored per pool size, because they answer different
questions:

  lru       evict on miss, one slot per (layer, expert); the decode pool's
            current policy carried into prefill.
  fillonly  fill empty slots only, never evict; a miss stays on the
            resident map. What a prefill residency set would do.

A read is one distinct (layer, expert) pair per chunk: the grouped routed
matmul reads each touched expert once per chunk, so the hit fraction is the
share of those reads that a resident slot can serve.

usage:
    ./route_lru_sim.py dump.bin 2730 10240
"""
import struct
import sys
from collections import OrderedDict


def load(path):
    chunks = []
    cur = []
    with open(path, "rb") as f:
        while True:
            hdr = f.read(12)
            if len(hdr) < 12:
                break
            il, rows, used = struct.unpack("<III", hdr)
            raw = f.read(rows * used * 4)
            ids = struct.unpack("<%di" % (rows * used), raw)
            if il == 0 and cur:
                chunks.append(cur)
                cur = []
            cur.append((il, ids, used))
    if cur:
        chunks.append(cur)
    return chunks


def _chunk_reads(chunk):
    """Distinct (layer, expert) keys of a chunk, in first-touch order."""
    seen = set()
    order = []
    for il, ids, _ in chunk:
        for e in ids:
            key = il * 65536 + e
            if key not in seen:
                seen.add(key)
                order.append(key)
    return order


def replay_fillonly(chunks, slots):
    resident = set()
    out = []
    for ci, chunk in enumerate(chunks):
        reads = _chunk_reads(chunk)
        hits = sum(1 for k in reads if k in resident)
        if len(resident) < slots:
            for k in reads:
                if len(resident) >= slots:
                    break
                resident.add(k)
        out.append((ci, len(reads), hits, len(reads) - hits, len(resident)))
    return out


def replay_lru(chunks, slots):
    """Per-assignment LRU, the decode pool's policy at prefill width."""
    lru = OrderedDict()
    out = []
    for ci, chunk in enumerate(chunks):
        hits = misses = 0
        for il, ids, _ in chunk:
            for e in ids:
                key = il * 65536 + e
                if key in lru:
                    lru.move_to_end(key)
                    hits += 1
                else:
                    misses += 1
                    if len(lru) >= slots:
                        lru.popitem(last=False)
                    lru[key] = None
        out.append((ci, hits + misses, hits, misses, len(lru)))
    return out


def replay_lru_chunk(chunks, slots):
    """LRU at chunk granularity: the grouped routed matmul reads each touched
    expert once per chunk, so a pair counts as a hit only when it is still
    resident at its first touch in the chunk. Misses fill and evict LRU."""
    lru = OrderedDict()
    out = []
    for ci, chunk in enumerate(chunks):
        reads = _chunk_reads(chunk)
        hits = misses = 0
        for k in reads:
            if k in lru:
                lru.move_to_end(k)
                hits += 1
            else:
                misses += 1
                if len(lru) >= slots:
                    lru.popitem(last=False)
                lru[k] = None
        out.append((ci, len(reads), hits, misses, len(lru)))
    return out


def show(name, chunks, stats):
    total_h = sum(s[2] for s in stats)
    total_m = sum(s[3] for s in stats)
    steady_h = sum(s[2] for s in stats[1:])
    steady_m = sum(s[3] for s in stats[1:])
    pct = 100.0 * total_h / (total_h + total_m) if total_h + total_m else 0.0
    spct = 100.0 * steady_h / (steady_h + steady_m) if steady_h + steady_m else 0.0
    print(f"  {name:8s} hit {total_h}/{total_h + total_m} ({pct:.1f}%), "
          f"steady {steady_h}/{steady_h + steady_m} ({spct:.1f}%)")
    per = "  ".join(f"c{ci}: {h}/{d}" for ci, d, h, _, _ in stats)
    print(f"    per chunk {per}")


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    chunks = load(sys.argv[1])
    assigns = sum(len(ids) for c in chunks for _, ids, _ in c)
    distinct = {il * 65536 + e for c in chunks for il, ids, _ in c for e in ids}
    print(f"chunks {len(chunks)}, assignments {assigns}, "
          f"distinct pairs {len(distinct)}, "
          f"chunk reads {[len(_chunk_reads(c)) for c in chunks]}")
    sets = [set(_chunk_reads(c)) for c in chunks]
    over = [100.0 * len(sets[i] & sets[i - 1]) / len(sets[i])
            for i in range(1, len(sets))]
    print("  same pairs as previous chunk (%): "
          + " ".join(f"{v:.0f}" for v in over))
    for arg in sys.argv[2:]:
        slots = int(arg)
        print(f"slots {slots}:")
        show("lru", chunks, replay_lru(chunks, slots))
        show("fillonly", chunks, replay_fillonly(chunks, slots))
        show("lru-chunk", chunks, replay_lru_chunk(chunks, slots))


if __name__ == "__main__":
    main()
