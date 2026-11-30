# Measured instruction costs

Cycles per gather, scatter and read-modify-write instruction on the CPUs of the MD-Bench
performance-modeling paper (Intel Granite Rapids, AMD Zen 5c, NVIDIA Grace), measured with
gather-bench `39c6037`.

## What is measured

- Single precision, 32-bit indices (plus 64-bit-index forms on Granite Rapids, see below),
  `KERNEL=intrinsic`, `UNROLL=4`, one core (`taskset -c 0`).
- Every operation loads its own index vector from memory.
- Operations: **gather**, **scatter**, and **read-modify-write** (gather, add, scatter to the
  same indices). On x86, gather is measured both as `vgatherdps` and as `vpgatherdd`.
- Index patterns:
  - **1 line**: all lanes of one instruction in one cache line (`main.c`, `-s 1`)
  - **per lane**: every lane in its own cache line (`main.c`, `-s 16`)
  - **AoS**: x, y, z components of consecutive atoms in an AoS array (`main-md.c`, `-s 1`);
    the three gathers share one index load, cost given per instruction
- **L1**: median over the rows with a working set of at most 32 kB. **L2**: the row closest
  to 480 kB.
- Cycles come from the measured core-cycle columns (`cy/it(meas)`, `cy/gath(meas)`), not
  from wall time, so they hold under turbo. `GHz` is the measured clock of the best run.
- Each configuration runs three times; the tables give the best (lowest) of the three.
  Rows with all lanes active only.

## Intel Xeon 6 6787P (Granite Rapids, `granrap2`), AVX-512, 16 lanes

GCC 13.3.0, measured clock 3.58-3.79 GHz.

| Instruction | Pattern | L1 | L2 |
|---|---|---:|---:|
| `vgatherdps` | 1 line | 8.33 | 9.25 |
| `vgatherdps` | per lane | 10.01 | 22.03 |
| `vgatherdps` | AoS | 7.11 | 8.24 |
| `vpgatherdd` | 1 line | 8.33 | 12.59 |
| `vpgatherdd` | per lane | 10.02 | 28.37 |
| `vpgatherdd` | AoS | 7.12 | 8.25 |
| `vscatterdps` | 1 line | 12.79 | 14.46 |
| `vscatterdps` | per lane | 16.02 | 69.95 |
| `vscatterdps` | AoS | 11.73 | 11.72 |
| read-modify-write | 1 line | 14.29 | 17.31 |
| read-modify-write | per lane | 20.20 | 64.64 |
| read-modify-write | AoS | 13.94 | 14.11 |

### 64-bit-index forms, 8 lanes (Granite Rapids)

`vgatherqps` / `vscatterqps` with ymm data and zmm qword indices, as emitted by ICX for
the MD-Bench half-neighbor-list kernel. Built from a patched copy of
`src/gather_intrinsic.cc` (`~/modeling_raw/gb_v2/patch_qps.py`; not part of the
repository). Each iteration issues two instructions; the values are per instruction.

| Instruction | Pattern | L1 | L2 |
|---|---|---:|---:|
| `vgatherqps` | 1 line | 5.12 | 5.13 |
| `vgatherqps` | per lane | 5.85 | 11.08 |
| `vgatherqps` | AoS | 4.53 | 5.00 |
| `vscatterqps` | 1 line | 8.90 | 10.53 |
| `vscatterqps` | per lane | 8.91 | 34.80 |
| `vscatterqps` | AoS | 7.98 | 8.10 |
| read-modify-write | 1 line | 9.96 | 9.96 |
| read-modify-write | per lane | 11.09 | 32.44 |
| read-modify-write | AoS | 9.88 | 9.86 |

## AMD EPYC 9965 (Zen 5c, Helma node `h32-11`), AVX-512, 16 lanes

GCC 14.2.0, measured clock 3.76 GHz.

| Instruction | Pattern | L1 | L2 |
|---|---|---:|---:|
| `vgatherdps` | 1 line | 13.69 | 15.85 |
| `vgatherdps` | per lane | 13.70 | 23.56 |
| `vgatherdps` | AoS | 13.26 | 15.41 |
| `vpgatherdd` | 1 line | 13.70 | 15.86 |
| `vpgatherdd` | per lane | 13.70 | 23.56 |
| `vpgatherdd` | AoS | 13.25 | 15.41 |
| `vscatterdps` | 1 line | 17.00 | 17.01 |
| `vscatterdps` | per lane | 17.00 | 24.58 |
| `vscatterdps` | AoS | 17.10 | 17.03 |
| read-modify-write | 1 line | 27.75 | 30.75 |
| read-modify-write | per lane | 27.93 | 35.38 |
| read-modify-write | AoS | 27.93 | 31.36 |

### 8-lane forms with 64-bit indices or 64-bit elements (Zen 5c, Helma node `h32-08`)

The forms ICX emits in the MD-Bench half-neighbor-list kernels on Zen 5c, best of three.
`vgatherqps`/`vscatterqps` from `patch_qps.py` (two instructions per iteration, values per
instruction); `vpgatherdq`/`vpscatterdq` and `vpgatherqq`/`vpscatterqq` from a DP copy patched
with `~/modeling_raw/gb_v2/patch_q8.py dq|qq` (one instruction per iteration; 8-byte elements,
so "1 line" holds all 8 lanes and `-s 16` puts each lane in its own line).

| Instruction | Pattern | L1 | L2 (~480 kB) |
|---|---|---|---|
| `vgatherqps` | 1 line | 9.27 | 10.62 |
| `vgatherqps` | per lane | 9.22 | 11.61 |
| `vgatherqps` | AoS | 7.43 | 8.90 |
| `vscatterqps` | 1 line / per lane / AoS | 9.00 / 9.00 / 9.01 | 9.01 / 14.78 / 9.01 |
| `vpgatherdq` | 1 line / per lane / AoS | 7.33 / 7.33 / 7.11 | 9.70 / 9.41 / 8.10 |
| `vpscatterdq` | 1 line / per lane / AoS | 9.01 / 9.01 / 9.01 | 9.01 / 9.16 / 9.01 |
| `vpgatherqq` | 1 line / per lane / AoS | 8.46 / 8.56 / 8.21 | 11.07 / 10.63 / 9.19 |
| `vpscatterqq` | 1 line / per lane / AoS | 9.02 / 9.02 / 9.02 | 9.01 / 9.18 / 9.01 |
| read-modify-write (qps / dq / qq), per lane | | 15.56 / 14.82 / 15.72 | 20.27 / 16.88 / 18.31 |

## NVIDIA Grace (Neoverse V2, `gracesup1`), SVE, 128-bit vectors (4 lanes)

GCC 13.3.0, measured clock 3.24-3.26 GHz. One instruction (`ld1w` gather, `st1w`
scatter) covers both floating-point and integer data.

| Instruction | Pattern | L1 | L2 |
|---|---|---:|---:|
| `ld1w` (gather) | 1 line | 2.76 | 2.72 |
| `ld1w` (gather) | per lane | 2.87 | 6.59 |
| `ld1w` (gather) | AoS | 2.51 | 2.63 |
| `st1w` (scatter) | 1 line | 2.88 | 2.85 |
| `st1w` (scatter) | per lane | 4.13 | 8.39 |
| `st1w` (scatter) | AoS | 3.05 | 3.08 |
| read-modify-write | 1 line | 4.68 | 4.90 |
| read-modify-write | per lane | 5.23 | 11.08 |
| read-modify-write | AoS | 4.81 | 4.90 |

## Observations

- In L1, spreading the lanes over one cache line each raises the gather cost by 20% on
  Granite Rapids, 4% on Grace and not at all on Zen 5c.
- With one line per lane in L2, a gather costs 1.7 (Zen 5c) to 2.3 (Granite Rapids, Grace)
  times its L1 cost, and a Granite Rapids scatter 4.4 times.
- A scatter costs about 1.5 times a gather on Granite Rapids and 1.2 times on Zen 5c; a
  read-modify-write about 1.7 times a gather on Granite Rapids and about the sum of a
  gather and a scatter on Zen 5c.
- On Granite Rapids, an 8-lane `vgatherqps` costs about 60% of a 16-lane `vgatherdps`, so
  per element the 16-lane form is cheaper.
- On Zen 5c, the 8-lane forms cost 7.1-9.3 (gather) and 9.0 (scatter) cycles, about 55-70%
  of the 16-lane `vgatherdps` and `vscatterdps`; again the 16-lane form is cheaper per element.

## How to reproduce

Build lines (per host, in a copy of the repository):

```
make TAG=GCC ISA=avx512 KERNEL=intrinsic DATA_TYPE=SP UNROLL=4 OP=gather   # also OP=scatter, OP=rmw
make TAG=GCC ISA=avx512 KERNEL=intrinsic DATA_TYPE=SP UNROLL=4 OP=gather VARIANT=md
# Grace: ISA=sve
```

Run lines (three repetitions each):

```
taskset -c 0 ./gather-bench-GCC-avx512-intrinsic[-scatter|-rmw] -s 1
taskset -c 0 ./gather-bench-GCC-avx512-intrinsic[-scatter|-rmw] -s 16
taskset -c 0 ./gather-bench-GCC-avx512-intrinsic[-scatter|-rmw]-md -s 1
```

The `vpgatherdd` binaries come from the same build with the gather intrinsic in
`src/gather_intrinsic.cc` replaced by `_mm512_mask_i32gather_epi32` (in the per-host copy).
The measured cycle columns need `perf_event_paranoid <= 2`.

Scripts and raw output (outside this repository):

- `~/modeling_raw/gb_v2/run_gb_v2.sh` (all patterns and operations), `run_gb_v2_qps.sh`
  (64-bit-index forms, Granite Rapids), `run_gb_v2_q8.sh` (all 8-lane forms, Zen 5c; `patch_q8.py`), batch files `run_gb_v2_<host>.sbatch`
- raw output `~/modeling_raw/gb_v2/<host>/`, summary
  `python3 ~/modeling_raw/gb_v2/summarize_gb_v2.py ~/modeling_raw/gb_v2/<host>`
