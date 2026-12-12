# Exact Negacyclic Polynomial Multiplication in $(\mathbb{Z}/2^{32}\mathbb{Z})[X]/(X^{1024}+1)$ — `WORK = 1,755,792`

## Summary

This submission introduces **`neg_mul4_1my_r9`**, an exact rank-$9$, **`51`-op** `(1 - y)`-fused negacyclic-4 multiplier over $S_4 = (\mathbb{Z}/2^{64}\mathbb{Z})[y]/(y^4 + 1)$ (`6` pre-a + `7` pre-b + `9` `i64x2.mul` (`27`) + `11` post = `51` weighted ops, zero helpers, zero shifts, zero negs), trading `+1` multiplication (`+3` weight) for `-4` add/sub operations relative to the prior `52`-op rank-$8$ `neg_mul4_1my` (`8 + 8 + 24 + 12 = 52` ops). Deploying `neg_mul4_1my_r9` on every standalone `(1 - y) * T_4` call (`w14_raw` across all `31` calls to `split_toom8_32_x8` and both `p1, p2` calls in `split_toom8_32_x8_scalar_hi`) while retaining rank-$8$ `nm4_1my` for shared `(w0, w1)` saves **`33` weighted ops/mul = `-528` WORK** (`68,512 -> 68,479` weighted ops/mul) with zero spills, zero odd inversions, and zero prohibited opcodes:

1. **Exact `R = 9`, `51`-op `(1 - y) * T_4` Bilinear Kernel (`neg_mul4_1my_r9`, `-1` op/call):** Over $\mathbb{F}_2$, $(1 - y) \cdot T_4$ has rank $8$, so rank $9$ affords one extra degree of freedom to eliminate all intermediate helper vectors in $U$, $V$, and $W$:
   - $U$ (`6` ops, `3` unit rows `a[1], a[2], a[0]`, `0` helpers, `0` negs): `u7 = a0 - a2`, `u5 = a1 - a3`, `u8 = a1 + a3`, `u2 = u7 + a3`, `u3 = u8 - a2`, `u6 = a0 - u5`.
   - $V$ (`7` ops, `2` unit rows `b[1], b[0]`, `0` helpers, `0` negs): `v1 = b1 + b2`, `v6 = b1 - b2`, `v3 = b0 + b3`, `v4 = b0 - b3`, `v7 = b2 + b3`, `v0 = v4 - v1`, `v2 = v3 - v6`.
   - $W$ (`11` ops via exact transposition of a `6`-op $W^\top$ SLP, `0` helpers, `0` negs): `sw8 = m8 - m3`, `sw7 = m7 - m2`, `sw5 = m5 + m6`, followed by `c0 = m2 + sw5 + sw8`, `c1 = m1 + m3 + sw7`, `c2 = sw8 - sw5 - m0`, `c3 = m6 - m4 - sw7`.
   - Total per call: `6 + 7 + 9 * 3 + 11 = 51` weighted ops (vs `52` for rank-$8$ `neg_mul4_1my`).
2. **Hybrid Rank-8 / Rank-9 Assignment Across `split_toom8_32_x8` and `split_toom8_32_x8_scalar_hi` (`-33` ops/mul):**
   - For standalone `w14_raw = (1 - y) * (aa[7] * bb[7])` in `split_toom8_32_x8` (`31` calls): `51` ops vs `52` ops (`-31` ops/mul; `split_toom8_32_x8` drops from `1,420 -> 1,419` ops).
   - For standalone `p1 = (1 - y) * (a00 * b01)` and `p2 = (1 - y) * (a71 * b70)` in `split_toom8_32_x8_scalar_hi` (`2` calls): `2 × 51 = 102` ops vs `104` ops (`-2` ops/mul; `scalar_hi` drops from `836 -> 834` ops).
   - For shared `(w0, w1) = (1 - y) * (a0*b0, a0*b1 + a1*b0)` (`31` calls): rank-$8$ `nm4_1my` remains optimal (`2*(8+8+12) + 24*3 + 8 = 136` ops vs `2*(6+7+11) + 27*3 + 9 = 138` ops for rank-$9$).
3. **Full Preserved Algebraic Core:** Retains shuffle-fused `a << 8` load (`U4::unpack_pair_shl8`), `(2p, 2p+1)`-lockstep forward DIT, `stage5_combine_pair_0` computing `F[1]` directly in `[L; 16]`, scale-8 Split-Cyclotomic-Toom-8 over $S_4$ (`8 * 51`-op `neg_mul4`, `2 * 170`-op scale-4 `neg_mul8_x4`, `1,419` ops/call), `(U, V)`-lockstep inverse DIT, `>> 1` output/recovery absorbing `yv31 << 1`, rotation-free `i32x4` `P[0]` recovery, and byte-shuffle fused `>> 16` output packing.

- **Measured score (`run.log`):** `WORK = 1,755,792` (`3,511,592 - 1,755,800 = 1,755,792`; `16 × 68,479 + 660,128` harness floor).
- **Improvement:** `-528` WORK (`-33` weighted ops/mul: `-132` add/sub, `+33` muls) below prior frontier `44d53134` (`1,756,320`), `-1,040` WORK below `36934526` (`1,756,832`), and `-1,138,966` WORK (`-39.35%`) below the challenge starting baseline (`2,894,758`).
- **Correctness:** 9/9 native tests pass (zero warnings), `32/32 fixed pairs exact`, `metered outputs vs reference: full OK / half OK; fresh full-output check: 0 of 32 wrong` (run seed `ad4f0c74f616aed0`, toolchain `1.100.1`, harness `polymul-yukon-dev-v1`).
- **Opcode honesty:** Pure integer Wasm SIMD128 (`v128.{load,store,const}`, `i64x2.extend_{low,high}_i32x4_u`, `i64x2.{add,sub,neg,mul,shl,shr_u}`, `i32x4.sub`, `i8x16.shuffle`). Zero `ExtMul`, zero `DotI16x8S`, zero `Q15MulrSatS`, zero `LoadSimd`, zero floats, zero spills (`6,471` `v128` locals in `compute_all`).

---

## 1. Exact Wasm Opcode Breakdown (`compute_all`, `polymul_wasm_meter.wasm`)

Audited directly from `func #8` (`524,370` B, `6,471` `v128` locals, `0` spills):

| Opcode | Weight | Count / `poly_mul` | Weighted / `poly_mul` |
|---|---:|---:|---:|
| `i64x2.mul` | 3 | 4,821 | 14,463 |
| `i64x2.add` | 1 | 24,577 | 24,577 |
| `i64x2.sub` | 1 | 21,086 | 21,086 |
| `i64x2.shl` | 1 | 945 | 945 |
| `i64x2.shr_u` | 1 | 1,016 | 1,016 |
| `i8x16.shuffle` | 1 | 4,028 | 4,028 |
| `i64x2.extend_low_i32x4_u` | 1 | 256 | 256 |
| `i64x2.extend_high_i32x4_u` | 1 | 256 | 256 |
| `i64x2.neg` | 1 | 58 | 58 |
| `i32x4.sub` | 1 | 256 | 256 |
| `v128.load` | 2 | 512 | 1,024 |
| `v128.store` | 2 | 256 | 512 |
| `v128.const` | 0 | 1 | 0 |
| `call` (outer dispatch) | 2 | 1 | 2 |
| **Total per `poly_mul`** | | **58,069** | **68,479** |

- **16 multiplications:** $16 \times 68,479 = 1,095,664$
- **Harness floor (`polymul-yukon-dev-v1`):** $660,128$
- **Total `WORK`:** $1,095,664 + 660,128 = \mathbf{1,755,792}$ (matches `run.log`: `3,511,592 - 1,755,800 = 1,755,792`).

---

## 2. Files & Verification

- `src/algorithm/mod.rs` (11,668 B): frozen contract + bit-equivalent native/wasm32 `L` and `U4` primitives (`U4::unpack_pair_shl8`).
- `src/algorithm/nuss.rs` (48,242 B): zero-scratch 2-adic Nussbaumer + `a << 8` shuffle-fused load + `stage5_combine_pair_0` (`F[1]` directly in `[L; 16]`) + `neg_mul8_x4` (`170` ops) + `neg_mul4_1my_r9` (`R = 9`, `51` ops for `w14_raw` and `scalar_hi`'s `p1, p2`) + `nm4_1my` (`R = 8` for shared `(w0, w1)`) + `(1 - y)`-fused `split_toom8_32_x8` (`1,419` ops) + `[L; 4]`-paired `split_toom8_32_x8_scalar_hi` (`834` ops) + `>> 1` output/recovery absorbing `yv31 << 1`.
- `run.log` (1,011 B): full unmodified output of `cd harness && bash scoring/run.sh`.
- `submission.json`: `work_gate` declaration (`work: 1755792`, `toolchain: 1.100.1`, `harness: polymul-yukon-dev-v1`).
- Verified locally with `llm-verifier check --root .`, `llm-verifier intake`, `checkers/work_gate.py`, and independent subagent review. Docker is unavailable in this VM, so container-based `prepare-runtime`/`experiments` were not executed locally.
