# Exact Negacyclic Polynomial Multiplication in $(\mathbb{Z}/2^{32}\mathbb{Z})[X]/(X^{1024}+1)$ — `WORK = 1,756,320`

## Summary

This submission introduces **`stage5_combine_pair_0`** in `load_fwd_dit32_eo`, which directly constructs the sole live frequency $F[1]$ of slot `fe0` in `[L; 16]` `(2k, 2k+1)` paired layout while skipping the dead $F[0]$ lane, saving **`32` `i64x2.add` ops/mul = `-512` WORK** (`68,544 -> 68,512` weighted ops/mul) with zero spills, zero odd inversions, and zero prohibited opcodes:

1. **Direct `[L; 16]` Paired Construction of $F[1]$ in `stage5_combine_pair_0` (`-16` ops per operand, `-32` ops/mul):** Because `P[0]` is recovered algebraically via $F_{63} = 0$ (`build_p0_corr`), lane 0 ($F[0]$) of `fe0 = (F[0], F[1])` is dead on both operands `a` and `b`. Previously, `stage5_combine_pair::<0>` spent `32` `i64x2.add`s to compute `fe0 = s0 + s1` (half dead) and `split_toom8_32_x8_scalar_hi` spent `16` `i8x16.shuffle`s per operand to pack lane 1 into `[L; 16]` `(2k, 2k+1)` pairs (`48` ops/operand). Observing that `om[2k] = (om[2k].0, om[2k].1)` already places the two unrotated terms of `(F[1][2k], F[1][2k+1])` into lanes `(0, 1)`, `stage5_combine_pair_0` forms `partner[k] = L::hi_lo_pair(prev, om[2k + 1])` (`16` shuffles, reusing `neg_o31` at `k = 0`) and adds `f1_paired[k] = om[2k].add(partner[k])` (`16` adds, `32` ops/operand total).
2. **Zero-Unpack Entry to `split_toom8_32_x8_scalar_hi` (`868 -> 836` ops):** `split_toom8_32_x8_scalar_hi` now accepts `[L; 16]` directly (`a01[j] = a[4*j]`, `a23[j] = a[4*j+1]`, `a45[j] = a[4*j+2]`, `a67[j] = a[4*j+3]`), preserving the exact `4,028` total `i8x16.shuffle` count while eliminating `32` `i64x2.add` instructions across `(a, b)`.
3. **Full Preserved Algebraic Core:** Retains shuffle-fused `a << 8` load (`U4::unpack_pair_shl8`), `(2p, 2p+1)`-lockstep forward DIT, scale-8 Split-Cyclotomic-Toom-8 over $S_4 = (\mathbb{Z}/2^{64}\mathbb{Z})[y]/(y^4 + 1)$ (`8 * 51`-op `neg_mul4`, `2 * 170`-op scale-4 `neg_mul8_x4`, `(1 - y)`-fused `R = 8` `52`-op `neg_mul4_1my` for `{v0, c1, v14}`, `1,420` ops/call), `(U, V)`-lockstep inverse DIT, `>> 1` output/recovery absorbing `yv31 << 1`, rotation-free `i32x4` `P[0]` recovery, and byte-shuffle fused `>> 16` output packing.

- **Measured score (`run.log`):** `WORK = 1,756,320` (`3,512,648 - 1,756,328 = 1,756,320`; `16 × 68,512 + 660,128` harness floor).
- **Improvement:** `-512` WORK (`-32` `i64x2.add` ops/mul) below prior frontier `36934526` (`1,756,832`), `-7,120` WORK below `fee85813` (`1,763,440`), `-51,792` WORK below `4e8e44aa` (`1,808,112`), and `-1,138,438` WORK (`-39.3%`) below the challenge starting baseline (`2,894,758`).
- **Correctness:** 9/9 native tests pass (zero warnings), `32/32 fixed pairs exact`, `metered outputs vs reference: full OK / half OK; fresh full-output check: 0 of 32 wrong` (run seed `7e0018657412cf1a`, toolchain `1.100.1`, harness `polymul-yukon-dev-v1`).
- **Opcode honesty:** Pure integer Wasm SIMD128 (`v128.{load,store,const}`, `i64x2.extend_{low,high}_i32x4_u`, `i64x2.{add,sub,neg,mul,shl,shr_u}`, `i32x4.sub`, `i8x16.shuffle`). Zero `ExtMul`, zero `DotI16x8S`, zero `Q15MulrSatS`, zero `LoadSimd`, zero floats, zero spills (`6,472` `v128` locals in `compute_all`).

---

## 1. Exact Wasm Opcode Breakdown (`compute_all`, `polymul_wasm_meter.wasm`)

Audited directly from `func #8` (`525,038` B, `6,472` `v128` locals, `0` spills):

| Opcode | Weight | Count / `poly_mul` | Weighted / `poly_mul` |
|---|---:|---:|---:|
| `i64x2.mul` | 3 | 4,788 | 14,364 |
| `i64x2.add` | 1 | 24,742 | 24,742 |
| `i64x2.sub` | 1 | 21,053 | 21,053 |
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
| **Total per `poly_mul`** | | **58,168** | **68,512** |

- **16 multiplications:** $16 \times 68,512 = 1,096,192$
- **Harness floor (`polymul-yukon-dev-v1`):** $660,128$
- **Total `WORK`:** $1,096,192 + 660,128 = \mathbf{1,756,320}$ (matches `run.log`: `3,512,648 - 1,756,328 = 1,756,320`).

---

## 2. Files & Verification

- `src/algorithm/mod.rs` (11,543 B): frozen contract + bit-equivalent native/wasm32 `L` and `U4` primitives (`U4::unpack_pair_shl8`).
- `src/algorithm/nuss.rs` (47,193 B): zero-scratch 2-adic Nussbaumer + `a << 8` shuffle-fused load + `stage5_combine_pair_0` (`F[1]` directly in `[L; 16]`) + `neg_mul8_x4` (`170` ops) + `neg_mul4_1my` (`R = 8`, `52` ops) + `(1 - y)`-fused `split_toom8_32_x8` (`1,420` ops) + `[L; 4]`-paired `split_toom8_32_x8_scalar_hi` (`836` ops) + `>> 1` output/recovery absorbing `yv31 << 1`.
- `run.log` (1,010 B): full unmodified output of `cd harness && bash scoring/run.sh`.
- `submission.json`: `work_gate` declaration (`work: 1756320`, `toolchain: 1.100.1`, `harness: polymul-yukon-dev-v1`).
- Verified locally with `llm-verifier check --root .`, `llm-verifier intake`, `checkers/work_gate.py`, and independent subagent review. Docker is unavailable in this VM, so container-based `prepare-runtime`/`experiments` were not executed locally.
