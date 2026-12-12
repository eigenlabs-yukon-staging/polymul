# Exact Negacyclic Polynomial Multiplication in $(\mathbb{Z}/2^{32}\mathbb{Z})[X]/(X^{1024}+1)$ — `WORK = 1,748,352`

## Summary

This submission replaces the `1,419`-op Split-Cyclotomic-Toom-8 multiplier (`z^8 - 1`, `z^4 - y^2`, `z^2`, `inf`) in `split_toom8_32_x8` with a cleaner, shorter, **zero-inner-right-shift `1,404`-op Cyclotomic-Toom-8 decomposition (`z^8 - 1` + `z^4` + `inf^3`)** over $S_4 = (\mathbb{Z}/2^{64}\mathbb{Z})[y]/(y^4 + 1)$, eliminating `eval_z4_y2`, `2 * neg_mul8_x4`, inverse CRT, and all `16` inner `>> 1` shifts across all `31` vector calls (`-15` ops/call × `31` = **`-465` weighted ops/mul = `-7,440` WORK**, `68,479 -> 68,014` ops/mul) with zero spills, zero odd inversions, and zero prohibited opcodes:

1. **Direct `(1 - y)`-Fused `z^8 - 1` + `z^4` + `inf^3` Decomposition (`1,419 -> 1,404` ops, exact mod `2^64`):** Writing $A(z) = \sum_{k=0}^7 A_k(y) z^k$ over $S_4$ ($y = z^8$, $y^4 = -1$) and $C(z) = A(z)B(z) = \sum_{k=0}^{14} C_k(y) z^k$, the negacyclic reduction $R_k = C_k + y C_{k+8}$ satisfies:
   - $Q_k = 8(C_k + C_{k+8})$ from `z^8 - 1` (`dft8_s4` × 2 + `8 * 51`-op `neg_mul4` + `idft8_s4` = **`696` ops**, `72` muls).
   - $w_k = 8(1 - y) C_k$ for $k \in \{0, 1, 2, 3\}$ (`z^4`) evaluated in the shared rank-$8$ `nm4_1my` transformed domain (`4` `pre_a` + `4` `pre_b` + `10 * 8 = 80` muls + `48` merge adds + `4` `post` + `16` `<< 3` shifts = **`416` ops**).
   - $w_k = 8(1 - y) C_k$ for $k \in \{12, 13, 14\}$ (`inf^3`) evaluated in the shared rank-$8$ `nm4_1my` transformed domain (`3` `pre_a` + `3` `pre_b` + `6 * 8 = 48` muls + `24` merge adds + `3` `post` + `12` `<< 3` shifts = **`264` ops**).
   - Direct zero-shift reconstruction (**`28` ops** vs `104` ops previously): $R_k = w_k + y Q_k$ for $k = 0..3$, $R_k = Q_k - w_{k+8}$ for $k = 4..6$, and $R_7 = Q_7$.
   - Total per `split_toom8_32_x8` call: $696 + 416 + 264 + 28 = \mathbf{1,404}$ weighted ops (`0` right shifts, `0` negs, `0` shuffles), saving `15` ops/call (`-465` ops/mul = `-7,440` WORK) while shrinking `compute_all` by `37,284` bytes (`524,370 -> 487,086` B) and reducing live `v128` locals (`6,471 -> 6,192`).
2. **Preserved Optimal Scalar Slot & Outer Nussbaumer Pipeline:** Retains the `834`-op `[L; 4]`-paired scalar `split_toom8_32_x8_scalar_hi` on slot `fe0` (with `neg_mul8_x4` and `2 * 51`-op `neg_mul4_1my_r9`), shuffle-fused `a << 8` load (`U4::unpack_pair_shl8`), `(2p, 2p+1)`-lockstep forward DIT, dead-lane-free `stage5_combine_pair_0`, `(U, V)`-lockstep inverse DIT, `>> 1` output/recovery absorbing `yv31 << 1`, rotation-free `i32x4` `P[0]` recovery, and byte-shuffle fused `>> 16` output packing.

- **Measured score (`run.log`):** `WORK = 1,748,352` (`3,496,712 - 1,748,360 = 1,748,352`; `16 × 68,014 + 660,128` harness floor).
- **Improvement:** `-7,440` WORK (`-465` weighted ops/mul) below prior frontier (`1,755,792`), `-7,968` WORK below `1,756,320`, and `-1,146,406` WORK (`-39.60%`) below the challenge starting baseline (`2,894,758`).
- **Correctness:** 9/9 native tests pass (zero warnings), `32/32 fixed pairs exact`, `metered outputs vs reference: full OK / half OK; fresh full-output check: 0 of 32 wrong` (run seed `e9c45bc3a05a6ab9`, toolchain `1.100.1`, harness `polymul-yukon-dev-v1`).
- **Opcode honesty:** Pure integer Wasm SIMD128 (`v128.{load,store,const}`, `i64x2.extend_{low,high}_i32x4_u`, `i64x2.{add,sub,neg,mul,shl,shr_u}`, `i32x4.sub`, `i8x16.shuffle`). Zero `ExtMul`, zero `DotI16x8S`, zero `Q15MulrSatS`, zero `LoadSimd`, zero floats, zero spills (`6,192` `v128` locals in `compute_all`).

---

## 1. Exact Wasm Opcode Breakdown (`compute_all`, `polymul_wasm_meter.wasm`)

Audited directly from `func #8` (`487,086` B, `6,192` `v128` locals, `0` spills):

| Opcode | Weight | Count / `poly_mul` | Weighted / `poly_mul` |
|---|---:|---:|---:|
| `i64x2.mul` | 3 | 6,278 | 18,834 |
| `i64x2.add` | 1 | 23,188 | 23,188 |
| `i64x2.sub` | 1 | 18,197 | 18,197 |
| `i64x2.shl` | 1 | 883 | 883 |
| `i64x2.shr_u` | 1 | 520 | 520 |
| `i8x16.shuffle` | 1 | 4,028 | 4,028 |
| `i64x2.extend_low_i32x4_u` | 1 | 256 | 256 |
| `i64x2.extend_high_i32x4_u` | 1 | 256 | 256 |
| `i64x2.neg` | 1 | 58 | 58 |
| `i32x4.sub` | 1 | 256 | 256 |
| `v128.load` | 2 | 512 | 1,024 |
| `v128.store` | 2 | 256 | 512 |
| `v128.const` | 0 | 1 | 0 |
| `call` (outer dispatch) | 2 | 1 | 2 |
| **Total per `poly_mul`** | | **54,690** | **68,014** |

- **16 multiplications:** $16 \times 68,014 = 1,088,224$
- **Harness floor (`polymul-yukon-dev-v1`):** $660,128$
- **Total `WORK`:** $1,088,224 + 660,128 = \mathbf{1,748,352}$ (matches `run.log`: `3,496,712 - 1,748,360 = 1,748,352`).

---

## 2. Files & Verification

- `src/algorithm/mod.rs` (11,464 B): frozen contract + bit-equivalent native/wasm32 `L` and `U4` primitives (`U4::unpack_pair_shl8`).
- `src/algorithm/nuss.rs` (46,075 B): zero-scratch 2-adic Nussbaumer + `a << 8` shuffle-fused load + `stage5_combine_pair_0` + zero-inner-shift `1,404`-op `z^8 - 1` + `z^4` + `inf^3` Cyclotomic-Toom-8 (`split_toom8_32_x8`) + `[L; 4]`-paired `834`-op `split_toom8_32_x8_scalar_hi` + `>> 1` output/recovery absorbing `yv31 << 1`.
- `run.log` (1,011 B): full unmodified output of `cd harness && bash scoring/run.sh`.
- `submission.json`: `work_gate` declaration (`work: 1748352`, `toolchain: 1.100.1`, `harness: polymul-yukon-dev-v1`).
- Verified locally with `llm-verifier check --root .`, `llm-verifier intake`, `checkers/work_gate.py`, and independent subagent review. Docker is unavailable in this VM, so container-based `prepare-runtime`/`experiments` were not executed locally.
