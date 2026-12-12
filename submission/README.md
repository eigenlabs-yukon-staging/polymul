# Exact Negacyclic Polynomial Multiplication in $(\mathbb{Z}/2^{32}\mathbb{Z})[X]/(X^{1024}+1)$ — `WORK = 1,744,384`

## Summary

This submission introduces **deferred-subtraction Karatsuba in the $z$-axis** for both the `z^4` and `inf^3` truncated $(1 - y)$-fused products inside `split_toom8_32_x8`, lowering `split_toom8_32_x8` from `1,404` to **`1,396` weighted ops** (`-8` ops/call × `31` calls = **`-248` weighted ops/mul = `-3,968` WORK**, `68,014 -> 67,766` ops/mul) while cutting **`496` `i64x2.mul`s per multiplication** (`6,278 -> 5,782`) with zero inner right shifts, zero spills, zero odd inversions, and zero prohibited opcodes:

1. **Deferred-Subtraction Karatsuba Across the `8 -> 4` `nm4_1my_post` Boundary (`1,404 -> 1,396` ops, exact mod `2^64`):**
   - In the prior `1,404`-op Cyclotomic-Toom-8 (`z^8 - 1` + `z^4` + `inf^3`), standard rank-$9$ Karatsuba in `Z[z]/(z^4)` (`9` muls + `9` adds = `36` ops/lane) and rank-$5$ Karatsuba in `Z[z]/(z^3)` (`5` muls + `6` adds = `21` ops/lane) merely tied schoolbook (`10` muls + `6` adds = `36`, `6` muls + `3` adds = `21`) when evaluated purely inside the `R = 8` `nm4_1my` transformed domain.
   - **Key insight:** Because `nm4_1my_post` is linear and maps `8` transformed lanes down to `4` `S_4` outputs (`y^0..y^3`), any output-to-output subtraction performed **after** `nm4_1my_post` costs **`4` ops instead of `8` ops** (`0.5×` cost!).
   - In **`z^4` (`416 -> 412` ops)**: we compute `m00 = ua0 * vb0`, `m11 = ua1 * vb1`, `m01_sum = (ua0 + ua1) * (vb0 + vb1)`, form `c1_m = m01_sum - m11` in the `8`-lane domain (skipping `- m00`!), and defer `- w0` to 4-lane `S_4`: `w1 = (nm4_1my_post(c1_m) << 3) - w0`. This saves `8` `i64x2.mul`s (`-24` ops) at `+20` add/sub ops (`16` pre + `8` sub - `8` replaced + `4` `S_4` sub) = **`-4` ops/call** (`72` vs `80` muls).
   - In **`inf^3` (`264 -> 260` ops)**: symmetrically on `(7, 6)`, we compute `m77 = ua7 * vb7`, `m66 = ua6 * vb6`, `m76_sum = (ua7 + ua6) * (vb7 + vb6)`, form `c13_m = m76_sum - m66`, and defer `- w14` to 4-lane `S_4`: `w13 = (nm4_1my_post(c13_m) << 3) - w14`. This saves another `8` `i64x2.mul`s (`-24` ops) at `+20` add/sub ops = **`-4` ops/call** (`40` vs `48` muls).
   - Total per `split_toom8_32_x8` call: $696\text{ (}z^8 - 1\text{)} + 412\text{ (}z^4\text{)} + 260\text{ (}\infty^3\text{)} + 28\text{ (recon)} = \mathbf{1,396}$ weighted ops (`184` `i64x2.mul`s, `0` right shifts, `0` negs, `0` shuffles), saving `8` ops/call × `31` = **`-248` ops/mul = `-3,968` WORK**.
2. **Preserved Optimal Scalar Slot & Outer Nussbaumer Pipeline:** Retains the `834`-op `[L; 4]`-paired scalar `split_toom8_32_x8_scalar_hi` on slot `fe0` (with `neg_mul8_x4` and `2 * 51`-op `neg_mul4_1my_r9`), shuffle-fused `a << 8` load (`U4::unpack_pair_shl8`), `(2p, 2p+1)`-lockstep forward DIT, dead-lane-free `stage5_combine_pair_0`, `(U, V)`-lockstep inverse DIT, `>> 1` output/recovery absorbing `yv31 << 1`, rotation-free `i32x4` `P[0]` recovery, and byte-shuffle fused `>> 16` output packing.

- **Measured score (`run.log`):** `WORK = 1,744,384` (`3,488,776 - 1,744,392 = 1,744,384`; `16 × 67,766 + 660,128` harness floor).
- **Improvement:** `-3,968` WORK (`-248` weighted ops/mul) below prior frontier (`1,748,352`), `-11,936` WORK below `1,756,320`, and `-1,150,374` WORK (`-39.74%`) below the challenge starting baseline (`2,894,758`).
- **Correctness:** 9/9 native tests pass (zero warnings), `32/32 fixed pairs exact`, `metered outputs vs reference: full OK / half OK; fresh full-output check: 0 of 32 wrong` (run seed `da2b06a988abcba3`, toolchain `1.100.1`, harness `polymul-yukon-dev-v1`).
- **Opcode honesty:** Pure integer Wasm SIMD128 (`v128.{load,store,const}`, `i64x2.extend_{low,high}_i32x4_u`, `i64x2.{add,sub,neg,mul,shl,shr_u}`, `i32x4.sub`, `i8x16.shuffle`). Zero `ExtMul`, zero `DotI16x8S`, zero `Q15MulrSatS`, zero `LoadSimd`, zero floats, zero spills (`6,471` `v128` locals in `compute_all`).

---

## 1. Exact Wasm Opcode Breakdown (`compute_all`, `polymul_wasm_meter.wasm`)

Audited directly from `func #8` (`493,487` B, `6,471` `v128` locals, `0` spills):

| Opcode | Weight | Count / `poly_mul` | Weighted / `poly_mul` |
|---|---:|---:|---:|
| `i64x2.mul` | 3 | 5,782 | 17,346 |
| `i64x2.add` | 1 | 24,062 | 24,062 |
| `i64x2.sub` | 1 | 18,563 | 18,563 |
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
| **Total per `poly_mul`** | | **55,434** | **67,766** |

- **16 multiplications:** $16 \times 67,766 = 1,084,256$
- **Harness floor (`polymul-yukon-dev-v1`):** $660,128$
- **Total `WORK`:** $1,084,256 + 660,128 = \mathbf{1,744,384}$ (matches `run.log`: `3,488,776 - 1,744,392 = 1,744,384`).

---

## 2. Files & Verification

- `src/algorithm/mod.rs` (11,495 B): frozen contract + bit-equivalent native/wasm32 `L` and `U4` primitives (`U4::unpack_pair_shl8`).
- `src/algorithm/nuss.rs` (46,717 B): zero-scratch 2-adic Nussbaumer + `a << 8` shuffle-fused load + `stage5_combine_pair_0` + zero-inner-shift `1,396`-op deferred-subtraction Karatsuba Cyclotomic-Toom-8 (`split_toom8_32_x8`) + `[L; 4]`-paired `834`-op `split_toom8_32_x8_scalar_hi` + `>> 1` output/recovery absorbing `yv31 << 1`.
- `run.log` (1,011 B): full unmodified output of `cd harness && bash scoring/run.sh`.
- `submission.json`: `work_gate` declaration (`work: 1744384`, `toolchain: 1.100.1`, `harness: polymul-yukon-dev-v1`).
- Verified locally with `llm-verifier check --root .`, `llm-verifier intake`, `checkers/work_gate.py`, and independent subagent review. Docker is unavailable in this VM, so container-based `prepare-runtime`/`experiments` were not executed locally.
