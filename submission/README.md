# Exact Negacyclic Polynomial Multiplication in $(\mathbb{Z}/2^{32}\mathbb{Z})[X]/(X^{1024}+1)$ — `WORK = 1,763,440`

## Summary

This submission tightens the scalar `fe0` kernel (`split_toom8_32_x8_scalar_hi`, `881 -> 878` ops, `-3` ops/mul = `-48` WORK) via two algebraic/SIMD layout improvements while preserving every bit of exactness and zero-spill register residency:

1. **Re-paired `(P1, P2)` evaluation of `(v0, c1, v14)` (`-2` ops/mul):** Instead of pairing `V014 = (A0*B0, A7*B7)` and `C1p = (A0*B1, A1*B0)` (requiring `unpair4`, `[L; 2]` `p_add`, and re-pairing `v0_c1`: `10` ops after the two `neg_mul4` calls), we pair `P1 = (A0*B0, A0*B1) = neg_mul4(a00, b01)` (reusing `b01` with `0` shuffles) and `P2 = (A7*B7, A1*B0) = neg_mul4(a71, b70)`. Adding `P1 + P2` directly forms `c1 = c1a + c1b` in lane 1 (`4` adds) and `v0_c1[j] = lo_hi_pair(P1[j], (P1 + P2)[j])` (`4` shuffles), saving `2` ops (`-4` shuffles, `+2` adds) and eliminating `unpair4` completely.
2. **Even/odd `[L; 2]` pairing `[(x0, x2), (x1, x3)]` for `R6` (`p_mul_y_eo`, `-1` shuffle/mul):** Switching `v14`, `q6`, `c14_8`, `c6_8`, `r6`, and `c6_diff` from contiguous `[(x0, x1), (x2, x3)]` to stride-2 `[(x0, x2), (x1, x3)]` turns multiplication by $y \pmod{y^4 + 1}$ into `[hi_lo_pair(b[1].neg(), b[1]), b[0]]` (`1` neg + `1` shuffle instead of `1` neg + `2` shuffles), with zero extra shuffles in `v14`, `q6`, `q6d_7`, or output assembly.

- **Measured score (`run.log`):** `WORK = 1,763,440` (`3,526,888 - 1,763,448 = 1,763,440`; `16 × 68,957 + 660,128` harness floor).
- **Improvement:** `-48` WORK (`-3` weighted ops/mul) below prior frontier `eaace379` (`1,763,488`), `-44,672` WORK below `4e8e44aa` (`1,808,112`), and `-1,131,318` WORK (`-39.1%`) below the challenge starting baseline (`2,894,758`).
- **Correctness:** 9/9 native tests pass (zero warnings), `32/32 fixed pairs exact`, `metered outputs vs reference: full OK / half OK; fresh full-output check: 0 of 32 wrong` (run seed `8a80942f65d1f4d4`, toolchain `1.100.1`, harness `polymul-yukon-dev-v1`).
- **Opcode honesty:** Pure integer Wasm SIMD128 (`v128.{load,store,const}`, `i64x2.extend_{low,high}_i32x4_u`, `i64x2.{add,sub,neg,mul,shl,shr_u}`, `i32x4.sub`, `i8x16.shuffle`). Zero `ExtMul`, zero `DotI16x8S`, zero `Q15MulrSatS`, zero `LoadSimd`, zero floats, zero spills (`6,012` `v128` locals in `compute_all`).

---

## 1. Algorithmic Architecture

### 1.1 Scalar `fe0` Re-Pairing & Stride-2 `p_mul_y_eo` (`881 -> 878` ops)

In `split_toom8_32_x8_scalar_hi`:
- **Inputs to `v0, c1, v14`:** `a01 = (A0, A1)`, `a67 = (A6, A7)`, `b01 = (B0, B1)`, `b67 = (B6, B7)` are already in `[L; 4]` pairs. Forming `a00 = (A0, A0)` (`4` shuf), `a71 = (A7, A1)` (`4` shuf), and `b70 = (B7, B0)` (`4` shuf) takes the same `12` input shuffles as `(a07, b07, b10)`, while aligning `v0` in lane 0 of `P1` and `(c1a, c1b)` in lane 1 of `(P1, P2)`. Then `P12 = s4_add(P1, P2)` (`4` adds) and `v0_c1 = lo_hi_pair(P1, P12)` (`4` shuf) replace `unpair4` (`4` shuf) + `p_add` (`2` adds) + `v0_c1` (`4` shuf) = `10 -> 8` ops (`-2` ops).
- **Even/odd `[L; 2]` `R6` pipeline:** Storing `v14 = [(v14[0], v14[2]), (v14[1], v14[3])]` and `q6 = [(q6[0], q6[2]), (q6[1], q6[3])]` keeps `v14` (`2` shuf), `q6` (`2` shuf), `q6d_7` (`4` shuf), and output placement (`2` shuf for `j < 2`, `0` shuf for `j >= 2`) identical in cost while simplifying $y \cdot (x_0 + x_1 y + x_2 y^2 + x_3 y^3) = (-x_3 + x_1 y^2) + y(x_0 + x_2 y^2)$ to `[hi_lo_pair(b[1].neg(), b[1]), b[0]]` (`-1` shuffle).

### 1.2 Full Multiplier Pipeline

All 31 2-lane frequencies use `split_toom8_32_x8` (`1,433` ops, `156` `i64x2.mul`s, 24-mul `170`-op scale-4 `neg_mul8_x4`, zero negs/shuffles); slot `fe0` uses end-to-end `[L; 4]`-paired `split_toom8_32_x8_scalar_hi` (`878` ops, `78` `i64x2.mul`s); outer transforms use shuffle-fused `a << 8` unpack (`U4::unpack_pair_shl8`), `(2p, 2p+1)`-lockstep forward DIT, `(U, V)`-lockstep inverse DIT, `>> 1` output/recovery absorbing all `16` `yv31 << 1` shifts, rotation-free `i32x4` `P[0]` recovery, and byte-shuffle fused `>> 16` output packing.

---

## 2. Exact Wasm Opcode Breakdown (`compute_all`, `polymul_wasm_meter.wasm`)

Audited directly from `func #8` (`524,570` B, `6,012` `v128` locals, `0` spills):

| Opcode | Weight | Count / `poly_mul` | Weighted / `poly_mul` |
|---|---:|---:|---:|
| `i64x2.mul` | 3 | 4,914 | 14,742 |
| `i64x2.add` | 1 | 24,175 | 24,175 |
| `i64x2.sub` | 1 | 21,681 | 21,681 |
| `i64x2.shl` | 1 | 945 | 945 |
| `i64x2.shr_u` | 1 | 1,016 | 1,016 |
| `i8x16.shuffle` | 1 | 4,033 | 4,033 |
| `i64x2.extend_low_i32x4_u` | 1 | 256 | 256 |
| `i64x2.extend_high_i32x4_u` | 1 | 256 | 256 |
| `i64x2.neg` | 1 | 59 | 59 |
| `i32x4.sub` | 1 | 256 | 256 |
| `v128.load` | 2 | 512 | 1,024 |
| `v128.store` | 2 | 256 | 512 |
| `v128.const` | 0 | 1 | 0 |
| `call` (outer dispatch) | 2 | 1 | 2 |
| **Total per `poly_mul`** | | **58,361** | **68,957** |

- **16 multiplications:** $16 \times 68,957 = 1,103,312$
- **Harness floor (`polymul-yukon-dev-v1`):** $660,128$
- **Total `WORK`:** $1,103,312 + 660,128 = \mathbf{1,763,440}$ (matches `run.log`: `3,526,888 - 1,763,448 = 1,763,440`).

---

## 3. Files & Verification

- `src/algorithm/mod.rs` (11,501 B): frozen contract + bit-equivalent native/wasm32 `L` and `U4` primitives (`U4::unpack_pair_shl8`).
- `src/algorithm/nuss.rs` (44,481 B): zero-scratch 2-adic Nussbaumer + `a << 8` shuffle-fused load + `neg_mul8_x4` (`170` ops) + `split_toom8_32_x8` (`1,433` ops) + `[L; 4]`-paired `split_toom8_32_x8_scalar_hi` (`878` ops with `(P1, P2)` re-pairing and `p_mul_y_eo`) + `>> 1` output/recovery absorbing `yv31 << 1`.
- `run.log` (1,011 B): full unmodified output of `cd harness && bash scoring/run.sh`.
- `submission.json`: `work_gate` declaration (`work: 1763440`, `toolchain: 1.100.1`, `harness: polymul-yukon-dev-v1`).
- Verified locally with `llm-verifier check --root .`, `llm-verifier intake`, `checkers/work_gate.py`, and independent subagent review. Docker is unavailable in this VM, so container-based `prepare-runtime`/`experiments` were not executed locally.
