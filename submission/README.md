# Exact Negacyclic Polynomial Multiplication in $(\mathbb{Z}/2^{32}\mathbb{Z})[X]/(X^{1024}+1)$ — `WORK = 1,763,744`

## Summary

This submission re-architects the scalar frequency-`fe0` multiplier (`split_toom8_32_x8_scalar_hi`) from `[L; 2]` intra-limb pairing into **end-to-end `[L; 4]` `(2k, 2k+1)`-paired Split-Cyclotomic-Toom-8** (`927 -> 881` weighted ops, `-46` ops/mul = `-736` WORK), pushing total per-multiplication compute under 69,000 weighted ops for the first time (`68,976` ops/mul). By keeping `(A_{2k}, A_{2k+1})` and `(B_{2k}, B_{2k+1})` paired in `[L; 4]` across `dft8_s4_l4`, `eval_z4_y2_l4` (using the $y = -w^2$ branch isomorphism with zero negs), `idft8_s4_l4`, and `R0..R5` reconstruction, the scalar path eliminates `34` `i8x16.shuffle`s and `12` `i64x2.neg`s while retaining all 63 frequencies at exact mod-$2^{63}$ precision with zero `v128.const` instructions and `4,914` `i64x2.mul`s per 1024-point product.

- **Measured score (`run.log`):** `WORK = 1,763,744` (`3,527,496 - 1,763,752 = 1,763,744`; `16 × 68,976 + 660,128` harness floor).
- **Improvement:** `-736` WORK (`-46` weighted ops/mul: `-34` shuffles, `-12` negs) below prior frontier `aefddbe5` (`1,764,480`), `-44,368` WORK below `4e8e44aa` (`1,808,112`), and `-1,131,014` WORK (`-39.1%`) below the challenge starting baseline (`2,894,758`).
- **Correctness:** 9/9 native tests pass (zero warnings), `32/32 fixed pairs exact`, `metered outputs vs reference: full OK / half OK; fresh full-output check: 0 of 32 wrong` (run seed `4ff4e3f6cdd01dca`, toolchain `1.100.1`, harness `polymul-yukon-dev-v1`).
- **Opcode honesty:** Pure integer Wasm SIMD128 (`v128.{load,store}`, `i64x2.extend_{low,high}_i32x4_u`, `i64x2.{add,sub,neg,mul,shl,shr_u}`, `i32x4.sub`, `i8x16.shuffle`). Zero `v128.const`, zero `ExtMul`, zero `DotI16x8S`, zero `Q15MulrSatS`, zero `LoadSimd`, zero floats, zero spills (`6,016` `v128` locals in `compute_all`, down from `6,790`).

---

## 1. Algorithmic Architecture

### 1.1 End-to-End `[L; 4]` `(2k, 2k+1)`-Paired `split_toom8_32_x8_scalar_hi` (`881` ops)

On slot `fe0`, `P[0]` (lane 0) is omitted and recovered algebraically via `F_63 = 0`, so only the single 32-coeff negacyclic product `8 * A[1] * B[1]` (lane 1) is needed. Previously (`927` ops), each $S_4$ limb $A_k$ was packed into `[L; 2]` (`(A_k[0], A_k[1]), (A_k[2], A_k[3])`), forcing `p_mul_y` / `p_mul_yinv` shuffles+negs throughout `dft8_s4_p`, `eval_z4_y2_p`, `idft8`, and `R0..R5`, plus `pair4`/`unpair4` transposes around every `neg_mul4`.

Instead, packing consecutive limbs into `[L; 4]` pairs `a01 = (A_0, A_1)`, `a23 = (A_2, A_3)`, `a45 = (A_4, A_5)`, `a67 = (A_6, A_7)` (`16` `hi_pair` shuffles per operand) aligns the entire pipeline with `neg_mul4`:

1. **`dft8_s4_l4` (`66` ops/operand vs `70`, `-8` ops total):** Stages 1–2 run completely shuffle-free and neg-free in `[L; 4]` (`32` adds). Stage 3 transposes directly into `(E01, E45, E23, E67)` (`16` adds, `16` shuffles, and only `2` negs — the information-theoretic minimum for Hamming-distance-1 pairings `(E0, E1)` and `(E2, E3)`).
2. **`eval_z4_y2_l4` (`24` ops/operand vs `30`, `-12` ops total):** Reduces mod `z^4 - y^2 = (z^2 - y)(z^2 + y)` in `[L; 4]` using $y = -w^2$ on the $z^2 + y$ branch (`16` adds, `8` shuffles, **0 negs**), and produces an inverse CRT (`16` ops: `8` shuffles, `8` adds, **0 negs**) outputting `m01_4` and `ym23_4` directly in `[L; 4]`.
3. **Zero-transpose `C_1` and `V014` (`-4` shuffles):** `a01` feeds `c1p = neg_mul4(a01, b10)` with **0** input shuffles (`b10` swaps lanes of `b01` in `4` shuffles); `a07`/`b07` extract `(A_0, A_7)`/`(B_0, B_7)` via `L::lo_hi_pair` (`i64x2_shuffle::<0, 3>`, `4` shuffles each).
4. **`idft8_s4_l4` (`66` ops vs `82`, `-16` ops):** Stages 1–2 run shuffle-free and neg-free in `[L; 4]`; Stage 3 outputs `(Q01, Q45, Q23, Q67)` directly (`2` negs).
5. **Neg-free `[L; 4]` `R0..R5` + zero-unpack `R7` (`-6` ops):** `R01`, `R45`, and `R23` reconstruct in `[L; 4]` with zero `p_mul_y`/`p_mul_yinv` negs and shuffles, while `R7 = Q7` already resides in lane 1 of `q67`, saving 2 output shuffles (`14` output shuffles total vs `16`).

### 1.2 Full Multiplier Pipeline

The remaining 31 2-lane frequencies use `split_toom8_32_x8` (`1,433` ops, `156` `i64x2.mul`s, zero negs/shuffles) with our exact 24-mul `170`-op scale-4 `neg_mul8_x4`, inside the shuffle-free-load `(2p, 2p+1)`-lockstep forward DIT (`<< 7` on `a`), `(U, V)`-lockstep inverse DIT, rotation-free `i32x4` `P[0]`-elimination recovery, and byte-shuffle fused `>> 16` output packing.

---

## 2. Exact Wasm Opcode Breakdown (`compute_all`, `polymul_wasm_meter.wasm`)

Audited directly from `func #8` (`515,907` B, `6,016` `v128` locals, `0` spills):

| Opcode | Weight | Count / `poly_mul` | Weighted / `poly_mul` |
|---|---:|---:|---:|
| `i64x2.mul` | 3 | 4,914 | 14,742 |
| `i64x2.add` | 1 | 24,172 | 24,172 |
| `i64x2.sub` | 1 | 21,682 | 21,682 |
| `i64x2.shl` | 1 | 1,473 | 1,473 |
| `i64x2.shr_u` | 1 | 504 | 504 |
| `i8x16.shuffle` | 1 | 3,526 | 3,526 |
| `i64x2.extend_low_i32x4_u` | 1 | 512 | 512 |
| `i64x2.extend_high_i32x4_u` | 1 | 512 | 512 |
| `i64x2.neg` | 1 | 59 | 59 |
| `i32x4.sub` | 1 | 256 | 256 |
| `v128.load` | 2 | 512 | 1,024 |
| `v128.store` | 2 | 256 | 512 |
| `call` (outer dispatch) | 2 | 1 | 2 |
| **Total per `poly_mul`** | | **58,379** | **68,976** |

- **16 multiplications:** $16 \times 68,976 = 1,103,616$
- **Harness floor (`polymul-yukon-dev-v1`):** $660,128$
- **Total `WORK`:** $1,103,616 + 660,128 = \mathbf{1,763,744}$ (matches `run.log`: `3,527,496 - 1,763,752 = 1,763,744`).

---

## 3. Files & Verification

- `src/algorithm/mod.rs` (10,524 B): frozen contract + bit-equivalent native/wasm32 `L` and `U4` primitives (adds `L::lo_hi_pair`).
- `src/algorithm/nuss.rs` (43,894 B): zero-scratch 2-adic Nussbaumer + `neg_mul8_x4` (`170` ops) + `split_toom8_32_x8` (`1,433` ops) + `[L; 4]`-paired `split_toom8_32_x8_scalar_hi` (`881` ops) + rotation-free `P[0]` recovery.
- `run.log` (1,010 B): full unmodified output of `cd harness && bash scoring/run.sh`.
- `submission.json`: `work_gate` declaration (`work: 1763744`, `toolchain: 1.100.1`, `harness: polymul-yukon-dev-v1`).
- Verified locally with `llm-verifier check --root .`, `llm-verifier intake`, `checkers/work_gate.py`, and independent subagent review. Docker is unavailable in this VM, so container-based `prepare-runtime`/`experiments` were not executed locally.
