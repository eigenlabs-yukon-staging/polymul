# Exact Negacyclic Polynomial Multiplication in $(\mathbb{Z}/2^{32}\mathbb{Z})[X]/(X^{1024}+1)$ — `WORK = 1,763,488`

## Summary

This submission fuses operand `a`'s zero-extension and pre-scaling into a single byte-shuffle **`U4::unpack_pair_shl8`** (`i8x16.shuffle` with a single hoisted `v128.const 0`, weight 0), replacing `512` `u64x2.extend_{low,high}_u32x4` + `512` `i64x2.shl::<7>` (`1,024` ops) with `512` `i8x16.shuffle`s (`-512` ops) at scale `2^8` instead of `2^7`. At the output, a single `>> 1` (`+512` `u64x2.shr`: `480` in `final_pair_fold`, `16` in `out30`, `16` in `build_p0_corr`'s `e`) restores exact `2^{16}` scale (mod $2^{62}$, 14 bits headroom above $2^{48}$) while leaving `yv31` at `2^{16} = 2 \cdot 2^{15}`, directly eliminating all **`16` `yv31 << 1` shifts** in `s31_adj = e - yv31` (`-16` ops/mul = `-256` WORK net).

- **Measured score (`run.log`):** `WORK = 1,763,488` (`3,526,984 - 1,763,496 = 1,763,488`; `16 × 68,960 + 660,128` harness floor).
- **Improvement:** `-256` WORK (`-16` weighted ops/mul) below prior frontier `bd11df8e` (`1,763,744`), `-44,624` WORK below `4e8e44aa` (`1,808,112`), and `-1,131,270` WORK (`-39.1%`) below the challenge starting baseline (`2,894,758`).
- **Correctness:** 9/9 native tests pass (zero warnings), `32/32 fixed pairs exact`, `metered outputs vs reference: full OK / half OK; fresh full-output check: 0 of 32 wrong` (run seed `6a1e8b8bbe9df3a6`, toolchain `1.100.1`, harness `polymul-yukon-dev-v1`).
- **Opcode honesty:** Pure integer Wasm SIMD128 (`v128.{load,store,const}`, `i64x2.extend_{low,high}_i32x4_u`, `i64x2.{add,sub,neg,mul,shl,shr_u}`, `i32x4.sub`, `i8x16.shuffle`). Zero `ExtMul`, zero `DotI16x8S`, zero `Q15MulrSatS`, zero `LoadSimd`, zero floats, zero spills (`6,016` `v128` locals in `compute_all`).

---

## 1. Algorithmic Architecture

### 1.1 Shuffle-Fused `a << 8` Unpack & Exact `>> 1` Output Absorption (`-16` ops/mul)

Previously, `load_quad_pairs` widened `a` via `512` `u64x2.extend_{low,high}_u32x4` followed by `512` `i64x2.shl::<7>` (`1,024` ops) to reach total convolution scale $2^7 \cdot 8 \cdot 32 \cdot 2 = 2^{16}$ for zero-shift `>> 16` byte-shuffle output packing.

Because `<< 8` is byte-aligned, `U4::unpack_pair_shl8` fuses widening and `<< 8` into `512` `i8x16.shuffle` instructions against a single hoisted `v128.const 0` (`weight 0`), saving `512` ops on input while raising the pre-pack scale to $2^{17}$ (exact mod $2^{63}$ across all 63 frequencies). Restoring $2^{16}$ via `>> 1` costs:
- `480` `u64x2.shr::<1>` across the 15 `final_pair_fold` pairs (`15 × 32`),
- `16` `u64x2.shr::<1>` on `e` in `build_p0_corr`, and
- `16` `u64x2.shr::<1>` on `out30` in `final_pair_fold_30_packed`.

Because `e_2 = (1 + y) f63` is at scale $2^{17}$ while `yv31 = y V_{31}` is already at scale $2^{16} = 2 \cdot 2^{15}$, the degree-31 identity $(e_2 - 2 \cdot yv_{31}) \gg 1 = (e_2 \gg 1) - yv_{31} = e - yv_{31}$ eliminates all `16` `yv31.add(yv31)` (`i64x2.shl::<1>`) ops in `final_pair_fold_30_packed` (`-512 - 16 + 512 = -16` ops/mul). Furthermore, because the true product $2^{17} C_{\text{true}}$ is even, any arbitrary 64-bit lane-0 garbage $g$ in `P[0]` shifts identically in $(2^{17} C_{\text{true}} + E_2) \gg 1 = 2^{16} C_{\text{true}} + (E_2 \gg 1)$ with zero bit-0 or bit-16 borrow, leaving 14 full bits of headroom mod $2^{62}$ above $2^{48}$.

### 1.2 Full Multiplier Pipeline

All 31 2-lane frequencies use `split_toom8_32_x8` (`1,433` ops, `156` `i64x2.mul`s, 24-mul `170`-op scale-4 `neg_mul8_x4`, zero negs/shuffles); slot `fe0` uses end-to-end `[L; 4]`-paired `split_toom8_32_x8_scalar_hi` (`881` ops, `78` `i64x2.mul`s); outer transforms use `(2p, 2p+1)`-lockstep forward DIT, `(U, V)`-lockstep inverse DIT, rotation-free `i32x4` `P[0]` recovery, and byte-shuffle fused `>> 16` output packing.

---

## 2. Exact Wasm Opcode Breakdown (`compute_all`, `polymul_wasm_meter.wasm`)

Audited directly from `func #8` (`524,551` B, `6,016` `v128` locals, `0` spills):

| Opcode | Weight | Count / `poly_mul` | Weighted / `poly_mul` |
|---|---:|---:|---:|
| `i64x2.mul` | 3 | 4,914 | 14,742 |
| `i64x2.add` | 1 | 24,172 | 24,172 |
| `i64x2.sub` | 1 | 21,682 | 21,682 |
| `i64x2.shl` | 1 | 945 | 945 |
| `i64x2.shr_u` | 1 | 1,016 | 1,016 |
| `i8x16.shuffle` | 1 | 4,038 | 4,038 |
| `i64x2.extend_low_i32x4_u` | 1 | 256 | 256 |
| `i64x2.extend_high_i32x4_u` | 1 | 256 | 256 |
| `i64x2.neg` | 1 | 59 | 59 |
| `i32x4.sub` | 1 | 256 | 256 |
| `v128.load` | 2 | 512 | 1,024 |
| `v128.store` | 2 | 256 | 512 |
| `v128.const` | 0 | 1 | 0 |
| `call` (outer dispatch) | 2 | 1 | 2 |
| **Total per `poly_mul`** | | **58,364** | **68,960** |

- **16 multiplications:** $16 \times 68,960 = 1,103,360$
- **Harness floor (`polymul-yukon-dev-v1`):** $660,128$
- **Total `WORK`:** $1,103,360 + 660,128 = \mathbf{1,763,488}$ (matches `run.log`: `3,526,984 - 1,763,496 = 1,763,488`).

---

## 3. Files & Verification

- `src/algorithm/mod.rs` (11,501 B): frozen contract + bit-equivalent native/wasm32 `L` and `U4` primitives (adds `U4::unpack_pair_shl8`).
- `src/algorithm/nuss.rs` (44,404 B): zero-scratch 2-adic Nussbaumer + `a << 8` shuffle-fused load + `neg_mul8_x4` (`170` ops) + `split_toom8_32_x8` (`1,433` ops) + `[L; 4]`-paired `split_toom8_32_x8_scalar_hi` (`881` ops) + `>> 1` output/recovery absorbing `yv31 << 1`.
- `run.log` (1,011 B): full unmodified output of `cd harness && bash scoring/run.sh`.
- `submission.json`: `work_gate` declaration (`work: 1763488`, `toolchain: 1.100.1`, `harness: polymul-yukon-dev-v1`).
- Verified locally with `llm-verifier check --root .`, `llm-verifier intake`, `checkers/work_gate.py`, and independent subagent review. Docker is unavailable in this VM, so container-based `prepare-runtime`/`experiments` were not executed locally.
