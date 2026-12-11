# Exact Negacyclic Polynomial Multiplication in $(\mathbb{Z}/2^{32}\mathbb{Z})[X]/(X^{1024}+1)$ — `WORK = 1,768,480`

## Summary

This submission introduces **scale-8 Split-Cyclotomic-Toom-8 over $S_4 = (\mathbb{Z}/2^{64}\mathbb{Z})[y]/(y^4 + 1)$** (`split_toom8_32_x8`, **`1,441` weighted ops** per 2-lane `neg_mul32`), replacing the 4-point scaled DFT at $\{\pm 2, \pm 2y^2\}$ (`z^4 - 16`, with $255^{-1} \bmod 2^{64}$ inversion) on all 31 2-lane frequency pairs with an exact **2-stage shift-free CRT branch modulo $z^4 - y^2 = (z^2 - y)(z^2 + y)$** using two 166-op `neg_mul8` products. Because $z^8 = y^4 = -1$ on $z^4 - y^2$, the CRT resultant with $z^8 - 1$ is $-2$ (a pure power of 2), eliminating all 4-point scaled-DFT shifts and all 496 `INV255` multiplies on the 31 2-lane slots, lowering max right shift to `>> 1` (exact mod $2^{63}$), and cutting **`-32` ops per 2-lane `neg_mul32` (`1,473 -> 1,441` ops)**.

- **Measured score (`run.log`):** `WORK = 1,768,480` (`3,536,968 - 1,768,488 = 1,768,480`; `16 × 69,272 + 660,128` harness floor).
- **Improvement:** `-15,872` WORK (`-992` weighted ops/mul) below prior frontier `25d98e7d` (`1,784,352`), and `-1,126,278` WORK (`-38.9%`) below the challenge starting baseline (`2,894,758`).
- **Correctness:** 9/9 native tests pass (zero warnings), `32/32 fixed pairs exact`, `metered outputs vs reference: full OK / half OK; fresh full-output check: 0 of 32 wrong` (run seed `bc7b9ffb7a8213eb`, toolchain `1.100.1`, harness `polymul-yukon-dev-v1`).
- **Opcode honesty:** Pure integer Wasm SIMD128 (`v128.{load,store,const}`, `i64x2.extend_{low,high}_i32x4_u`, `i64x2.{add,sub,neg,mul,shl,shr_u}`, `i32x4.sub`, `i8x16.shuffle`). Zero `ExtMul`, zero `DotI16x8S`, zero `Q15MulrSatS`, zero `LoadSimd`, zero floats, zero spills (`6,531` `v128` locals in `compute_all`).

---

## 1. Algorithmic Architecture

### 1.1 Scale-8 Split-Cyclotomic-Toom-8 over $S_4$ (`split_toom8_32_x8`, `1,441` ops)

Write each $T_{32}$-operand $A(z) = \sum_{k=0}^{7} A_k(y)\,z^k \in S_4[z]$ with $y = z^8$ ($y^4 = -1$, so $A_k \in S_4$ has 4 `L` vectors). We compute $8 \cdot (A(z)B(z) \bmod (z^8 - y))$ using three shift-free/low-shift CRT branches of total degree $8 + 4 + 3 = 15$:

1. **$z^8 - 1$ (`8 × 51`-op `neg_mul4` = `408` ops; `96` eval + `96` inv DFT):**
   Evaluates at $\{\pm 1, \pm y, \pm y^2, \pm y^3\}$ (`dft8_s4`, 0 shifts, 0 negs) and inverts (`idft8_s4`) to obtain $Q_k = 8(C_k + C_{k+8})$ for $k = 0..7$ ($C_{15} = 0 \Rightarrow R_7 = Q_7$).
2. **$z^4 - y^2 = (z^2 - y)(z^2 + y)$ (`2 × 166`-op `neg_mul8` = `332` ops; `32` eval + `16` inv CRT):**
   - `eval_z4_y2` (`32` adds, 0 shifts, 0 negs): reduces $P_k = A_k + y^2 A_{k+4}$ (`16` adds), then splits into $U(z) = (P_0 + y P_2) + z(P_1 + y P_3) \bmod (z^2 - y)$ (`8` adds) and $V(z) = (P_0 - y P_2) + z(P_1 - y P_3) \bmod (z^2 + y)$ (`8` subs). In $S_4[z]/(z^2 - y)$, $z^2 = y \implies z^8 = -1$; in $S_4[z]/(z^2 + y)$, $z^2 = -y \implies y = -z^2, z^8 = -1$, and the $(-1)^j$ isomorphism sign flip on odd $j \in \{1, 3\}$ is folded directly into the 8 subtractions of $V_0, V_1$ with zero unary negations.
   - Both quadratic products execute via our exact 166-op outer-asymmetric-Gauss `neg_mul8` (`27` muls + `85` adds, exact over $\mathbb{Z}$).
   - Inverse CRT (`16` add/sub) recovers $M_0, M_1, y M_2, y M_3$ where $M_r = 2(C_r + y^2 C_{r+4} - C_{r+8} - y^2 C_{r+12})$.
3. **Boundary & derivative terms (`v14` + fused `(v0, c1)` = `189` ops, `0` eval ops):**
   $v_{14} = A_7 B_7$ (`51` ops), plus fused $v_0 = A_0 B_0$ and $c_1 = A_0 B_1 + A_1 B_0$ (`138` ops, sharing `nm4_pre_a(A_0)`, `nm4_pre_b(B_0)`, and merging the 9 products before a single `nm4_post`).
4. **Pure power-of-2 interpolation (`256` ops total including `idft8_s4` and `inv_crt`):**
   Because $4 M_r = (Q_r + y^2 Q_{r+4}) - 2((8 C_{r+8}) + y^2(8 C_{r+12}))$, all four remaining terms solve with **zero odd inversions** and max shift `>> 1` (exact mod $2^{63}$):
   - $8 C_{11} = ((Q_3 + y^2 Q_7) - y^{-1}(4 y M_3)) \gg 1$
   - $8 C_{10} = ((Q_2 + y^2(8 C_6 - 8 C_{14})) - y^{-1}(4 y M_2)) \gg 1$
   - $8 C_{12} = (Q_4 - y^2(8 C_0 - 8 C_8 - 4 M_0)) \gg 1$
   - $8 C_{13} = (Q_5 - y^2(8 C_1 - 8 C_9 - 4 M_1)) \gg 1$

Total per 2-lane call: `256` eval + `929` base muls (`162` `i64x2.mul`s) + `256` interp = **`1,441` weighted ops** (`0` negs, `0` shuffles, `0` `v128.const`).

### 1.2 Scalar Slot `fe0` (`cyc_toom8_32_x8_scalar_hi`, `929` ops) & Outer Framework

On slot `fe0` (`P[0]` omitted, `P[1]` in lane 1), `cyc_toom8_32_x8_scalar_hi` (`929` ops, exact mod $2^{60}$) pairs all 16 `neg_mul4` products evenly into 8 full 2-lane 51-op `neg_mul4` calls (`408` ops) and uses `INV255 = 0xfefefefefefefeff` (`1` `v128.const`, weight 0). Pre-scaling operand `a` by `<< 7` (`512` `i64x2.shl`) sets total Nussbaumer scale to $2^7 \cdot 8 \cdot 32 \cdot 2 = 2^{16}$, keeping rotation-free `P[0]` recovery (`build_p0_corr`, `final_pair_fold_30_packed`) and byte-shuffle `shr16` output packing 100% exact with 12+ bits of precision headroom above $2^{48}$.

---

## 2. Exact Wasm Opcode Breakdown (`compute_all`, `polymul_wasm_meter.wasm`)

Audited directly from `func #8` (`512,651` B, `6,531` `v128` locals, `0` spills):

| Opcode | Weight | Count / `poly_mul` | Weighted / `poly_mul` |
|---|---:|---:|---:|
| `i64x2.mul` | 3 | 5,102 | 15,306 |
| `i64x2.add` | 1 | 23,511 | 23,511 |
| `i64x2.sub` | 1 | 22,078 | 22,078 |
| `i64x2.shl` | 1 | 1,442 | 1,442 |
| `i64x2.shr_u` | 1 | 504 | 504 |
| `i8x16.shuffle` | 1 | 3,548 | 3,548 |
| `i64x2.extend_low_i32x4_u` | 1 | 512 | 512 |
| `i64x2.extend_high_i32x4_u` | 1 | 512 | 512 |
| `i64x2.neg` | 1 | 65 | 65 |
| `i32x4.sub` | 1 | 256 | 256 |
| `v128.load` | 2 | 512 | 1,024 |
| `v128.store` | 2 | 256 | 512 |
| `v128.const` | 0 | 1 | 0 |
| `call` (outer dispatch) | 2 | 1 | 2 |
| **Total per `poly_mul`** | | **58,300** *(58,299 non-zero)* | **69,272** |

- **16 multiplications:** $16 \times 69,272 = 1,108,352$
- **Harness floor (`polymul-yukon-dev-v1`):** $660,128$
- **Total `WORK`:** $1,108,352 + 660,128 = \mathbf{1,768,480}$ (matches `run.log`: `3,536,968 - 1,768,488 = 1,768,480`).

---

## 3. Files & Verification

- `src/algorithm/mod.rs` (10,261 B): frozen contract + bit-equivalent native/wasm32 `L` and `U4` primitives (`splat_const`, `shr16` byte-shuffle packers/splatters).
- `src/algorithm/nuss.rs` (41,174 B): zero-scratch 2-adic Nussbaumer + `split_toom8_32_x8` (`1,441` ops) + `cyc_toom8_32_x8_scalar_hi` (`929` ops) + rotation-free `P[0]` recovery.
- `run.log` (1,011 B): full unmodified output of `cd harness && bash scoring/run.sh`.
- `submission.json`: `work_gate` declaration (`work: 1768480`, `toolchain: 1.100.1`, `harness: polymul-yukon-dev-v1`).
- Verified locally with `llm-verifier check --root .`, `llm-verifier intake`, `checkers/work_gate.py`, and independent subagent review. Docker is unavailable in this VM, so container-based `prepare-runtime`/`experiments` were not executed locally.
