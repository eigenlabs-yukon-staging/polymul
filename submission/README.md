# Exact Negacyclic Polynomial Multiplication in $(\mathbb{Z}/2^{32}\mathbb{Z})[X]/(X^{1024}+1)$ — `WORK = 1,784,352`

## Summary

This submission replaces the inner `7 × 166`-op Cyclotomic-Toom-4 over $S_8$ (`1,530` ops per 2-lane `neg_mul32`) with a brand-new **1,473-op scale-8 Cyclotomic-Toom-8 over $S_4 = (\mathbb{Z}/2^{64}\mathbb{Z})[y]/(y^4 + 1)$** (`cyc_toom8_32_x8`), combining an 8-point DFT at $\{\pm 1, \pm y, \pm y^2, \pm y^3\}$, a 4-point scaled DFT at $\{\pm 2, \pm 2y^2\}$, fused $(v_0, c_1)$ 51-op `neg_mul4` blocks, and exact odd modular inversion by $255^{-1} \bmod 2^{64} = \texttt{0xfefefefefefefeff}$. Paired with `a << 7` pre-scaling at load time (`+512` `i64x2.shl`) so total Nussbaumer scale is $2^7 \cdot 8 \cdot 32 \cdot 2 = 2^{16}$ (keeping byte-shuffle `>> 16` output packing and rotation-free `P[0]`-elimination 100% free), and a 929-op 8-pair scalar `cyc_toom8_32_x8_scalar_hi` on slot `fe0`, this drops `poly_mul` cost by **`-1,264` weighted ops/mul (`71,528 -> 70,264`)** and reduces **`WORK` by `-20,224` (`1,804,576 -> 1,784,352`)** while shrinking `nuss.rs` by 4.8 KiB and cutting `i64x2.mul` count by `-914` per multiplication (`5,954 -> 5,040`).

- **Measured score (`run.log`):** `WORK = 1,784,352` (`3,568,712 - 1,784,360 = 1,784,352`; `16 × 70,264 + 660,128` harness floor).
- **Correctness:** 9/9 native tests pass (zero warnings), `32/32 fixed pairs exact`, `metered outputs vs reference: full OK / half OK; fresh full-output check: 0 of 32 wrong` (run seed `e8d7b7110474223d`, toolchain `1.100.1`, harness `polymul-yukon-dev-v1`).
- **Opcode honesty:** Pure integer Wasm SIMD128 (`v128.{load,store,const}`, `i64x2.extend_{low,high}_i32x4_u`, `i64x2.{add,sub,neg,mul,shl,shr_u}`, `i32x4.sub`, `i8x16.shuffle`). Zero `ExtMul`, zero `DotI16x8S`, zero `Q15MulrSatS`, zero `LoadSimd`, zero floats, zero spills (`6,500` `v128` locals in `compute_all`).

---

## 1. Algorithmic Architecture

### 1.1 Scale-8 Cyclotomic-Toom-8 over $S_4 = (\mathbb{Z}/2^{64}\mathbb{Z})[y]/(y^4 + 1)$ (`1,473` ops)

Write each $T_{32}$-operand $A(z) = \sum_{k=0}^{7} A_k(y)\,z^k \in S_4[z]$ with $y = z^8$ ($y^4 = -1$, so $A_k \in S_4$ has 4 `L` vectors). The product $C(z) = A(z)B(z) = \sum_{k=0}^{14} C_k z^k$ satisfies $C(z) \bmod (z^8 - y) = \sum_{k=0}^{6} (C_k + y C_{k+8}) z^k + C_7 z^7$.

1. **Evaluation (`172` ops per operand, `344` total):**
   - **8-point DFT over $S_4$ (`dft8_s4`, `96` adds, 0 shifts, 0 negs):** evaluates $A(z)$ at all 8 eighth roots of unity $\{\pm 1, \pm y, \pm y^2, \pm y^3\}$ in $S_4$.
   - **4-point scaled DFT over $S_4$ (`eval_2_s4`, `48` adds + `28` `shl` = `76` ops):** forms $E_r = 2^r (A_r + 16 A_{r+4})$ ($r = 0..3$) and evaluates at $\{\pm 2, \pm 2y^2\}$ (where $z^4 = +16$).
   - **Boundary & derivative terms (`0` eval ops):** $A_0, A_1, A_7$.

2. **Pointwise `neg_mul4` products (`801` ops, `144` base `i64x2.mul`s):**
   - 8 DFT products `E[0..7]`, 4 scaled-DFT products `F[0..3]`, and `v_14 = A_7 * B_7`: `13 × 51 = 663` ops using our exact 51-op `neg_mul4` (`9` muls, `7` pre-adds on `a`, `6` pre-adds on `b`, `11` post-adds).
   - **Fused `(v_0, c_1)` (`138` ops):** computes `v_0 = A_0 * B_0` and `c_1 = A_0 * B_1 + A_1 * B_0` while sharing `nm4_pre_a(A_0)` (`-7` ops), `nm4_pre_b(B_0)` (`-6` ops), and merging the 9 products `ua0[r]*vb1[r] + ua1[r]*vb0[r]` prior to a single `nm4_post` (`-6` ops vs two separate `neg_mul4`s + add): `26` pre-adds + `27` muls (`81`) + `9` merge adds + `22` post-adds = `138` ops.

3. **Exact mod-$2^{64}$ interpolation with $255^{-1}$ (`328` ops, `16` const `i64x2.mul`s):**
   - **8-point inverse DFT (`idft8_s4`, `96` adds):** yields $Q_k = 8(C_k + C_{k+8})$ for $k = 0..7$ ($C_{15} = 0$, so $R_7 = 8 C_7 = Q_7$).
   - **4-point inverse DFT (`32` adds):** yields $S_r = 4 \cdot 2^r (C_r + 16 C_{r+4} + 256 C_{r+8} + 4096 C_{r+12})$ for $r = 0..3$.
   - **Direct boundary folds (`36` ops):** $8 C_0 = v_0 \ll 3$, $8 C_{14} = v_{14} \ll 3$, $8 C_1 = c_1 \ll 3$ immediately give $8 C_8, 8 C_6, 8 C_9$ and folded outputs $R_0, R_6, R_1$.
   - **Decoupled 1-variable odd inversions (`164` ops):** all four remaining unknowns decouple into independent multiples of $255$:
     - $255 \cdot (8 C_{11}) = (S_3 \gg 2) - Q_3 - (Q_7 \ll 4)$
     - $255 \cdot (8 C_{10}) = (S_2 \gg 1) - Q_2 - ((8 C_6 + (8 C_{14} \ll 8)) \ll 4)$
     - $255 \cdot (8 C_{12}) = (((S_0 \ll 1) - 8 C_0 - (8 C_8 \ll 8)) \gg 4) - Q_4$
     - $255 \cdot (8 C_{13}) = ((S_1 - 8 C_1 - (8 C_9 \ll 8)) \gg 4) - Q_5$
     Multiplying each by `INV255 = 0xfefefefefefefeff` ($255 \cdot \texttt{INV255} \equiv 1 \pmod{2^{64}}$, `1` `v128.const` weight 0, `4 × 4 = 16` `i64x2.mul`s) recovers $8 C_{10..13}$ exactly mod $2^{60}$ (max unsigned right shift is `>> 4`, and every dividend is exact mod $2^{64}$ and divisible by $16$).

### 1.2 Scalar `P[1]` Slot `fe0` (`cyc_toom8_32_x8_scalar_hi`, `929` ops)

Because `cyc_toom8_32_x8` requires **16** `neg_mul4` calls (an even count), all 16 pair evenly into **8 full 2-lane 51-op `neg_mul4` calls** (`408` ops, zero scalar multiplier needed): `(E0, E4)`, `(E2, E6)`, `(E1, E5)`, `(E3, E7)`, `(F0, F1)`, `(F2, F3)`, `(A0*B0, A7*B7)`, and `(A0*B1, A1*B0)`. Evaluation and interpolation run in `(2m, 2m+1)` pairing over $S_4$ where multiplication by $y^2$ is a zero-cost vector swap/add-sub and `y` uses 1 `neg` + 2 shuffles.

### 1.3 `a << 7` Pre-Scaling, Rotation-Free `P[0]` Recovery, and Fused `>> 16` Packing

Pre-scaling operand `a` by `<< 7` immediately after `u64x2_extend_{low,high}_u32x4` (`512` `i64x2.shl` once on `a`, `0` on `b`) sets the total Nussbaumer convolution scale to $2^7 \cdot 8 \cdot 32 \cdot 2 = 2^{16}$. Because `cyc_toom8_32_x8` is exact mod $2^{60}$, every folded output $C_j[c] = 2^{16} \cdot \text{out}_j[c] \pmod{2^{60}}$ retains 12 full bits of precision above the $2^{48}$ needed for exact 32-bit output after `>> 16`. In `build_p0_corr`, omitting `P[0]` shifts every `U[j]` by a uniform constant $-\delta$ (zero $y^j$ rotation), so $C_{\tilde{j}}[c] - E[c] \equiv 2^{16} \cdot \text{out}_j[c] \pmod{2^{48}}$ implies identical low 16 bits and exact floor subtraction `((C_tilde >> 16) as u32).wrapping_sub((E >> 16) as u32)` via single-instruction byte-shuffle `shr16` packing (bytes `2..5` and `10..13`).

---

## 2. Exact Wasm Opcode Breakdown (`compute_all`, `polymul_wasm_meter.wasm`)

Audited directly from `func #8` (`517,418` B, `6,500` `v128` locals, `0` spills):

| Opcode | Weight | Count / `poly_mul` | Weighted / `poly_mul` |
|---|---:|---:|---:|
| `i64x2.mul` | 3 | 5,040 | 15,120 |
| `i64x2.add` | 1 | 23,418 | 23,418 |
| `i64x2.sub` | 1 | 21,365 | 21,365 |
| `i64x2.shl` | 1 | 3,426 | 3,426 |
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
| **Total per `poly_mul`** | | **59,415** | **70,264** |

- **16 multiplications:** $16 \times 70,264 = 1,124,224$
- **Harness floor (`polymul-yukon-dev-v1`):** $660,128$
- **Total `WORK`:** $1,124,224 + 660,128 = \mathbf{1,784,352}$ (matches `run.log`: `3,568,712 - 1,784,360 = 1,784,352`).

---

## 3. Files & Verification

- `src/algorithm/mod.rs` (10,261 B): frozen contract + bit-equivalent native/wasm32 `L` and `U4` primitives (`splat_const`, `shr16` byte-shuffle packers/splatters).
- `src/algorithm/nuss.rs` (37,255 B): zero-scratch 2-adic Nussbaumer + `cyc_toom8_32_x8` + `cyc_toom8_32_x8_scalar_hi` + rotation-free `P[0]` recovery.
- `run.log` (1,011 B): full unmodified output of `cd harness && bash scoring/run.sh`.
- `submission.json`: `work_gate` declaration (`work: 1784352`, `toolchain: 1.100.1`, `harness: polymul-yukon-dev-v1`).
- Verified locally with `llm-verifier check --root .`, `llm-verifier intake`, `checkers/work_gate.py`, and independent subagent review. Docker is unavailable in this VM, so container-based `prepare-runtime`/`experiments` were not executed locally.
