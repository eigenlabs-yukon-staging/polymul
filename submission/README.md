# Exact Negacyclic Polynomial Multiplication in $(\mathbb{Z}/2^{32}\mathbb{Z})[X]/(X^{1024}+1)$ — `WORK = 1,764,480`

## Summary

This submission replaces the 27-mul `166`-op `neg_mul8` + `16` `<< 2` CRT shifts inside scale-8 Split-Cyclotomic-Toom-8 over $S_4 = (\mathbb{Z}/2^{64}\mathbb{Z})[y]/(y^4 + 1)$ with a new **exact 24-mul `170`-op scale-4 `neg_mul8_x4`** (Cyclotomic-Toom-4 over $S_2 = (\mathbb{Z}/2^{64}\mathbb{Z})[y]/(y^2 + 1)$ with fused $(1 - y)$ output reconstruction) and unifies the scalar slot `fe0` onto **`split_toom8_32_x8_scalar_hi` (`927` ops)** via the $z = y^2 w$ isomorphism. Because `neg_mul8_x4` directly produces $4(u u', v v')$, the `z^4 - y^2` inverse CRT outputs $(m_0, m_1, y m_2, y m_3)$ are already scaled by $4 \cdot 2 = 8$, eliminating all `16` `<< 2` shifts per 2-lane call (`8` per `neg_mul8_x4`, net `162` vs `166` ops) and all `8` `<< 2` shifts on slot `fe0`. The entire multiplier now runs with **zero odd inversions (`INV255` eliminated), zero `v128.const` instructions, under 5,000 `i64x2.mul`s per 1024-point product (`4,914`), and exact mod-$2^{63}$ precision across all 63 frequencies**.

- **Measured score (`run.log`):** `WORK = 1,764,480` (`3,528,968 - 1,764,488 = 1,764,480`; `16 × 69,022 + 660,128` harness floor).
- **Improvement:** `-4,000` WORK (`-250` weighted ops/mul: `-8 × 31 - 2 = -250`) below prior frontier `d2bde47d` (`1,768,480`), `-43,632` WORK below `4e8e44aa` (`1,808,112`), and `-1,130,278` WORK (`-39.0%`) below the challenge starting baseline (`2,894,758`).
- **Correctness:** 9/9 native tests pass (zero warnings), `32/32 fixed pairs exact`, `metered outputs vs reference: full OK / half OK; fresh full-output check: 0 of 32 wrong` (run seed `f2aeb78c9d244874`, toolchain `1.100.1`, harness `polymul-yukon-dev-v1`).
- **Opcode honesty:** Pure integer Wasm SIMD128 (`v128.{load,store}`, `i64x2.extend_{low,high}_i32x4_u`, `i64x2.{add,sub,neg,mul,shl,shr_u}`, `i32x4.sub`, `i8x16.shuffle`). Zero `v128.const`, zero `ExtMul`, zero `DotI16x8S`, zero `Q15MulrSatS`, zero `LoadSimd`, zero floats, zero spills (`6,790` `v128` locals in `compute_all`).

---

## 1. Algorithmic Architecture

### 1.1 Exact 24-Mul Scale-4 `neg_mul8_x4` (`170` ops, net `162` ops inside `split_toom8_32_x8`)

Write $A(w) = \sum_{k=0}^{3} A_k(y)\,w^k \in S_2[w]$ with $y = w^4$ ($y^2 = -1$, $A_k = [a[k], a[k+4]] \in S_2$). Then $A(w)B(w)$ has 7 coefficients $C_0..C_6 \in S_2$, and $4(A B \bmod (w^8+1))$ is computed exactly over $\mathbb{Z}$ with only **24 multiplications** (down from 27):

1. **$w^4 - 1$ (`4`-pt DFT + `4 × nm2_sym` + `4`-pt IDFT = `104` ops, `12` muls):**
   `dft4_s2` evaluates at $\{1, y, -1, -y\}$ (`16` adds per operand), multiplies via 4 symmetric 3-mul `nm2_sym` blocks (`12` muls, `20` adds), and inverts (`16` adds) to produce $Q_k = 4(C_k + C_{k+4})$ for $k = 0..3$ ($C_7 = 0 \Rightarrow R_3 = Q_3$).
2. **Fused $(1 - y)$ reconstruction for $\{C_0, C_1, C_6\}$ (`66` ops, `12` muls):**
   For any `nm2_sym` product $C = [p_0 - p_1,\; p_2 - p_0 - p_1]$ ($p_0 = a_0 b_0$, $p_1 = a_1 b_1$, $p_2 = (a_0+a_1)(b_0+b_1)$), multiplication by $(1 - y)$ cancels $p_0$ and $p_1$ symmetrically:
   $$(1 - y) \cdot [p_0 - p_1,\; p_2 - p_0 - p_1] = [p_2 - 2 p_1,\; p_2 - 2 p_0].$$
   Hence $R_0 = y Q_0 + 4(1 - y) C_0$, $R_1 = y Q_1 + 4(1 - y) C_1$ (fusing `A_0 B_0` and `A_0 B_1 + A_1 B_0` into 9 muls + 3 mul-adds), and $R_2 = Q_2 - 4(1 - y) C_6$ are reconstructed directly from `p2 << 2`, `p0 << 3`, `p1 << 3` (`9` shifts, `12` post-adds), saving 2 ops per block (`6` ops total) over separate `nm2_sym` post-adds + `<< 2` + `R_k` assembly.

Total for `neg_mul8_x4`: `24` `i64x2.mul` (`72`) + `89` add/sub + `9` `shl` = **`170` weighted ops** (`0` right shifts, `0` negs, `0` shuffles). Inside `split_toom8_32_x8`, two `neg_mul8_x4` calls (`340` ops) replace `2 × 166 + 16` (`348` ops), cutting `split_toom8_32_x8` from `1,441` to **`1,433` ops** (`156` `i64x2.mul`s, `-8` ops × 31 = `-248` ops/mul).

### 1.2 Unified Scalar Slot `fe0` (`split_toom8_32_x8_scalar_hi`, `927` ops)

On slot `fe0` (`P[0]` omitted, `P[1]` in lane 1), `split_toom8_32_x8_scalar_hi` uses the same Split-Cyclotomic-Toom-8 decomposition with the **$z = y^2 w$ isomorphism** on the $z^2 + y$ branch (`y = w^2` on both $z^2 - y$ and $z^2 + y$, zero extra negs in `eval_z4_y2_p` and inverse CRT), pairing all 12 `neg_mul4` products into 6 full 2-lane calls and pairing both quadratic branches into a single 2-lane `170`-op `neg_mul8_x4` call. Cost drops from `929` to **`927` ops** (`78` `i64x2.mul`s), completely removing `INV255` and `v128.const` and lifting slot `fe0` precision from mod $2^{60}$ to **exact mod $2^{63}$** (15 full bits of headroom above $2^{48}$).

---

## 2. Exact Wasm Opcode Breakdown (`compute_all`, `polymul_wasm_meter.wasm`)

Audited directly from `func #8` (`517,540` B, `6,790` `v128` locals, `0` spills):

| Opcode | Weight | Count / `poly_mul` | Weighted / `poly_mul` |
|---|---:|---:|---:|
| `i64x2.mul` | 3 | 4,914 | 14,742 |
| `i64x2.add` | 1 | 24,173 | 24,173 |
| `i64x2.sub` | 1 | 21,681 | 21,681 |
| `i64x2.shl` | 1 | 1,473 | 1,473 |
| `i64x2.shr_u` | 1 | 504 | 504 |
| `i8x16.shuffle` | 1 | 3,560 | 3,560 |
| `i64x2.extend_low_i32x4_u` | 1 | 512 | 512 |
| `i64x2.extend_high_i32x4_u` | 1 | 512 | 512 |
| `i64x2.neg` | 1 | 71 | 71 |
| `i32x4.sub` | 1 | 256 | 256 |
| `v128.load` | 2 | 512 | 1,024 |
| `v128.store` | 2 | 256 | 512 |
| `call` (outer dispatch) | 2 | 1 | 2 |
| **Total per `poly_mul`** | | **58,425** | **69,022** |

- **16 multiplications:** $16 \times 69,022 = 1,104,352$
- **Harness floor (`polymul-yukon-dev-v1`):** $660,128$
- **Total `WORK`:** $1,104,352 + 660,128 = \mathbf{1,764,480}$ (matches `run.log`: `3,528,968 - 1,764,488 = 1,764,480`).

---

## 3. Files & Verification

- `src/algorithm/mod.rs` (10,232 B): frozen contract + bit-equivalent native/wasm32 `L` and `U4` primitives (`shr16` byte-shuffle packers/splatters).
- `src/algorithm/nuss.rs` (41,754 B): zero-scratch 2-adic Nussbaumer + `neg_mul8_x4` (`170` ops) + `split_toom8_32_x8` (`1,433` ops) + `split_toom8_32_x8_scalar_hi` (`927` ops) + rotation-free `P[0]` recovery.
- `run.log` (1,011 B): full unmodified output of `cd harness && bash scoring/run.sh`.
- `submission.json`: `work_gate` declaration (`work: 1764480`, `toolchain: 1.100.1`, `harness: polymul-yukon-dev-v1`).
- Verified locally with `llm-verifier check --root .`, `llm-verifier intake`, `checkers/work_gate.py`, and independent subagent review. Docker is unavailable in this VM, so container-based `prepare-runtime`/`experiments` were not executed locally.
