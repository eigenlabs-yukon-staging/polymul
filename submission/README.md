# Exact Negacyclic Polynomial Multiplication in $(\mathbb{Z}/2^{32}\mathbb{Z})[X]/(X^{1024}+1)$ — `WORK = 1,756,832`

## Summary

This submission introduces an algebraic **`(1 - y)`-fused `R = 8` multiplication and reconstruction** for the boundary terms `{v0, c1, v14}` inside `split_toom8_32_x8` (`1,433 -> 1,420` ops, `-13` ops/call) and `split_toom8_32_x8_scalar_hi` (`878 -> 868` ops, `-10` ops on `fe0`), saving **`413` weighted ops/mul = `-6,608` WORK** (`-126` `i64x2.mul`s, `-29` add/sub, `-5` shuffles, `-1` neg per `poly_mul`) while keeping every output exact mod $2^{63}$ with zero odd inversions, zero spills, and zero prohibited opcodes:

1. **Algebraic `(1 - y)` Factorization of `{v0, c1, v14}` in Reconstruction:** In `split_toom8_32_x8`, the three boundary products $v_0 = A_0 B_0$, $c_1 = A_0 B_1 + A_1 B_0$, and $v_{14} = A_7 B_7$ appear in $(r_0, r_4)$, $(r_1, r_5)$, and $(r_6, r_2)$ solely through $w_k = 8(1 - y) C_k \in S_4 = (\mathbb{Z}/2^{64}\mathbb{Z})[y]/(y^4 + 1)$:
   - $r_0 = y q_0 + w_0$, and $h_4 = \lfloor (q_4 + y^2(q_0 + m_{0,4})) / 2 \rfloor \equiv 8 C_{12} + 8 y^2 C_0 \pmod{2^{63}}$, so $r_4 = (q_4 + y^2 w_0 - h_4) + y h_4 \equiv 8 C_4 + 8 y C_{12} \pmod{2^{63}}$ (and identically for $(r_1, r_5)$ with $w_1$).
   - $r_6 = q_6 - w_{14}$, and $h_2 = \lfloor (q_2 + y^2 q_6 - y^{-1}(y m_{2,4})) / 2 \rfloor \equiv 8 C_{10} + 8 y^2 C_{14} \pmod{2^{63}}$, so $r_2 = (q_2 + y^2 w_{14} - h_2) + y h_2 \equiv 8 C_2 + 8 y C_{10} \pmod{2^{63}}$.
   Each of $(r_0, r_4)$, $(r_1, r_5)$, and $(r_6, r_2)$ drops from `36 -> 32` ops (`-12` ops/call in reconstruction, eliminating `c8_8`, `c9_8`, `c6_8`, `c0_8 - c8_8`, `c1_8 - c9_8`, and `c6_8 - c14_8`).
2. **Exact `R = 8`, `52`-op `(1 - y) * T_4` Multiplier (`neg_mul4_1my`):** While $1 \cdot T_4$ has minimum exact power-of-2 rank $R = 9$ (`51` ops), multiplying the output by $(1 - y)$ drops the mod-2 short-product degree from 4 to 3 and admits an exact `R = 8`, `C = 1`, zero-shift, zero-neg bilinear scheme over $\mathbb{Z}$ (`8` pre-a + `8` pre-b + `8` `i64x2.mul` + `12` post = `52` ops). Using `neg_mul4_1my` directly for $w_{14}$ (`52` ops) and fused $(w_0, w_1)$ (`24` muls, `136` ops) cuts `4` `i64x2.mul`s and `13` total ops per `split_toom8_32_x8` call (`-403` ops across 31 calls).
3. **Scalar `fe0` Simplification (`878 -> 868` ops, `-10` ops):** Applying `neg_mul4_1my` to `(P1, P2)` and linear `[L; 2]` pairing `[(x0, x1), (x2, x3)]` for `(w14, q6, r6, r2)` eliminates `q6d_7` (`-4` shuffles), `p_mul_y_eo` (`-1` neg, `-1` shuffle), `c89_8`, `c6_8`, `c6_diff`, and `2` output shuffles.

- **Measured score (`run.log`):** `WORK = 1,756,832` (`3,513,672 - 1,756,840 = 1,756,832`; `16 × 68,544 + 660,128` harness floor).
- **Improvement:** `-6,608` WORK (`-413` weighted ops/mul) below prior frontier `fee85813` (`1,763,440`), `-51,280` WORK below `4e8e44aa` (`1,808,112`), and `-1,137,926` WORK (`-39.3%`) below the challenge starting baseline (`2,894,758`).
- **Correctness:** 9/9 native tests pass (zero warnings), `32/32 fixed pairs exact`, `metered outputs vs reference: full OK / half OK; fresh full-output check: 0 of 32 wrong` (run seed `20881b371cb7cce4`, toolchain `1.100.1`, harness `polymul-yukon-dev-v1`).
- **Opcode honesty:** Pure integer Wasm SIMD128 (`v128.{load,store,const}`, `i64x2.extend_{low,high}_i32x4_u`, `i64x2.{add,sub,neg,mul,shl,shr_u}`, `i32x4.sub`, `i8x16.shuffle`). Zero `ExtMul`, zero `DotI16x8S`, zero `Q15MulrSatS`, zero `LoadSimd`, zero floats, zero spills (`6,472` `v128` locals in `compute_all`).

---

## 1. Algorithmic Architecture

### 1.1 Exact `R = 8` `(1 - y) * T_4` Scheme (`neg_mul4_1my`, `52` ops)

Over $S_4 = (\mathbb{Z}/2^{64}\mathbb{Z})[y]/(y^4 + 1)$, the rank-8 bilinear decomposition computes $(1 - y)(a \cdot b) \bmod (y^4 + 1)$ exactly over $\mathbb{Z}$ with zero shifts and zero unary negations:
- `nm4_1my_pre_a` (`8` add/sub): forms `[a0+a1-a2+a3, a0+a1+a2-a3, a1, a0+a3, a0+a2, a3, a0-a2, a1+a2]`
- `nm4_1my_pre_b` (`8` add/sub): forms `[b0-b1+b2, b3, 2b0-b1+b3, b1-b2+b3, b0-b2+2b3, b1+b3, b0+b2, b0]`
- `8` `i64x2.mul` products `m[0..7]` (`24` weighted ops)
- `nm4_1my_post` (`12` add/sub): reconstructs the 4 coefficients of $(1 - y)(a \cdot b)$ via transposed SLP (`s0 = m0 + m3`, `s1 = m7 - m2`, `s2 = m1 + m7`).

In `split_toom8_32_x8`, `w0_raw` and `w1_raw` share `ua0, ua1, vb0, vb1` and fuse the `8` cross-product sums before a single `nm4_1my_post` (`16 + 16 + 24*3 + 8 + 24 = 136` ops vs `138` ops previously), while `w14_raw` costs `52` ops (`vs 51`). Combined with the `-12`-op reconstruction simplification across `(r0, r4)`, `(r1, r5)`, and `(r6, r2)`, net cost per `split_toom8_32_x8` drops from `1,433 -> 1,420` ops (`-13` ops, `-4` `i64x2.mul`s).

### 1.2 Full Multiplier Pipeline

All 31 2-lane frequencies use `split_toom8_32_x8` (`1,420` ops, `152` `i64x2.mul`s, zero negs/shuffles); slot `fe0` uses end-to-end `[L; 4]`-paired `split_toom8_32_x8_scalar_hi` (`868` ops, `76` `i64x2.mul`s); outer transforms use shuffle-fused `a << 8` unpack (`U4::unpack_pair_shl8`), `(2p, 2p+1)`-lockstep forward DIT, `(U, V)`-lockstep inverse DIT, `>> 1` output/recovery absorbing all `16` `yv31 << 1` shifts, rotation-free `i32x4` `P[0]` recovery, and byte-shuffle fused `>> 16` output packing.

---

## 2. Exact Wasm Opcode Breakdown (`compute_all`, `polymul_wasm_meter.wasm`)

Audited directly from `func #8` (`525,551` B, `6,472` `v128` locals, `0` spills):

| Opcode | Weight | Count / `poly_mul` | Weighted / `poly_mul` |
|---|---:|---:|---:|
| `i64x2.mul` | 3 | 4,788 | 14,364 |
| `i64x2.add` | 1 | 24,774 | 24,774 |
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
| **Total per `poly_mul`** | | **58,200** | **68,544** |

- **16 multiplications:** $16 \times 68,544 = 1,096,704$
- **Harness floor (`polymul-yukon-dev-v1`):** $660,128$
- **Total `WORK`:** $1,096,704 + 660,128 = \mathbf{1,756,832}$ (matches `run.log`: `3,513,672 - 1,756,840 = 1,756,832`).

---

## 3. Files & Verification

- `src/algorithm/mod.rs` (11,543 B): frozen contract + bit-equivalent native/wasm32 `L` and `U4` primitives (`U4::unpack_pair_shl8`).
- `src/algorithm/nuss.rs` (45,845 B): zero-scratch 2-adic Nussbaumer + `a << 8` shuffle-fused load + `neg_mul8_x4` (`170` ops) + `neg_mul4_1my` (`R = 8`, `52` ops) + `(1 - y)`-fused `split_toom8_32_x8` (`1,420` ops) + `[L; 4]`-paired `split_toom8_32_x8_scalar_hi` (`868` ops) + `>> 1` output/recovery absorbing `yv31 << 1`.
- `run.log` (1,010 B): full unmodified output of `cd harness && bash scoring/run.sh`.
- `submission.json`: `work_gate` declaration (`work: 1756832`, `toolchain: 1.100.1`, `harness: polymul-yukon-dev-v1`).
- Verified locally with `llm-verifier check --root .`, `llm-verifier intake`, `checkers/work_gate.py`, and independent subagent review. Docker is unavailable in this VM, so container-based `prepare-runtime`/`experiments` were not executed locally.
