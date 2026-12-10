# Zero-Scratch Lockstep `(A, B)` / `(U, V)` Half-DIF 2-Adic Nussbaumer Convolution with Scale-4 7-Point Cyclotomic-Toom-4, 166-Op Mixed High-Unit `neg_mul8`, and Byte-Shuffle Fused `>> 8`

**Reported `WORK`: `1,816,512`**
- Baseline (polymul.best record 0073): `2,894,758` — reduction: **-1,078,246 WORK (-37.25% total; -48.25% algorithm WORK** after subtracting the immovable `660,128` harness pair-generation, checksum, and loop floor).

All arithmetic is **100% exact wrapping integer arithmetic in $(\mathbb{Z}/2^{64}\mathbb{Z})[X]/(X^{1024}+1)$**, implemented in two compact, zero-warning, std-only Rust files (`src/algorithm/mod.rs` 6,551 B + `src/algorithm/nuss.rs` 29,507 B; **35.2 KiB total**). Every executed WebAssembly instruction (`i64x2.mul` at weight 3, `v128.load`/`v128.store`/`call` at weight 2, `i64x2` add/sub/neg/shl/shr_u, `i64x2.extend_{low,high}_i32x4_u`, and `i8x16.shuffle` at weight 1) matches the exact cost semantics specified in `rules.md`, with **zero floating-point operations, zero odd-divisor constants, zero `LoadSimd` (`v128.load_splat`/`load32x2_u`/`load_lane`), zero scalar ALU, zero branches, zero scratch memory, and zero heap allocations**.

---

## 1. What Changed and Why It Lowers `WORK`

1. **166-Op Exact Mixed High-Unit Negacyclic-8 Multiplier (`neg_mul8`, `27` `i64x2.mul` + `85` `i64x2.add/sub` = `166` Weighted Ops, Exact over $\mathbb{Z}$):**
   Standard 3-level Karatsuba / symmetric Gauss over $S_8 = \mathbb{Z}[y]/(y^8+1)$ costs `173+` ops; uniform `[5,7,7]` `neg_mul4` blocks inside outer asymmetric Gauss bottom out at `168` ops; and uniform `uniq = (8,8,8)` duplicate-vector `[6,6,7]` blocks bottom out at `167` ops (`LB = 162`). By analyzing the exact asymmetry of outer Gauss — where `P0 = Ae * (Be + Bo)` on `(Ce + Co)` receives raw inputs on `A` and sums on `B, W`, while `P1 = (Ae - u Ao) * Bo` on `(-Ce)` and `P2 = (Ao - Ae) * Be` on `(Co)` receive sums on `A` and raw inputs on `B, W` — we combine:
   - a duplicate-vector `uniq = (8,8,8)`, `units = (2,2,2)` 51-op `neg_mul4` block on `P0` (`6` non-units on `Ae`, `8` targets on `Be+Bo`, `8` targets on `Ce+Co`), with
   - two high-unit `(uniq, units) = ((9,3), (9,4), (9,4))` 51-op `neg_mul4` blocks (with small integer coefficients in `{-2, -1, 0, 1, 2}`, synthesized purely from additions/subtractions with zero shifts) on `P1` and `P2` (`9` targets on `Ae - u Ao` / `Ao - Ae` with `3` basis sums already included, and only `9 - 4 = 5` non-unit targets per raw `B` and `W` block!).

   This lowers the additive lower bound from `162` to **`160`** (`pa_lb = 6 + 9 + 9 = 24`, `pb_lb = 8 + 5 + 5 = 18`, `pw_lb = 8 + 5 + 5 = 18`) and yields a **166-op exact integer `neg_mul8`**: `27` `i64x2.mul` + `25` pre-adds on `a` (`1` helper) + `21` pre-adds on `b` (`3` helpers) + `39` post-adds (`pw = 20` with `2` helpers, transposed via `20 + 27 - 8 = 39` with zero unary negations) = `81 + 85 = 166` weighted ops, exact over $\mathbb{Z}$ with zero shifts and zero divisions.

2. **Byte-Shuffle Fused `>> 8` Output Packing (`L::pack_u32x4_shr8`, `-512` `i64x2.shr_u` = `-8,192` WORK):**
   Because the pointwise `neg_mul32` multiplier returns **scale `4`** (`4 * (a * b)`), the 64-point inverse Nussbaumer DFT produces total scale `64 * 4 = 256 = 2^8` (exact modulo $2^{63}$). On little-endian `wasm32`, `L::pack_u32x4_shr8(a, b)` extracts `((x >> 8) as u32)` from bytes `1..4` of each 64-bit lane across four lanes simultaneously in a single `i8x16.shuffle::<1,2,3,4, 9,10,11,12, 17,18,19,20, 25,26,27,28>(a.0, b.0)`. This completely eliminates all `512` `i64x2.shr_u` instructions from `final_pair_fold` (`0` extra shuffles compared to standard low-32-bit packing).

3. **Scale-4 7-Point Cyclotomic-Toom-4 over $S_8 = (\mathbb{Z}/2^{64}\mathbb{Z})[y]/(y^8 + 1)$ (`cyc_toom4_32_x4`, `1,530` Weighted Ops / 2-Slot Pair, Zero Odd Divisions):**
   Writing $z^{32} + 1 = (z^4)^8 + 1$ with $y = z^4$, each length-32 slot polynomial $a(z) \in T = (\mathbb{Z}/2^{64}\mathbb{Z})[z]/(z^{32}+1)$ decomposes as a degree-3 polynomial over $S_8 = (\mathbb{Z}/2^{64}\mathbb{Z})[y]/(y^8+1)$:
   $$a(z) = p_0(y) + p_1(y)\,z + p_2(y)\,z^2 + p_3(y)\,z^3, \qquad p_r[j] = a[4j + r] \quad (r \in 0..4,\; j \in 0..8).$$
   In $S_8$, $w = y^2$ and $i = y^4$ satisfy $w^2 = i$, $i^2 = -1$, and $w^4 = -1$. Evaluating both operands at the **7 root-of-unity points**
   $$\{0,\; \infty,\; 1,\; -1,\; i,\; -i,\; w\}$$
   requires **zero shifts** and **zero odd divisions** (`88` add/sub per operand = `176` total), reducing each parallel 2-slot negacyclic-32 product to **7** `neg_mul8` calls (`7 × 166 = 1,162` weighted ops). Interpolation + folding at scale `4` requires only `192` ops (`160` add/sub + `24` `shl` + `8` `shr_u`, with `>> 1` pulled after `fold_y8` on $r_1$, and `d51 = w_inv * (ev - 4*C(w)) + i*q3` fusing all rotations with `0` `i64x2.neg`s), bringing total shifts across the entire 1024-pt multiplication down to just `768` `shl` and `256` `shr_u`.

4. **Lockstep `(A, B)` Forward / Direct `pw_32_to_uv` / Lockstep `(U, V)` Inverse Half-DIF & Zero-Scratch Execution (`compute_all`):**
   - `Plan` is zero-sized (`pub struct Plan;`, zero `dlmalloc` ops).
   - `load_all_ab` loads `a` and `b` once (`512` `v128.load`s, `512` shuffles, `1,024` extends) into `(a[j + 32*c], b[j + 32*c])` so both `fwd_dif32_even_ab` and `fwd_dif32_odd_ab` run in lockstep with `0` shuffles and `0` emitted negations (LLVM folds all forward `rot32` and `dif_bfly32_odd_h16` negations into `add`/`sub` swaps across `dif_bfly32_odd_h16` and `dif32_tail_ab`).
   - `pw_32_to_uv` transposes each `(fe[m], fo[m])` pair directly into `(Ae[m], Ao[m])` and `(Be[m], Bo[m])` (`2,048` shuffles), so `cyc_toom4_32_x4` outputs `(Pe[m], Po[m])` directly in lockstep `(U, V)` layout (`0` post-pointwise interleaving shuffles).
   - `dit32_inv_uv` runs ONE 32-point inverse DIT DFT in lockstep (`0` shuffles, `0` negs), and `final_pair_fold` pairs adjacent digits `(2p, 2p+1)` (`1,024` shuffles, `16` `i64x2.neg`s — one per pair at `c = 31 - 2p`, `0` shifts) followed by `pack_u32x4_shr8` (`256` shuffles, `256` `v128.store`s into `MaybeUninit<[u32; 1024]>`).
   - On native targets, major helper stages (`load_all_ab`, `dif32_tail_ab`, `fwd_dif32_*`, `dit32_inv_uv`, `pw_32_to_uv`, `cyc_toom4_32_x4`, `neg_mul8`, `compute_all`) carry `#[cfg_attr(not(target_arch = "wasm32"), inline(never))]` so both debug and release native builds pass default-stack `cargo test --locked` cleanly.

---

## 2. Algebraic Proof of Exactness Modulo $2^{32}$

1. **Exactness of `neg_mul8` in $S_8 = (\mathbb{Z}/2^{64}\mathbb{Z})[y]/(y^8+1)$:**
   The 27 bilinear products $m_0, \dots, m_{26}$ in `neg_mul8` implement a rank-27 integer bilinear decomposition $\sum_{r=0}^{26} (u_r \cdot a)(v_r \cdot b)\, w_r$ with $u_r, v_r, w_r \in \{-2, -1, 0, 1, 2\}^8$ satisfying $\sum_{r=0}^{26} u_{r,i} v_{r,j} w_{r,k} = (-1)^{\lfloor (i+j)/8 \rfloor} \delta_{(i+j) \bmod 8,\, k}$ identically over $\mathbb{Z}$ for all $i, j, k \in \{0,\dots,7\}$. Because every operation in `neg_mul8` is wrapping 64-bit addition, subtraction, or multiplication (zero shifts, zero divisions), `neg_mul8(a, b)` equals $a(y)b(y) \bmod (y^8+1)$ exact modulo $2^{64}$.

2. **Scale-4 7-Point Cyclotomic-Toom-4 Exactness Modulo $2^{63}$:**
   Let $C(z) = a(z) b(z) = \sum_{k=0}^{6} c_k z^k \in S_8[z]$ with $c_k \in S_8$. We want $4(c_0 + y c_4, c_1 + y c_5, c_2 + y c_6, c_3)$ in $S_8^4$:
   - The 4-point inverse DFT on $(C(1), C(-1), C(i), C(-i))$ computes $q_0 = 4(c_0 + c_4)$, $q_1 = 4(c_1 + c_5)$, $q_2 = 4(c_2 + c_6)$, and $q_3 = 4 c_3 = r_3$, all exact mod $2^{64}$.
   - Using $v_0 = C(0) = c_0$ and $v_6 = C(\infty) = c_6$, $4 c_4 = q_0 - 4 v_0$ and $4 c_2 = q_2 - 4 v_6$, so $r_0 = 4 c_0 + y(4 c_4)$ and $r_2 = 4 c_2 + y(4 c_6)$ are exact mod $2^{64}$.
   - At $w = y^2$ ($w^2 = i$, $w^4 = -1$, $w^{-1} = -y^6$),
     $$4 C(w) = (4 c_0 - 4 c_4) + i(4 c_2 - 4 c_6) + w(4 c_1 - 4 c_5) + i w (4 c_3).$$
     Setting $\text{ev} = (4c_0 - 4c_4) + i(4c_2 - 4c_6)$ and $\text{rem\_neg} = \text{ev} - 4 C(w) = -w(4c_1 - 4c_5) - iw(4c_3)$ gives
     $$d_{51} = w^{-1} \cdot \text{rem\_neg} + i q_3 = 4(c_5 - c_1) \pmod{2^{64}}.$$
     Hence $c_{1,8} = q_1 - d_{51} = 8 c_1$ and $c_{5,8} = q_1 + d_{51} = 8 c_5$ are exact mod $2^{64}$, so $r_{1,8} = 8(c_1 + y c_5)$ is exact mod $2^{64}$ and unsigned shift $r_1 = r_{1,8} \gg 1$ equals $4(c_1 + y c_5)$ exact modulo **$2^{63}$**.

3. **64-Point Half-DIF Nussbaumer Identity & Free `>> 8` Scaling Modulo $2^{55}$:**
   Writing $A(X) = \sum_{j=0}^{31} a_j(y) X^j$ and $B(X) = \sum_{j=0}^{31} b_j(y) X^j$ with $y = X^{32}$, the exact product in $(\mathbb{Z}/2^{64}\mathbb{Z})[X]/(X^{1024}+1)$ is $\sum_{j=0}^{31} (f_j(y) + y f_{j+32}(y)) X^j$, where $(f_0, \dots, f_{63})$ is the length-64 cyclic convolution of zero-padded $(a_0,\dots,a_{31})$ and $(b_0,\dots,b_{31})$ over $T = (\mathbb{Z}/2^{64}\mathbb{Z})[y]/(y^{32}+1)$. For every $m \not\equiv 0 \pmod{64}$ with $m = 2^v u$ ($u$ odd, $0 \le v \le 5$), $\sum_{k=0}^{63} y^{mk} = \prod_{r=0}^{5}(1 + y^{2^r m}) = 0$ in $T$ because factor $r = 5 - v$ is $1 + y^{32u} = 0$. Separating $k = 2m$ and $k = 2m+1$ yields $F_j = U_j + y^{-j} V_j$ and $F_{j+32} = U_j - y^{-j} V_j$, so $P_k \equiv 4 A_k B_k \pmod{2^{63}}$ implies $F_j \equiv 256 f_j \pmod{2^{63}}$ and $F_j + y F_{j+32} \equiv 2^8 C_j \pmod{2^{63}}$. Therefore $(2^8 C_j) \gg 8$ equals $C_j$ exact modulo **$2^{55}$** (**23 bits of precision headroom above $2^{32}$**), and extracting bytes `1..4` via `L::pack_u32x4_shr8` computes `((2^8 C_j) >> 8) as u32`, which equals $C_j$ exact modulo $2^{32}$ for all inputs.

---

## 3. Exact Weighted Operation Accounting (Matching `rules.md` Weights)

Under the exact cost model in `rules.md` (`i64x2.mul` = 3, `load`/`store`/`call` = 2, non-mul ALU / shift / shuffle / unop = 1, const / local.* / structural = 0), every single executed instruction in the compiled `wasm32` module accounts for `WORK: 1,816,512` with zero residual:

| Instruction / Component | Count / `poly_mul` | Weight | Weighted / `poly_mul` | × 16 Pairs |
|---|---:|---:|---:|---:|
| `i64x2.mul` (`32 × 7 × 27 = 6,048` in `cyc_toom4_32_x4`) | 6,048 | 3 | 18,144 | 290,304 |
| `i64x2.add` (24,620) + `i64x2.sub` (22,068) (`3 × 5,120` DFTs + `1,536` final + `32 × 931` pointwise) | 46,688 | 1 | 46,688 | 747,008 |
| `i64x2.shl` (`32 × 24` in `cyc_toom4_32_x4`) | 768 | 1 | 768 | 12,288 |
| `i64x2.shr_u` (`32 × 8` in `cyc_toom4_32_x4`; `0` in `final_pair_fold`) | 256 | 1 | 256 | 4,096 |
| `i8x16.shuffle` (`512` load + `2,048` transpose + `1,024` final-pair + `256` `pack_u32x4_shr8`) | 3,840 | 1 | 3,840 | 61,440 |
| `i64x2.extend_{low,high}_i32x4_u` (`512` low + `512` high, widening `1,024` interleaved `(a, b)` pairs) | 1,024 | 1 | 1,024 | 16,384 |
| `i64x2.neg` (`16` in `final_pair_fold`, 1 per adjacent digit pair; LLVM folds all forward `rot32` and `dif_bfly32_odd_h16` negs into `add`/`sub`s) | 16 | 1 | 16 | 256 |
| `v128.load` (`256` `a` + `256` `b`, zero scratch) | 512 | 2 | 1,024 | 16,384 |
| `v128.store` (`256` `out`, zero scratch) | 256 | 2 | 512 | 8,192 |
| `call` (`poly_mul` -> `compute_all`) | 1 | 2 | 2 | 32 |
| **Algorithm Subtotal** | **59,409** | | **72,274** | **1,156,384** |
| Fixed Harness Floor (`pair_from_seeds` 581,984 + `checksum` 77,824 + `bench_polymul` 320; `0` allocator ops) | — | — | 41,258 | 660,128 |
| **Total `WORK`** | | | **113,532** | **1,816,512** |

Matches `run.log` to the exact integer: `3,633,032 - 1,816,520 = 1,816,512`.

---

## 4. Verification & Contract Compliance

- **Frozen contract preserved** in `src/algorithm/mod.rs`: `pub struct Plan;`, `pub fn plan_new() -> Plan`, `pub fn poly_mul(_plan: &mut Plan, a: &[u32; 1024], b: &[u32; 1024]) -> [u32; 1024]`.
- **Native / wasm32 equivalence:** Both `L` (`i64x2` / `[u64; 2]`) and `U4` (`v128` / `[u32; 4]`) execute identical wrapping 64-bit integer operations and lane/byte shuffles on native and `wasm32` (`pack_u32x4_shr8` computes `(lane >> 8) as u32` identically on both targets).
- **No prohibited behavior:** Zero input special-casing, zero embedded fixtures, no filesystem/clock/env/network/randomness access, no `#[global_allocator]`, no external dependencies, zero compiler warnings.
- **Checks run locally:**
  - `cd harness && bash scoring/run.sh` (unmodified `harness/`, Rust `1.100.1`, run seed `f89bf5541fddf22e`): all native synthetic tests (7/7) and fresh random pairs (2/2) passed, `32/32 fixed pairs exact`, `metered outputs vs reference: full OK / half OK; fresh full-output check: 0 of 32 wrong`, `WORK: 1816512` (unabridged output in `submission/run.log`).
  - Debug `cargo test --locked` on default thread stack: all 9 tests passed in 0.33s (2.62s compile) with zero warnings.
  - `llm-verifier check --root .` and fresh `llm-verifier intake` (pinned revision `939a35dbb233c062ae514bd9abc62d3168eba1fc`): valid. (Docker is unavailable in this local environment, so `prepare-runtime`/`experiments` return `docker_unavailable`; `checkers/work_gate.py` was additionally verified directly on the declared `submission.json` inputs.)
