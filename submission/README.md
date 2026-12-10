# Zero-Scratch Shuffle-Free-Load `(even, odd)`-Lockstep Half-DIF 2-Adic Nussbaumer Convolution with Scale-4 7-Point Cyclotomic-Toom-4, 166-Op Mixed High-Unit `neg_mul8`, and Byte-Shuffle Fused `>> 8`

**Reported `WORK`: `1,813,440`**
- Baseline (polymul.best record 0073): `2,894,758` — reduction: **-1,081,318 WORK (-37.35% total; -48.39% algorithm WORK** after subtracting the immovable `660,128` harness pair-generation, checksum, and loop floor).

All arithmetic is **100% exact wrapping integer arithmetic in $(\mathbb{Z}/2^{64}\mathbb{Z})[X]/(X^{1024}+1)$**, implemented in two compact, zero-warning, std-only Rust files (`src/algorithm/mod.rs` 6,286 B + `src/algorithm/nuss.rs` 27,348 B; **32.8 KiB total**). Every executed WebAssembly instruction (`i64x2.mul` at weight 3, `v128.load`/`v128.store`/`call` at weight 2, `i64x2` add/sub/neg/shl/shr_u, `i64x2.extend_{low,high}_i32x4_u`, and `i8x16.shuffle` at weight 1) matches the exact cost semantics specified in `rules.md`, with **zero floating-point operations, zero odd-divisor constants, zero `LoadSimd` (`v128.load_splat`/`load32x2_u`/`load_lane`), zero scalar ALU, zero branches, zero scratch memory, and zero heap allocations**.

---

## 1. What Changed and Why It Lowers `WORK`

1. **Shuffle-Free-Load `(even, odd)`-Lockstep Forward Half-DIF & Zero-Transpose Pointwise (`load_fwd_dif32_eo`, `stage0_{hi,lo}_pair`, `dif16_eo`, `pw_16_eo_to_uv`):**
   - **Zero load shuffles (`-512` shuffles):** Rather than interleaving `a` and `b` into `(a[j], b[j])` at load time (`512` load shuffles) and later transposing `(fe[m], fo[m])` before pointwise multiplication (`2,048` transpose shuffles), each operand is loaded directly into adjacent-digit pairs `(x[2p + 32*c], x[2p + 1 + 32*c])` using `i64x2.extend_{low,high}_i32x4_u` (`U4::unpack_pair`) with **0 shuffles**.
   - **Streaming Stage-0 (`h = 16`) butterfly + single `(even, odd)` transpose:** Stage 0 runs in adjacent-digit pair layout and transposes once directly into `(fe[m], fo[m])` lockstep (`1,024` shuffles per operand = `2,048` total, `+64` boundary subtractions, `+256` negations across both operands). Because both halves share identical twiddles across Stages 1..4 (`dif16_eo`), Stages 1..4 execute with **0 shuffles and 0 negations**, and `pw_16_eo_to_uv` feeds `(Ae[m], Ao[m])` and `(Be[m], Bo[m])` directly into `cyc_toom4_32_x4` with **0 transpose shuffles**, outputting `(Pe[m], Po[m])` directly in `(U, V)` lockstep layout.
   - **Net reduction from `(even, odd)`-lockstep layout:** `-512` shuffles + `64` boundary subs + `256` negs = **`-192` ops/mul = `-3,072` WORK**. Streaming pair-by-pair loads (`load_stage0_quad_eo`) and fusing the final `h = 16` inverse DIT butterfly into `emit_quad_h16!` keep peak live `v128` locals compact inside a single register-resident `compute_all` function with **0 memory spills**.

2. **166-Op Exact Mixed High-Unit Negacyclic-8 Multiplier (`neg_mul8`, `27` `i64x2.mul` + `85` `i64x2.add/sub` = `166` Weighted Ops, Exact over $\mathbb{Z}$):**
   Exploiting the asymmetry of outer Gauss over $S_4 = \mathbb{Z}[z]/(z^4+1)$ — where `P0 = Ae * (Be + Bo)` on `(Ce + Co)` takes raw inputs on `A` and sums on `B, W`, while `P1 = (Ae - u Ao) * Bo` on `(-Ce)` and `P2 = (Ao - Ae) * Be` on `(Co)` take sums on `A` and raw inputs on `B, W` — we combine:
   - a duplicate-vector `uniq = (8,8,8)`, `units = (2,2,2)` 51-op `neg_mul4` block on `P0` (`6` non-units on `Ae`, `8` targets on `Be+Bo`, `8` targets on `Ce+Co`), with
   - two high-unit `(uniq, units) = ((9,3), (9,4), (9,4))` 51-op `neg_mul4` blocks (coefficients in `{-2, -1, 0, 1, 2}`, synthesized strictly by additions/subtractions with zero shifts) on `P1` and `P2` (`9` targets on `Ae - u Ao` / `Ao - Ae` with `3` basis sums included, and only `9 - 4 = 5` non-unit targets per raw `B` and `W` block).

   This lowers the additive lower bound to **`160`** (`pa_lb = 24`, `pb_lb = 18`, `pw_lb = 18`) and yields a **166-op exact integer `neg_mul8`**: `27` `i64x2.mul` + `25` pre-adds on `a` + `21` pre-adds on `b` + `39` post-adds (`pw = 20`, transposed via `20 + 27 - 8 = 39` with zero unary negations) = `81 + 85 = 166` weighted ops, exact over $\mathbb{Z}$ with zero shifts and zero divisions.

3. **Scale-4 7-Point Cyclotomic-Toom-4 over $S_8 = (\mathbb{Z}/2^{64}\mathbb{Z})[y]/(y^8 + 1)$ (`cyc_toom4_32_x4`, `1,530` Weighted Ops / 2-Slot Pair) & Byte-Shuffle Fused `>> 8` (`L::pack_u32x4_shr8`):**
   - Writing $z^{32} + 1 = (z^4)^8 + 1$ with $y = z^4$, each length-32 slot polynomial $a(z) = p_0(y) + p_1(y) z + p_2(y) z^2 + p_3(y) z^3$ over $S_8$ is evaluated at the 7 root-of-unity points $\{0, \infty, 1, -1, i, -i, w\}$ ($w = y^2$, $i = y^4$) with zero eval shifts and zero odd divisions (`176` eval adds + `7 × 166 = 1,162` pointwise + `192` interp/fold = `1,530` weighted ops/pair, exact mod $2^{63}$).
   - Because `cyc_toom4_32_x4` returns scale `4`, the 64-point inverse Nussbaumer DFT produces total scale `64 * 4 = 256 = 2^8` (exact mod $2^{63}$). On little-endian `wasm32`, `L::pack_u32x4_shr8(a, b)` extracts `((x >> 8) as u32)` from bytes `1..4` of each 64-bit lane across four lanes simultaneously in a single `i8x16.shuffle::<1,2,3,4, 9,10,11,12, 17,18,19,20, 25,26,27,28>(a.0, b.0)`, eliminating all `512` final right-shifts (`0` `i64x2.shr_u` in `final_pair_fold`, only `256` `shr_u` across the entire multiplication).
   - `Plan` is zero-sized (`pub struct Plan;`, zero `dlmalloc` ops). On native targets, major helper stages carry `#[cfg_attr(not(target_arch = "wasm32"), inline(never))]` so both debug and release native builds pass default-stack `cargo test --locked` cleanly.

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
   Writing $A(X) = \sum_{j=0}^{31} a_j(y) X^j$ and $B(X) = \sum_{j=0}^{31} b_j(y) X^j$ with $y = X^{32}$, the exact product in $(\mathbb{Z}/2^{64}\mathbb{Z})[X]/(X^{1024}+1)$ is $\sum_{j=0}^{31} (f_j(y) + y f_{j+32}(y)) X^j$, where $(f_0, \dots, f_{63})$ is the length-64 cyclic convolution of zero-padded $(a_0,\dots,a_{31})$ and $(b_0,\dots,b_{31})$ over $T = (\mathbb{Z}/2^{64}\mathbb{Z})[y]/(y^{32}+1)$. For every $m \not\equiv 0 \pmod{64}$ with $m = 2^v u$ ($u$ odd, $0 \le v \le 5$), $\sum_{k=0}^{63} y^{mk} = \prod_{r=0}^{5}(1 + y^{2^r m}) = 0$ in $T$ because factor $r = 5 - v$ is $1 + y^{32u} = 0$. In Stage 0 (`h = 16`), each slot pair $(x_j, x_{j+16})$ produces even-half outputs $(x_j + x_{j+16},\; y^{2j}(x_j - x_{j+16}))$ and odd-half outputs $(y^j(x_j + y^{16} x_{j+16}),\; y^{3j}(x_j - y^{16} x_{j+16}))$, transposed directly into `(even, odd)` `i64x2` lanes before identical Stages 1..4 (`dif16_eo`) and pointwise `cyc_toom4_32_x4`. Separating $k = 2m$ and $k = 2m+1$ yields $F_j = U_j + y^{-j} V_j$ and $F_{j+32} = U_j - y^{-j} V_j$, so $P_k \equiv 4 A_k B_k \pmod{2^{63}}$ implies $F_j \equiv 256 f_j \pmod{2^{63}}$ and $F_j + y F_{j+32} \equiv 2^8 C_j \pmod{2^{63}}$. Therefore $(2^8 C_j) \gg 8$ equals $C_j$ exact modulo **$2^{55}$** (**23 bits of precision headroom above $2^{32}$**), and extracting bytes `1..4` via `L::pack_u32x4_shr8` computes `((2^8 C_j) >> 8) as u32`, which equals $C_j$ exact modulo $2^{32}$ for all inputs.

---

## 3. Exact Weighted Operation Accounting (Matching `rules.md` Weights)

Under the exact cost model in `rules.md` (`i64x2.mul` = 3, `load`/`store`/`call` = 2, non-mul ALU / shift / shuffle / unop = 1, const / local.* / structural = 0), every single executed instruction in the compiled `wasm32` module accounts for `WORK: 1,813,440` with zero residual:

| Instruction / Component | Count / `poly_mul` | Weight | Weighted / `poly_mul` | × 16 Pairs |
|---|---:|---:|---:|---:|
| `i64x2.mul` (`32 × 7 × 27 = 6,048` in `cyc_toom4_32_x4`) | 6,048 | 3 | 18,144 | 290,304 |
| `i64x2.add` (24,612) + `i64x2.sub` (22,140) (`2,112` Stage-0 + `8,192` Stages 1..4 + `5,120` inv DIT + `1,536` final + `32 × 931` pointwise) | 46,752 | 1 | 46,752 | 748,032 |
| `i64x2.shl` (`32 × 24` in `cyc_toom4_32_x4`) | 768 | 1 | 768 | 12,288 |
| `i64x2.shr_u` (`32 × 8` in `cyc_toom4_32_x4`; `0` in `final_pair_fold`) | 256 | 1 | 256 | 4,096 |
| `i8x16.shuffle` (`0` load + `2,048` Stage-0 transpose + `0` pointwise + `1,024` final-pair + `256` `pack_u32x4_shr8`) | 3,328 | 1 | 3,328 | 53,248 |
| `i64x2.extend_{low,high}_i32x4_u` (`512` low + `512` high, widening `512` loaded `u32x4` vectors directly into adjacent pairs) | 1,024 | 1 | 1,024 | 16,384 |
| `i64x2.neg` (`256` in Stage-0 odd-half rotations + `16` in `final_pair_fold`) | 272 | 1 | 272 | 4,352 |
| `v128.load` (`256` `a` + `256` `b`, zero scratch) | 512 | 2 | 1,024 | 16,384 |
| `v128.store` (`256` `out`, zero scratch) | 256 | 2 | 512 | 8,192 |
| `call` (`poly_mul` -> `compute_all`) | 1 | 2 | 2 | 32 |
| **Algorithm Subtotal** | **59,217** | | **72,082** | **1,153,312** |
| Fixed Harness Floor (`pair_from_seeds` 581,984 + `checksum` 77,824 + `bench_polymul` 320; `0` allocator ops) | — | — | 41,258 | 660,128 |
| **Total `WORK`** | | | **113,340** | **1,813,440** |

Matches `run.log` to the exact integer: `3,626,888 - 1,813,448 = 1,813,440`.

---

## 4. Verification & Contract Compliance

- **Frozen contract preserved** in `src/algorithm/mod.rs`: `pub struct Plan;`, `pub fn plan_new() -> Plan`, `pub fn poly_mul(_plan: &mut Plan, a: &[u32; 1024], b: &[u32; 1024]) -> [u32; 1024]`.
- **Native / wasm32 equivalence:** Both `L` (`i64x2` / `[u64; 2]`) and `U4` (`v128` / `[u32; 4]`) execute identical wrapping 64-bit integer operations and lane/byte shuffles on native and `wasm32` (`unpack_pair` widens adjacent `u32` lanes identically on both targets, and `pack_u32x4_shr8` computes `(lane >> 8) as u32` identically on both targets).
- **No prohibited behavior:** Zero input special-casing, zero embedded fixtures, no filesystem/clock/env/network/randomness access, no `#[global_allocator]`, no external dependencies, zero compiler warnings.
- **Checks run locally:**
  - `cd harness && bash scoring/run.sh` (unmodified `harness/`, Rust `1.100.1`, run seed `cff7f96906f92b26`): all native synthetic tests (7/7) and fresh random pairs (2/2) passed, `32/32 fixed pairs exact`, `metered outputs vs reference: full OK / half OK; fresh full-output check: 0 of 32 wrong`, `WORK: 1813440` (unabridged output in `submission/run.log`).
  - Debug `cargo test --locked` on default thread stack: all 9 tests passed in 0.26s with zero warnings.
  - `llm-verifier check --root .` and fresh `llm-verifier intake` (pinned revision `939a35dbb233c062ae514bd9abc62d3168eba1fc`): valid. (Docker is unavailable in this local environment, so `prepare-runtime`/`experiments` return `docker_unavailable`; `checkers/work_gate.py` was additionally verified directly on the declared `submission.json` inputs.)
