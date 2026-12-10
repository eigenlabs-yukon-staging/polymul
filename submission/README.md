# Zero-Scratch Lockstep `(A, B)` / `(U, V)` Half-DIF 2-Adic Nussbaumer Convolution with Scale-8 15-Point Cyclotomic-Toom-8 and 51-Op Nested Asymmetric Gauss `neg_mul4`

**Reported `WORK`: `1,824,192`**
- Baseline (polymul.best record 0073): `2,894,758` — reduction: **-1,070,566 WORK (-36.98% total; -47.91% algorithm WORK** after subtracting the immovable `660,128` harness pair-generation, checksum, and loop floor).

All arithmetic is **100% exact wrapping integer arithmetic in $(\mathbb{Z}/2^{64}\mathbb{Z})[X]/(X^{1024}+1)$**, implemented in two compact, zero-warning, std-only Rust files (`src/algorithm/mod.rs` 6,548 B + `src/algorithm/nuss.rs` 31,954 B; **37.6 KiB total**). Every executed WebAssembly instruction (`i64x2.mul` at weight 3, `v128.load`/`v128.store`/`call` at weight 2, `i64x2` add/sub/neg/shl/shr_u, `i64x2.extend_{low,high}_i32x4_u`, and `i8x16.shuffle` at weight 1) matches the exact cost semantics specified in `rules.md`, with **zero floating-point operations, zero `LoadSimd` (`v128.load_splat`/`load32x2_u`/`load_lane`), zero scalar ALU, zero branches, zero scratch memory, and zero heap allocations**.

---

## 1. What Changed and Why It Lowers `WORK`

1. **51-Op Nested Asymmetric Gauss Negacyclic-4 Multiplier (`neg_mul4`, `9` `i64x2.mul` + `24` `i64x2.add/sub` = `51` Weighted Ops, Exact over $\mathbb{Z}$):**
   Standard recursive even-odd Karatsuba for $a(z) b(z) \bmod (z^4 + 1)$ costs **`52` weighted ops** whether using 4-mul (`12 × 3 + 16 = 52`) or 3-mul (`9 × 3 + 25 = 52`) inner `neg_mul2`. We break the 52-op barrier with **zero shifts and zero divisions** by nesting two asymmetric Gauss 3-multiplication identities:
   - **Outer split** over $S_2 = (\mathbb{Z}/2^{64}\mathbb{Z})[u]/(u^2 + 1)$ ($u = z^2$, $A = A_e + z A_o$, $B = B_e + z B_o$):
     $$P_1 = A_e (B_e + B_o), \quad P_2 = (A_e - u A_o) B_o, \quad P_3 = (A_o - A_e) B_e, \qquad C_e = P_1 - P_2, \quad C_o = P_1 + P_3.$$
   - **Inner asymmetric Gauss** for each `neg_mul2(x, y)` in $S_2$:
     $$m_0 = (x_0 + x_1) y_0, \quad m_1 = x_1 (y_0 + y_1), \quad m_2 = x_0 (y_1 - y_0), \qquad (c_0, c_1) = (m_0 - m_1,\; m_0 + m_2).$$
   - **Cross-level pre-add elimination on `b`:** In $P_1 = \text{neg\_mul2}((a_0, a_2), (b_0+b_1, b_2+b_3))$, the inner formula needs $y_0 = b_0 + b_1$, $y_0 + y_1 = (b_0 + b_2) + (b_1 + b_3)$, and $y_1 - y_0 = (b_2 - b_0) + (b_3 - b_1)$, reusing $(b_0 + b_2, b_2 - b_0)$ from $P_3$ and $(b_1 + b_3, b_3 - b_1)$ from $P_2$ — **never computing $b_2 + b_3$ at all** (`7` pre-adds on `a` + `7` pre-adds on `b` + `10` post-adds = `24` adds + `9` muls = **`51` weighted ops**).
   - Across `32 × 15 = 480` calls to `neg_mul4`, total `i64x2.mul`s drop to **`4,960`** (**-76.1%** below the baseline's `20,736`!).

2. **Scale-8 15-Point Cyclotomic-Toom-8 over $S_4 = (\mathbb{Z}/2^{64}\mathbb{Z})[z]/(z^4 + 1)$ (`cyc_toom8_32_x8`, `1,529` Weighted Ops / 2-Slot Pair):**
   Writing $y^{32} + 1 = (y^8)^4 + 1$ with $z = y^8$, each length-32 slot polynomial $a(y) \in T = (\mathbb{Z}/2^{64}\mathbb{Z})[y]/(y^{32}+1)$ decomposes as a degree-7 polynomial over $S_4 = (\mathbb{Z}/2^{64}\mathbb{Z})[z]/(z^4+1)$:
   $$a(y) = \sum_{k=0}^{7} p_k(z)\,y^k, \qquad p_k[j] = a[8j + k].$$
   In $S_4$, $w = z$ and $i = z^2$ satisfy $w^2 = i$, $i^2 = -1$, and $w^4 = -1$. Evaluating both operands at the **15 structured points**
   $$\{0,\; \infty\} \;\cup\; \{1, -1, i, -i, w, -w, iw, -iw\} \;\cup\; \{2, -2, 2i, -2i, 2w\}$$
   reduces each parallel 2-slot negacyclic-32 product to **15** `neg_mul4` products (`15 × 9 = 135` `i64x2.mul`s + `15 × 24 = 360` add/sub) plus **5** constant-vector multiplications by $255^{-1} \bmod 2^{64} = \texttt{0xfefe\_fefe\_fefe\_feff}$ (`20` `i64x2.mul`s), totaling `155` `i64x2.mul`s per 2-slot call.
   - **Half-scale Class 0/1/2 shift elimination:** Computing $K_0^{(4)} = E_0^{(8)} - R_0^{(4)}$ and $O_0^{(128)} = R_0^{(4)} - K_0^{(4)}$ avoids both `r0_4 << 1` (`4` `shl`) and `rem_h >> 1` (`4` `shr_u`), while keeping Class 2 at scale 16 (`o2_256`, `t2_16 = r2_16 - o2_256`, `k2_s = t2_16 - o2_256`) eliminates `k2_8 << 1` (`4` `shl`), yielding **1,529 weighted ops/pair** (`155` `i64x2.mul` = 465 + `960` add/sub + `84` `shl` + `20` `shr_u`), exact modulo $2^{59}$.

3. **Lockstep `(A, B)` Forward / Direct `pw_32_to_uv` / Lockstep `(U, V)` Inverse Half-DIF & Zero-Scratch Execution (`compute_all`):**
   - `Plan` is zero-sized (`pub struct Plan;`, zero `dlmalloc` ops).
   - `load_all_ab` loads `a` and `b` once (`512` `v128.load`s, `512` shuffles, `1,024` extends) into `(a[j + 32*c], b[j + 32*c])` so both `fwd_dif32_even_ab` and `fwd_dif32_odd_ab` run in lockstep with **`0` shuffles and `0` emitted negations** (LLVM folds all forward `rot32` and `dif_bfly32_odd_h16` negations into `add`/`sub` swaps across `dif_bfly32_odd_h16` and `dif32_tail_ab`).
   - `pw_32_to_uv` transposes each `(fe[m], fo[m])` pair directly into `(Ae[m], Ao[m])` and `(Be[m], Bo[m])` (`2,048` shuffles), so `cyc_toom8_32_x8` outputs `(Pe[m], Po[m])` directly in lockstep `(U, V)` layout (`0` post-pointwise interleaving shuffles).
   - `dit32_inv_uv` runs ONE 32-point inverse DIT DFT in lockstep (`0` shuffles, `0` negs), and `final_pair_fold` pairs adjacent digits `(2p, 2p+1)` (`1,024` shuffles, `16` `i64x2.neg`s — one per pair at `c = 31 - 2p`) followed by `pack_u32x4` (`256` shuffles, `256` `v128.store`s into `MaybeUninit<[u32; 1024]>`).
   - On native targets, major helper stages carry `#[cfg_attr(not(target_arch = "wasm32"), inline(never))]` so both debug and release native builds pass default-stack `cargo test --locked` cleanly.

---

## 2. Algebraic Proof of Exactness Modulo $2^{32}$

1. **Nested Asymmetric Gauss Identity for `neg_mul4` in $S_4 = (\mathbb{Z}/2^{64}\mathbb{Z})[z]/(z^4+1)$:**
   Write $a(z) = A_e(u) + z A_o(u)$ and $b(z) = B_e(u) + z B_o(u)$ with $u = z^2$ ($u^2 = -1$), where $A_e = (a_0, a_2)$, $A_o = (a_1, a_3)$, $B_e = (b_0, b_2)$, $B_o = (b_1, b_3)$. Then $a(z) b(z) \bmod (z^4+1) = C_e(u) + z C_o(u)$ with $C_e = A_e B_e + u A_o B_o$ and $C_o = A_e B_o + A_o B_e$. Setting $P_1 = A_e (B_e + B_o)$, $P_2 = (A_e - u A_o) B_o$, and $P_3 = (A_o - A_e) B_e$ gives identically over $\mathbb{Z}$:
   $$P_1 - P_2 = A_e B_e + A_e B_o - A_e B_o + u A_o B_o = C_e, \qquad P_1 + P_3 = A_e B_e + A_e B_o + A_o B_e - A_e B_e = C_o.$$
   For each inner product $(x_0 + x_1 u)(y_0 + y_1 u) \bmod (u^2 + 1)$, with $m_0 = (x_0 + x_1) y_0$, $m_1 = x_1 (y_0 + y_1)$, $m_2 = x_0 (y_1 - y_0)$:
   $$m_0 - m_1 = x_0 y_0 - x_1 y_1, \qquad m_0 + m_2 = x_0 y_1 + x_1 y_0.$$
   For $P_1$, $y = B_e + B_o = (b_0 + b_1,\; b_2 + b_3)$, so $y_0 = b_0 + b_1$, $y_0 + y_1 = (b_0 + b_2) + (b_1 + b_3)$, and $y_1 - y_0 = (b_2 - b_0) + (b_3 - b_1)$. All 9 multiplies and 24 additions are exact ring operations modulo $2^{64}$ with zero bit loss.

2. **64-Point Half-DIF Nussbaumer Identity in $T = (\mathbb{Z}/2^{64}\mathbb{Z})[y]/(y^{32}+1)$:**
   Writing $A(X) = \sum_{j=0}^{31} a_j(y) X^j$ and $B(X) = \sum_{j=0}^{31} b_j(y) X^j$ with $y = X^{32}$, the exact product in $(\mathbb{Z}/2^{64}\mathbb{Z})[X]/(X^{1024}+1)$ is $\sum_{j=0}^{31} (f_j(y) + y f_{j+32}(y)) X^j$, where $(f_0, \dots, f_{63})$ is the length-64 cyclic convolution of $(a_0, \dots, a_{31}, 0, \dots, 0)$ and $(b_0, \dots, b_{31}, 0, \dots, 0)$ over $T$. For every $m \not\equiv 0 \pmod{64}$, writing $m = 2^v u$ with $u$ odd and $0 \le v \le 5$, $\sum_{k=0}^{63} y^{mk} = \prod_{r=0}^{5}(1 + y^{2^r m}) = 0$ in $T$ because factor $r = 5 - v$ equals $1 + y^{32u} = 1 + (-1)^u = 0$. Separating $k = 2m$ and $k = 2m+1$ yields $F_j = U_j + y^{-j} V_j$ and $F_{j+32} = U_j - y^{-j} V_j$, so whenever $P_k \equiv 8 A_k B_k \pmod{2^{59}}$, $F_j \equiv 512 f_j \pmod{2^{59}}$ for all $j = 0..63$.

3. **Scale-8 15-Point Cyclotomic-Toom-8 Exactness Modulo $2^{59}$ & Final Scaling (`>> 9`):**
   Let $C(y) = a(y) b(y) = \sum_{k=0}^{14} c_k y^k$ in $S_4[y]$ ($w = z$, $i = z^2$, $w^4 = -1$). Applying `idft4_s4` on $\{1,-1,i,-i\}$, $\{w,-w,iw,-iw\}$, and $\{2,-2,2i,-2i\}$ yields exact mod-$2^{64}$ sums $A_r = 4 \sum_t c_{r+4t}$, $w^r B_r = 4 w^r \sum_t (-1)^t c_{r+4t}$ (with unit rotation removed via $B_r = w^{-r}\cdot\mathrm{idft4}_r$ in Classes 1–3), and $R_r^{(4 \cdot 2^r)} = 4 \cdot 2^r \sum_t 16^t c_{r+4t}$.
   - Every pairwise sum $A_r \pm B_r$ is exact mod $2^{64}$.
   - **Class 0:** $K_0^{(4)} = E_0^{(8)} - R_0^{(4)}$ and $O_0^{(128)} = R_0^{(4)} - K_0^{(4)} = 16 \cdot 8(c_4 + 256c_{12})$ are exact mod $2^{64}$; `>> 4` gives $8c_{12}, 8c_4$ exact mod $2^{60}$.
   - **Class 2:** $O_2^{(256)} = 32(8c_6) + 2^{16} c_{14}$ and $T_2^{(16)} = R_2^{(16)} - O_2^{(256)}$ are exact mod $2^{64}$; `>> 1` gives $8c_{10}, 8c_2$ exact mod $2^{63}$, while $K_2^{(16)} = T_2^{(16)} - O_2^{(256)}$ is exact mod $2^{64}$.
   - **Class 3:** $R_3^{(32)} \gg 2$ gives $8c_{11}, 8c_3$ and $K_3^{(8)}$ exact mod $2^{62}$.
   - **Class 1:** Since $K_3^{(8)}$ is exact mod $2^{62}$, $(C(2w) + w^{-1} K_3^{(8)}) \ll 2$ is exact mod $2^{64}$, so $w K_1^{(8)} = 4(C(2w) + w^{-1} K_3^{(8)}) - (K_0^{(4)} + i K_2^{(16)})$ (`rem_h`) is exact mod **$2^{64}$** with zero right shift. Therefore $(R_1^{(8)} + K_1^{(8)}) \gg 1$ gives $8c_9, 8c_1$ exact mod $2^{63}$, and $(R_1^{(8)} - K_1^{(8)}) \gg 5$ gives $8c_{13}, 8c_5$ exact mod **$2^{59}$**.
   - Folding $r_k = 8c_k + z(8c_{k+8})$ ($k = 0..6$) and $r_7 = 8c_7$ yields $8(a(y)b(y) \bmod (y^{32}+1))$ exact mod $2^{59}$. Combining with `IDFT_64` produces $512 \cdot C = 2^9 \cdot C$ exact mod $2^{59}$; unsigned `>> 9` recovers $C$ exact modulo **$2^{50}$** (**18 bits of headroom above $2^{32}$**), whose low 32 bits match the exact product in $(\mathbb{Z}/2^{32}\mathbb{Z})[X]/(X^{1024}+1)$ for all inputs.

---

## 3. Exact Weighted Operation Accounting (Matching `rules.md` Weights)

Under the exact cost model in `rules.md` (`i64x2.mul` = 3, `load`/`store`/`call` = 2, non-mul ALU / shift / shuffle / unop = 1, const / local.* / structural = 0), every single executed instruction in the compiled `wasm32` module accounts for `WORK: 1,824,192` with zero residual:

| Instruction / Component | Count / `poly_mul` | Weight | Weighted / `poly_mul` | × 16 Pairs |
|---|---:|---:|---:|---:|
| `i64x2.mul` (`32 × (15 × 9 + 20) = 32 × 155` in `cyc_toom8_32_x8`) | 4,960 | 3 | 14,880 | 238,080 |
| `i64x2.add` (26,196) + `i64x2.sub` (21,420) (`3 × 5,120` DFTs + `1,536` final + `32 × 960` pointwise) | 47,616 | 1 | 47,616 | 761,856 |
| `i64x2.shl` (`32 × 84` in `cyc_toom8_32_x8`) | 2,688 | 1 | 2,688 | 43,008 |
| `i64x2.shr_u` (`32 × 20` in `cyc_toom8_32_x8` + `512` final `>> 9`) | 1,152 | 1 | 1,152 | 18,432 |
| `i8x16.shuffle` (`512` load + `2,048` transpose + `1,024` final-pair + `256` out-pack) | 3,840 | 1 | 3,840 | 61,440 |
| `i64x2.extend_{low,high}_i32x4_u` (`512` low + `512` high, widening `1,024` interleaved `(a, b)` pairs) | 1,024 | 1 | 1,024 | 16,384 |
| `i64x2.neg` (`16` in `final_pair_fold`, 1 per adjacent digit pair; LLVM folds all forward `rot32` and `dif_bfly32_odd_h16` negs into `add`/`sub`s) | 16 | 1 | 16 | 256 |
| `v128.load` (`256` `a` + `256` `b`, zero scratch) | 512 | 2 | 1,024 | 16,384 |
| `v128.store` (`256` `out`, zero scratch) | 256 | 2 | 512 | 8,192 |
| `call` (`poly_mul` -> `compute_all`) | 1 | 2 | 2 | 32 |
| **Algorithm Subtotal** | **62,065** | | **72,754** | **1,164,064** |
| Fixed Harness Floor (`pair_from_seeds` 581,984 + `checksum` 77,824 + `bench_polymul` 320; `0` allocator ops) | — | — | 41,258 | 660,128 |
| **Total `WORK`** | | | **114,012** | **1,824,192** |

Matches `run.log` to the exact integer: `3,648,392 - 1,824,200 = 1,824,192`.

---

## 4. Verification & Contract Compliance

- **Frozen contract preserved** in `src/algorithm/mod.rs`: `pub struct Plan;`, `pub fn plan_new() -> Plan`, `pub fn poly_mul(_plan: &mut Plan, a: &[u32; 1024], b: &[u32; 1024]) -> [u32; 1024]`.
- **Native / wasm32 equivalence:** Both `L` (`i64x2` / `[u64; 2]`) and `U4` (`v128` / `[u32; 4]`) execute identical wrapping 64-bit integer operations and lane shuffles on native and `wasm32`.
- **No prohibited behavior:** Zero input special-casing, zero embedded fixtures, no filesystem/clock/env/network/randomness access, no `#[global_allocator]`, no external dependencies, zero compiler warnings.
- **Checks run locally:**
  - `cd harness && bash scoring/run.sh` (unmodified `harness/`, Rust `1.100.1`, run seed `1bb6b870cd045df2`): all native synthetic tests (7/7) and fresh random pairs (2/2) passed, `32/32 fixed pairs exact`, `metered outputs vs reference: full OK / half OK; fresh full-output check: 0 of 32 wrong`, `WORK: 1824192` (unabridged output in `submission/run.log`).
  - Debug `cargo test --locked` on default thread stack: all 9 tests passed in 0.42s (2.31s compile) with zero warnings.
  - `llm-verifier check --root .` and fresh `llm-verifier intake` (pinned revision `939a35dbb233c062ae514bd9abc62d3168eba1fc`): valid. (Docker is unavailable in this local environment, so `prepare-runtime`/`experiments` return `docker_unavailable`; `checkers/work_gate.py` was additionally verified directly on the declared `submission.json` inputs.)
