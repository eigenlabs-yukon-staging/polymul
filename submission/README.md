# Zero-Scratch Half-DIF 2-Adic Nussbaumer Convolution with Scale-8 15-Point Cyclotomic-Toom-8 and Even-Odd Negacyclic Karatsuba

**Reported `WORK`: `1,863,616`**
- Baseline (polymul.best record 0073): `2,894,758` — reduction: **-1,031,142 WORK (-35.62% total; -46.14% algorithm WORK** after subtracting the immovable `660,128` harness pair-generation, checksum, and loop floor).

All arithmetic is **100% exact wrapping integer arithmetic in $(\mathbb{Z}/2^{64}\mathbb{Z})[X]/(X^{1024}+1)$**, implemented in two compact, zero-warning, std-only Rust files (`src/algorithm/mod.rs` 7,258 B + `src/algorithm/nuss.rs` 35,367 B; **41.6 KiB total**). Every executed WebAssembly instruction (`i64x2.mul` at weight 3, `v128.load`/`v128.store`/`call` at weight 2, `i64x2` add/sub/neg/shl/shr_u, `u64x2.extend_*`, and `i8x16.shuffle` at weight 1) matches the exact cost semantics specified in `rules.md`, with **zero floating-point operations, zero `LoadSimd` (`v128.load_splat`/`load32x2_u`/`load_lane`), zero scalar ALU, zero branches, zero scratch memory, and zero heap allocations**.

---

## 1. What Changed and Why It Lowers `WORK`

1. **Scale-8 15-Point Cyclotomic-Toom-8 over $S_4 = (\mathbb{Z}/2^{64}\mathbb{Z})[z]/(z^4 + 1)$ (`cyc_toom8_32_x8`):**
   Writing $y^{32} + 1 = (y^8)^4 + 1$ with $z = y^8$, each length-32 slot polynomial $a(y) \in T = (\mathbb{Z}/2^{64}\mathbb{Z})[y]/(y^{32}+1)$ decomposes as a degree-7 polynomial over $S_4 = (\mathbb{Z}/2^{64}\mathbb{Z})[z]/(z^4+1)$:
   $$a(y) = \sum_{k=0}^{7} p_k(z)\,y^k, \qquad p_k[j] = a[8j + k].$$
   In $S_4$, $w = z$ and $i = z^2$ satisfy $w^2 = i$, $i^2 = -1$, and $w^4 = -1$. Evaluating both operands at the **15 structured points**
   $$\{0,\; \infty\} \;\cup\; \{1, -1, i, -i, w, -w, iw, -iw\} \;\cup\; \{2, -2, 2i, -2i, 2w\}$$
   reduces each cross-slot parallel 2-slot negacyclic-32 product (compared to the baseline's `648` `i64x2.mul`s for two adjacent-coeff slots) to **15** products in $S_4$ (`15 * 12 = 180` `i64x2.mul`s via recursive even-odd negacyclic Karatsuba `neg_mul4` -> `neg_mul2`, each `12` muls + `16` adds = `52` ops), plus **5** constant-vector multiplications by $255^{-1} \bmod 2^{64} = \texttt{0xfefe\_fefe\_fefe\_feff}$ (`20` `i64x2.mul`s).
   - Total multiplications per 2-slot pair drop from **648** (baseline) to **200 `i64x2.mul`s** — across all 32 pairs (64 slots), total `i64x2.mul`s drop to **`6,400`** (**-69.1%** below the baseline's `20,736`!).
   - Because the three 4-point circles $\{1,-1,i,-i\}$, $\{w,-w,iw,-iw\}$, and $\{2,-2,2i,-2i\}$ completely decouple the four residue classes modulo 4, scale-8 interpolation recovers $8(a(y)b(y) \bmod (y^{32}+1))$ exact modulo $2^{58}$ with **zero negations** and total cost **1,556 weighted ops/pair** (`200` `i64x2.mul` = 600 + `840` add/sub + `92` `shl` + `24` `shr_u`, where LLVM reassociates `(v_2w << 3) - ev2w ± (k3_8 << 3)` to save 4 `shl`s per call).

2. **Half-DIF 32-Point Even/Odd Decomposition (All Even Twiddles in Every 32-Point Transform):**
   Splitting the 64-point cyclic DFT over $T = (\mathbb{Z}/2^{64}\mathbb{Z})[y]/(y^{32}+1)$ (primitive 64th root $y$, $y^{32} = -1$) into its 32 even frequencies ($k = 2m$) and 32 odd frequencies ($k = 2m+1$) yields two independent 32-point DFTs with primitive 32nd root $\omega_{32} = y^2$:
   - **Even half:** $A_{2m} = \text{DFT}_{32}(a_0, \dots, a_{31})[m]$, $B_{2m} = \text{DFT}_{32}(b_0, \dots, b_{31})[m]$, $U = \text{IDFT}_{32}(8 A_{2m} B_{2m})$.
   - **Odd half:** $A_{2m+1} = \text{DFT}_{32}(a_0, y a_1, \dots, y^{31} a_{31})[m]$, $B_{2m+1} = \text{DFT}_{32}(b_0, y b_1, \dots, y^{31} b_{31})[m]$, $V = \text{IDFT}_{32}(8 A_{2m+1} B_{2m+1})$.
   - **Final butterfly & fold:** $F_j = U_j + y^{-j} V_j$, $F_{j+32} = U_j - y^{-j} V_j$, $R_j = (F_j + y F_{j+32}) \gg 9$.
   Because forward `DFT_32` is decimation-in-frequency (natural $\to$ bit-reversed) and inverse `IDFT_32` is decimation-in-time (bit-reversed $\to$ natural), no explicit bit-reversal permutation is ever needed, and **every single twiddle in all four 32-point forward DFTs and both 32-point inverse DFTs is an even power of $y$**, executing with zero shuffles and zero negations in `(2i, 2i+1)` layout.

3. **Zero-Scratch Single-Function Register-Resident Execution (`compute_all`):**
   - `Plan` is a zero-sized struct (`pub struct Plan;`) with **zero heap allocations** (completely eliminating `dlmalloc` overhead).
   - `compute_all` loads `a` and `b` **once** (`256 + 256 = 512` `v128.load`s, the physical lower bound), unpacks `da` and `db` once, computes both even and odd Half-DIF halves entirely in wasm `v128` locals (**zero intermediate buffer loads/stores, zero spills, zero scalar address arithmetic, zero branches**), and writes `out` directly via `256` `v128.store`s into a `MaybeUninit<[u32; 1024]>` buffer (every element written unconditionally).
   - On native targets, the major helper stages carry `#[cfg_attr(not(target_arch = "wasm32"), inline(never))]` so both debug and release native builds compile in ~1.4s and run comfortably inside the default thread stack with identical semantics.

---

## 2. Algebraic Proof of Exactness Modulo $2^{32}$

1. **64-Point Half-DIF Nussbaumer Identity in $T = (\mathbb{Z}/2^{64}\mathbb{Z})[y]/(y^{32}+1)$:**
   Writing $A(X) = \sum_{j=0}^{31} a_j(y) X^j$ and $B(X) = \sum_{j=0}^{31} b_j(y) X^j$ with $y = X^{32}$, the exact product in $(\mathbb{Z}/2^{64}\mathbb{Z})[X]/(X^{1024}+1)$ is $\sum_{j=0}^{31} (f_j(y) + y f_{j+32}(y)) X^j$, where $(f_0, \dots, f_{63})$ is the length-64 cyclic convolution of $(a_0, \dots, a_{31}, 0, \dots, 0)$ and $(b_0, \dots, b_{31}, 0, \dots, 0)$ over $T$. For every $m \not\equiv 0 \pmod{64}$, writing $m = 2^v u$ with $u$ odd and $0 \le v \le 5$, we have $\sum_{k=0}^{63} y^{mk} = \prod_{r=0}^{5}(1 + y^{2^r m}) = 0$ in $T$ because factor $r = 5 - v$ equals $1 + y^{32u} = 1 + (-1)^u = 0$. Separating $k = 2m$ and $k = 2m+1$ gives
   $$F_j = \sum_{k=0}^{63} P_k y^{-jk} = \underbrace{\sum_{m=0}^{31} P_{2m} (y^2)^{-jm}}_{U_j} + y^{-j} \underbrace{\sum_{m=0}^{31} P_{2m+1} (y^2)^{-jm}}_{V_j}, \qquad F_{j+32} = U_j - y^{-j} V_j,$$
   so whenever $P_k \equiv 8 A_k B_k \pmod{2^{58}}$, we have $F_j \equiv 64 \cdot 8 f_j = 512 f_j \pmod{2^{58}}$ for all $j = 0..63$.

2. **Scale-8 15-Point Cyclotomic-Toom-8 Exactness Modulo $2^{58}$ in $S_4 = (\mathbb{Z}/2^{64}\mathbb{Z})[z]/(z^4+1)$:**
   Let $C(y) = a(y) b(y) = \sum_{k=0}^{14} c_k y^k$ in $S_4[y]$ (degree 14), with $w = z$, $i = z^2$, $w^4 = -1$. Applying the 4-point inverse DFT `idft4_s4` on the three circles $\{1,-1,i,-i\}$, $\{w,-w,iw,-iw\}$, and $\{2,-2,2i,-2i\}$ yields exact mod-$2^{64}$ sums (each scaled by 4):
   - $A_r = 4 \sum_{t} c_{r+4t}$, $\; B_r = w^{-r} \cdot \text{idft4}_r(C(w\cdot)) = 4 \sum_{t} (-1)^t c_{r+4t}$, $\; R_r^{(4 \cdot 2^r)} = 4 \cdot 2^r \sum_{t} 16^t c_{r+4t}$ for $r \in \{0, 1, 2, 3\}$.
   - Since $A_r \pm B_r = 8 \sum_{t \text{ even/odd}} c_{r+4t}$ is exact mod $2^{64}$ with **zero right shifts**, every pairwise sum $8(c_0+c_8)$, $8(c_4+c_{12})$, $8(c_2+c_{10})$, $8(c_6+c_{14})$, $8(c_3+c_{11})$, $8c_7$, $8(c_1+c_9)$, $8(c_5+c_{13})$ is exact mod $2^{64}$.
   - **Class 0:** $8c_8 = 8(c_0+c_8) - 8c_0 \pmod{2^{64}}$; $E_0^{(8)} = 8(c_0 + 256c_8)$; $O_0^{(128)} = 2 R_0^{(4)} - E_0^{(8)} = 16 \cdot 8(c_4 + 256c_{12}) \pmod{2^{64}}$, so `>> 4` gives $8(c_4 + 256c_{12})$ exact mod $2^{60}$. Subtracting $8(c_4+c_{12})$ and multiplying by $255^{-1} \bmod 2^{64}$ gives $8c_{12}$ and $8c_4$ exact mod $2^{60}$, and $K_0^{(8)} = E_0^{(8)} - O_0^{(128)} = 8(c_0 - 16c_4 + 256c_8 - 4096c_{12}) \pmod{2^{64}}$.
   - **Class 2:** $8c_6 = 8(c_6+c_{14}) - 8c_{14} \pmod{2^{64}}$; $R_2^{(16)} \gg 1$ is exact mod $2^{63}$; subtracting $O_2^{(128)} = 16 \cdot 8(c_6 + 256c_{14})$ gives $8(c_2 + 256c_{10})$ exact mod $2^{63}$, yielding $8c_{10}, 8c_2$ and $K_2^{(8)} = 8(c_2 - 16c_6 + 256c_{10} - 4096c_{14})$ exact mod $2^{63}$.
   - **Class 3:** $R_3^{(32)} \gg 2$ is exact mod $2^{62}$; subtracting $O_3^{(128)} = 16 \cdot 8c_7$ gives $8(c_3 + 256c_{11})$ exact mod $2^{62}$, yielding $8c_{11}, 8c_3$ and $K_3^{(8)} = 8(c_3 - 16c_7 + 256c_{11})$ exact mod $2^{62}$.
   - **Class 1:** Evaluating $8 C(2w) = K_0^{(8)} + 2w K_1^{(8)} + 4i K_2^{(8)} + 8iw K_3^{(8)}$: since $4 K_2^{(8)}$ (`<< 2`) is exact mod $2^{65} \supset 2^{64}$ and $8 K_3^{(8)}$ (`<< 3`) is exact mod $2^{65} \supset 2^{64}$, the residual $2w K_1^{(8)}$ is exact mod $2^{64}$! Shifting right by 1 (`>> 1`) gives $K_1^{(8)} = 8(c_1 - 16c_5 + 256c_9 - 4096c_{13})$ exact mod $2^{63}$, while $R_1^{(8)} = 8(c_1 + 16c_5 + 256c_9 + 4096c_{13})$ is exact mod $2^{64}$. Therefore:
     - $(R_1^{(8)} + K_1^{(8)}) \gg 1 = 8(c_1 + 256c_9)$ exact mod $2^{62}$, giving $8c_9, 8c_1$ exact mod $2^{62}$;
     - $(R_1^{(8)} - K_1^{(8)}) \gg 5 = 8(c_5 + 256c_{13})$ exact mod $2^{58}$, giving $8c_{13}, 8c_5$ exact mod $2^{58}$.
   - Folding $r_k = 8c_k + z(8c_{k+8})$ ($k = 0..6$) and $r_7 = 8c_7$ yields $8(a(y)b(y) \bmod (y^{32}+1))$ exact modulo $2^{58}$ in every coefficient.

3. **Final Scaling (`>> 9`):**
   Combining the factor of $8$ from `cyc_toom8_32_x8` with the factor of $64$ from `IDFT_64` produces $512 \cdot C = 2^9 \cdot C$ exact modulo $2^{58}$. Unsigned right shift `>> 9` recovers $C$ exact modulo $2^{58 - 9} = 2^{49}$ (**17 bits of headroom above $2^{32}$**), whose low 32 bits match the exact product in $(\mathbb{Z}/2^{32}\mathbb{Z})[X]/(X^{1024}+1)$ for all possible inputs.

---

## 3. Exact Weighted Operation Accounting (Matching `rules.md` Weights)

Under the exact cost model in `rules.md` (`i64x2.mul` = 3, `load`/`store`/`call` = 2, non-mul ALU / shift / shuffle / unop = 1, const / local.* / structural = 0), every single executed instruction in the compiled `wasm32` module accounts for `WORK: 1,863,616` with zero residual:

| Instruction / Component | Count / `poly_mul` | Weight | Weighted / `poly_mul` | × 16 Pairs |
|---|---:|---:|---:|---:|
| `i64x2.mul` (32 × 200 in `cyc_toom8_32_x8`) | 6,400 | 3 | 19,200 | 307,200 |
| `i64x2.add` + `i64x2.sub` (`4×2,560` fwd + `2×2,560` inv + `1,024` h=32 + `512` fold + `32×840` pointwise) | 43,776 | 1 | 43,776 | 700,416 |
| `i64x2.shl` (32 × 92 in `cyc_toom8_32_x8`) | 2,944 | 1 | 2,944 | 47,104 |
| `i64x2.shr_u` (32 × 24 in `cyc_toom8_32_x8` + 512 final `>> 9`) | 1,280 | 1 | 1,280 | 20,480 |
| `i8x16.shuffle` (`512` load + `512` `shift1_y` + `2,048` pack + `1,024` unpack + `256` odd-rot + `512` fold + `512` out-pack) | 5,376 | 1 | 5,376 | 86,016 |
| `u64x2.extend_{low,high}_u32x4` (`512` `a` + `512` `b`) | 1,024 | 1 | 1,024 | 16,384 |
| `i64x2.neg` (`32` `shift1_y` + `16` odd-rot + `32` fold; LLVM folds all `rot_even_16`/`dif_bfly_odd_h16` negations into `add`/`sub`s) | 80 | 1 | 80 | 1,280 |
| `v128.load` (`256` `a` + `256` `b`, zero scratch) | 512 | 2 | 1,024 | 16,384 |
| `v128.store` (`256` `out`, zero scratch) | 256 | 2 | 512 | 8,192 |
| `call` (`poly_mul` -> `compute_all`) | 1 | 2 | 2 | 32 |
| **Algorithm Subtotal** | **61,649** | | **75,218** | **1,203,488** |
| Fixed Harness Floor (`pair_from_seeds` 581,984 + `checksum` 77,824 + `bench_polymul` 320; `0` allocator ops) | — | — | 41,258 | 660,128 |
| **Total `WORK`** | | | **116,476** | **1,863,616** |

Matches `run.log` to the exact integer: `3,727,240 - 1,863,624 = 1,863,616`.

---

## 4. Verification & Contract Compliance

- **Frozen contract preserved** in `src/algorithm/mod.rs`: `pub struct Plan;`, `pub fn plan_new() -> Plan`, `pub fn poly_mul(_plan: &mut Plan, a: &[u32; 1024], b: &[u32; 1024]) -> [u32; 1024]`.
- **Native / wasm32 equivalence:** Both `L` (`i64x2` / `[u64; 2]`) and `U4` (`v128` / `[u32; 4]`) execute identical wrapping 64-bit integer operations and lane shuffles on native and `wasm32`.
- **No prohibited behavior:** Zero input special-casing, zero embedded fixtures, no filesystem/clock/env/network/randomness access, no `#[global_allocator]`, no external dependencies, zero compiler warnings.
- **Checks run locally:**
  - `cd harness && bash scoring/run.sh` (unmodified `harness/`, Rust `1.100.1`, run seed `be4c4042ad7ecc6c`): all native synthetic tests (7/7) and fresh random pairs (2/2) passed, `32/32 fixed pairs exact`, `metered outputs vs reference: full OK / half OK; fresh full-output check: 0 of 32 wrong`, `WORK: 1863616` (unabridged output in `submission/run.log`).
  - Debug `cargo test --locked` on default thread stack: all 9 tests passed in 1.38s with zero warnings.
  - `llm-verifier check --root .` and fresh `llm-verifier intake` (pinned revision `939a35dbb233c062ae514bd9abc62d3168eba1fc`): valid. (Docker is unavailable in this local environment, so `prepare-runtime`/`experiments` return `docker_unavailable`; `checkers/work_gate.py` was additionally verified directly on the declared `submission.json` inputs.)
