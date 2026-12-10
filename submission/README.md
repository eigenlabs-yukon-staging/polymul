# Exact 2-Adic Nussbaumer Convolution with 7-Point Cyclotomic-Toom-4, Even-Odd Negacyclic Karatsuba, and Fused 3-Pass `i64x2` SIMD

**Reported `WORK`: `2,075,415`** (baseline polymul.best record 0073: `2,894,758`; reduction: **-819,343 WORK**, **-28.30% total**, **-36.67% algorithm WORK** after subtracting the ~660,359 fixed harness pair-generation, checksum, and loop/allocator floor).

All arithmetic is **100% exact wrapping integer arithmetic in $(\mathbb{Z}/2^{64}\mathbb{Z})[X]/(X^{1024}+1)$** using only standard Rust (`std` only, zero external crates) and standard WebAssembly `simd128` integer operators (`i64x2.mul` at weight 3, `v128.load`/`v128.store`/`call` at weight 2, `i64x2` add/sub/neg/shl/shr, `u64x2.extend_*`, and `i8x16.shuffle` at weight 1). Every single executed instruction matches the exact cost weights specified in `rules.md`.

---

## 1. What Changed vs. Baseline (`nuss.rs`, WORK 2,894,758)

The baseline (polymul.best record 0073) is a 2-adic Nussbaumer convolution in $(\mathbb{Z}/2^{64}\mathbb{Z})[X]/(X^{1024}+1)$ using a 64-point cyclic DFT over $T = (\mathbb{Z}/2^{64}\mathbb{Z})[y]/(y^{32}+1)$ and 64 pointwise negacyclic-32 products. In the baseline:
- Each `i64x2` lane packed two adjacent coefficients `(c, c+1)` of a single polynomial, forcing `negacyclic32_quad` to use `dup0`/`dup1`/`shift1` shuffles and **324 `i64x2.mul`s per single negacyclic-32 product** (`64 * 324 = 20,736` `i64x2.mul`s per `poly_mul` = `62,208` weighted ops for multiplies alone).
- The forward transform ran separately on `a` and `b` across two intermediate buffer pairs (`sa`/`sb` and `da`/`db`, each `2,048 v128`s combined = `16,384` intermediate-buffer forward memory-traffic ops/mul) with odd-rotation straddle overhead.
- Output packing stored 512 `u32x2` (64-bit) chunks instead of 256 `u32x4` (`v128`) chunks.

This submission replaces the implementation with two clean, compact, zero-warning source files (`src/algorithm/mod.rs` + `src/algorithm/nuss.rs`, 35.3 KiB total vs. the baseline's ~1 MiB) introducing four compounding algorithmic and architectural improvements:

1. **Cross-Slot Parallel `i64x2` Pointwise Layout (2× SIMD Multiplication Throughput):**
   Instead of packing adjacent coefficients of one slot into `i64x2`, we pair two independent slots `(slot_lo[k], slot_hi[k])` into the two lanes of `i64x2` before pointwise multiplication. Every `i64x2.mul`, `i64x2.add`, `i64x2.sub`, and shift executes **two independent negacyclic-32 products simultaneously** with zero lane-broadcasts (`dup0`/`dup1`) and zero `shift1` shuffles.

2. **7-Point Cyclotomic-Toom-4 over $S = (\mathbb{Z}/2^{64}\mathbb{Z})[z]/(z^8 + 1)$ (Scale-4, Zero Multiplies in Eval/Interp):**
   Writing $y^{32} + 1 = (y^4)^8 + 1$ with $z = y^4$, any $a(y) \in T = (\mathbb{Z}/2^{64}\mathbb{Z})[y]/(y^{32}+1)$ decomposes as a degree-3 polynomial over $S = (\mathbb{Z}/2^{64}\mathbb{Z})[z]/(z^8+1)$:
   $$a(y) = a_0(z) + a_1(z)y + a_2(z)y^2 + a_3(z)y^3, \qquad a_k[j] = a[4j + k].$$
   In $S$, $i = z^4$ satisfies $i^2 = -1$ and $\omega = z^2$ satisfies $\omega^2 = i$. Evaluating $a(y)$ and $b(y)$ at the **7 cyclotomic points** $\{0, \infty, 1, -1, i, -i, \omega\}$ requires **zero multiplications**, **zero odd-denominator inversions**, and **zero negations** (every multiplication by $i$, $\omega$, or $\omega^{-1}$ is a compile-time coefficient rotation in $S$ with sign wrap folded into `add`/`sub` swaps). This cuts the number of sub-products in $S$ from **9** (two levels of Karatsuba) to **7**, while keeping total evaluation + scale-4 interpolation + fold to just **368 ops** per 2-slot pair (`88` eval for `a`, `88` eval for `b`, `192` scale-4 interpolation + fold).

3. **Recursive Even-Odd Negacyclic Karatsuba in $S = (\mathbb{Z}/2^{64}\mathbb{Z})[z]/(z^8+1)$:**
   Each of the 7 sub-products in $S$ uses recursive even-odd negacyclic Karatsuba: splitting $u(z) = u_e(z^2) + z u_o(z^2)$ reduces one negacyclic-$n$ product to **3** negacyclic-$(n/2)$ products (`u_e v_e`, `u_o v_o`, `(u_e+u_o)(v_e+v_o)`) with only $5(n/2)$ adds and zero boundary edge cases, terminating at 2-element negacyclic schoolbook (`4` muls + `2` adds = `14` weighted ops).
   - `neg_mul2`: `4` muls + `2` adds = `14` ops
   - `neg_mul4`: `12` muls + `16` adds = `52` ops
   - `neg_mul8`: `36` muls + `68` adds = `176` ops
   - `cyc_toom4_32_x4`: `7 * 176 + 176 + 192` = **`1,600` weighted ops per 2-slot pair** (`252` `i64x2.mul`s + `812` `i64x2` add/sub + `32` `i64x2` shifts).
   Across all 32 pairs (64 slots), total pointwise multiplications drop from **20,736** (baseline) to **`32 * 252 = 8,064` `i64x2.mul`s (-61.1%)**!

4. **Fused 3-Pass Register-Resident Schedule Eliminating `da`/`db` Buffers + `u32x4` Output Packing:**
   - **Pass 1 (`gather_pass124`):** Loads `a` and `b` contiguously as `u32x4`, packs `(a[k], b[k])` into `i64x2` lanes so `A` and `B` share every forward rotation in lockstep with **zero** straddles, fuses forward DIT stages `h = 1, 2, 4` completely unrolled (folding all load/store offsets into weight-0 wasm immediates), and writes `buf_s` (`2,048` `v128`s) in group-contiguous layout.
   - **Pass 2 (`process_group`, called for `w = 0..8`, `g = rev3(w)`):** Because inverse bit-reversed slots `8w + u` (`u = 0..7`) map to forward slots `BITREV6[8w + u] = 8 * rev3(u) + rev3(w) = 8 * rev3(u) + g`, the **exact same 8 slots** touched by forward stages `h = 8, 16, 32` for group `g` feed the 8 pointwise products and inverse stages `h = 1, 2, 4` for block `w`. Fusing forward `h = 8, 16, 32` + transpose + 4 × `cyc_toom4_32_x4` + inverse `h = 1, 2, 4` in registers **completely eliminates the `da` and `db` buffers** (saving 2,048 `v128` stores + 2,048 `v128` loads = 8,192 ops/mul = 131,072 WORK).
   - **Pass 3 (`inv_pass81632_final`):** Processes 4 adjacent groups (`G = 0..3` and `G = 4..7`) together, computes inverse stages `h = 8, 16, 32`, folds `(F[j] + y * F[j+32]) >> 8`, and packs 4 adjacent `u32` coefficients into one `v128` (`256` `v128.store`s instead of `512` `i64.store`s), writing directly into an uninitialized `[u32; 1024]` output buffer (`MaybeUninit`, every element written unconditionally).

---

## 2. Algebraic Proof of Exactness Modulo $2^{32}$

Let $C(X) = A(X) B(X) \bmod (X^{1024} + 1)$ over $\mathbb{Z}/2^{32}\mathbb{Z}$, and lift `a[k], b[k]` to $\mathbb{Z}/2^{64}\mathbb{Z}$.

1. **Top-Level 64-Point Nussbaumer Identity in $(\mathbb{Z}/2^{64}\mathbb{Z})[y]/(y^{32}+1)$:**
   Writing $A(X) = \sum_{j=0}^{31} a_j(y) X^j$ and $B(X) = \sum_{j=0}^{31} b_j(y) X^j$ with $y = X^{32}$, the product in $(\mathbb{Z}/2^{64}\mathbb{Z})[X]/(X^{1024}+1)$ equals $\sum_{j=0}^{31} (f_j(y) + y f_{j+32}(y)) X^j$, where $(f_0, \dots, f_{63})$ is the exact length-64 cyclic convolution of $(a_0, \dots, a_{31}, 0, \dots, 0)$ and $(b_0, \dots, b_{31}, 0, \dots, 0)$ over $T = (\mathbb{Z}/2^{64}\mathbb{Z})[y]/(y^{32}+1)$. Since $y^{32} = -1$ in $T$, for every $m \not\equiv 0 \pmod{64}$ we have $\sum_{k=0}^{63} y^{mk} = \prod_{r=0}^{5}(1 + y^{2^r m}) = 0$ in $T$: writing $m = 2^v u$ with $u$ odd and $0 \le v \le 5$, the factor $r = 5 - v$ equals $1 + y^{32u} = 1 + (-1)^u = 0$. Hence $\text{IDFT}_{64}(\text{DFT}_{64}(a) \odot \text{DFT}_{64}(b)) = 64 \cdot f$ holds identically in $T$.

2. **Scale-4 7-Point Cyclotomic-Toom-4 Identity in $S = (\mathbb{Z}/2^{64}\mathbb{Z})[z]/(z^8+1)$:**
   Let $C(y) = a(y) b(y) = \sum_{k=0}^6 c_k y^k$ in $S[y]$ (degree 6), and denote the 7 pointwise products in $S$ by $v_0 = c_0$, $v_\infty = c_6$, $v_{\pm 1} = C(\pm 1)$, $v_{\pm i} = C(\pm i)$, $v_\omega = C(\omega)$, where $i = z^4$ ($i^2 = -1$) and $\omega = z^2$ ($\omega^2 = i$).
   - **Even coefficients** (zero bit loss, exact mod $2^{64}$):
     - $s_1 = v_1 + v_{-1} = 2(c_0 + c_2 + c_4 + c_6)$
     - $s_i = v_i + v_{-i} = 2(c_0 - c_2 + c_4 - c_6)$
     - $(s_1 + s_i) - 4 c_0 = 4 c_4 \pmod{2^{64}}$
     - $(s_1 - s_i) - 4 c_6 = 4 c_2 \pmod{2^{64}}$
   - **Odd coefficients** (1-bit shift, exact mod $2^{63}$):
     - $d_1 = v_1 - v_{-1} = 2(c_1 + c_3 + c_5)$
     - $d_i = -i(v_i - v_{-i}) = 2(c_1 - c_3 + c_5)$
     - $d_1 - d_i = 4 c_3 \pmod{2^{64}}$ and $s_{15}^{(4)} = d_1 + d_i = 4(c_1 + c_5) \pmod{2^{64}}$
     - Since $C(\omega) = (c_0 - c_4) + i(c_2 - c_6) + \omega(c_1 - c_5 + i c_3)$, multiplying by 4 gives
       $$d_{15}^{(4)} = \omega^{-1}\big(4 v_\omega - ((4c_0 - 4c_4) + i(4c_2 - 4c_6))\big) - i(4c_3) = 4(c_1 - c_5) \pmod{2^{64}}.$$
     - Now $s_{15}^{(4)} + d_{15}^{(4)} = 8 c_1 \pmod{2^{64}}$ is exact mod $2^{64}$ and divisible by 2, so unsigned right shift `>> 1` produces $4 c_1 \pmod{2^{63}}$ (exact in bits `0..62`), and $s_{15}^{(4)} - 4 c_1 = 4 c_5 \pmod{2^{63}}$.
   - **Folding mod $(y^4 - z)$** produces $4 (a(y) b(y) \bmod (y^{32}+1))$ exact mod $2^{63}$ in every coefficient.

3. **Final Scaling (`>> 8`):**
   Combining the scale-4 factor from `cyc_toom4_32_x4` with the factor of $64$ from the 64-point inverse DFT yields $256 \cdot C = 2^8 \cdot C$ exact modulo $2^{63}$. Because $256 \cdot C$ is a multiple of $2^8$, unsigned right shift `>> 8` recovers $C$ exact modulo $2^{63 - 8} = 2^{55}$. Truncating to the low 32 bits (`as u32`) produces the exact product modulo $2^{32}$ for all $2^{2048 \times 32}$ input pairs, with **23 bits of unused precision headroom**.

---

## 3. Exact Weighted Operation Accounting (Matching `rules.md` Weights)

Under the exact cost model in `rules.md` (`i64x2.mul` = 3, `load`/`store`/`call` = 2, non-mul ALU / shift / shuffle / unop / branch = 1, const / local.* / structural = 0), every function in the compiled `wasm32` module has zero stack spills and accounts cleanly for the measured `WORK: 2,075,415`:

| Component | Per `poly_mul` | × 16 Pairs | Exact Instruction Breakdown (per `poly_mul`) |
|---|---:|---:|---|
| `gather_pass124` | 10,752 | 172,032 | 512 `v128.load` (1,024) + 512 `shuffle` (512) + 1,024 `u64x2.extend` (1,024) + 4,096 `i64x2` add/sub (4,096) + 2,048 `v128.store` (4,096) |
| `process_group` (×8) | 69,679 | 1,114,864 | Per call (×8): 256 `v128.load` (512) + 768 fwd add/sub + 256 transpose `shuffle` + 4 × `cyc_toom4_32_x4` (1,008 `i64x2.mul` = 3,024 + 3,248 add/sub + 128 shifts = 6,400) + 512 inv124/unpack + 128 `v128.store` (256) + ~6 dispatch/ptr ops (`8 * 8,704 + 47 = 69,679`) |
| `inv_pass81632_final` | 7,984 | 127,744 | 1,024 `v128.load` (2,048) + 3,072 inv add/sub + 256 odd-rot `shuffle` + 16 `neg` + 512 fold `shuffle` + 32 `neg` + 1,024 fold/shr8 + 512 pack `shuffle` + 256 `v128.store` (512) |
| `poly_mul` / `poly_mul_nuss` | 26 | 416 | 11 `call` (22) + 2 `i32.load` (4) |
| **Algorithm Subtotal** | **88,441** | **1,415,056** | **8,064 `i64x2.mul` / mul (-61.1% vs. baseline 20,736)** |
| Fixed Harness Floor | ~41,272 | 660,359 | `pair_from_seeds` (581,984) + `checksum` (77,824) + `bench_polymul` (320) + allocator (~231) |
| **Total `WORK`** | **~129,713** | **2,075,415** | **Matches `run.log`: `4,163,489 - 2,088,074 = 2,075,415`** |

---

## 4. Verification & Contract Compliance

- **Frozen contract preserved** in `src/algorithm/mod.rs`: `pub struct Plan`, `pub fn plan_new() -> Plan`, `pub fn poly_mul(plan: &mut Plan, a: &[u32; 1024], b: &[u32; 1024]) -> [u32; 1024]`.
- **Native / wasm32 equivalence:** Both `L` (`i64x2` / `[u64; 2]`) and `U4` (`v128` / `[u32; 4]`) execute identical wrapping 64-bit integer operations with identical lane semantics on both native and `wasm32` targets.
- **No prohibited behavior:** No input special-casing, no embedded fixtures, no filesystem/clock/env/network/randomness access, no `#[global_allocator]`, no external dependencies, zero compiler warnings.
- **Checks run locally:**
  - `cd harness && bash scoring/run.sh` (unmodified `harness/`, Rust `1.100.1`, run seed `8f37e99d312fc66a`): all native synthetic tests, fresh random pairs, `32/32 fixed pairs exact`, `metered outputs vs reference: full OK / half OK; fresh full-output check: 0 of 32 wrong`, `WORK: 2075415` (unabridged output in `submission/run.log`).
  - Debug `cargo test --locked` on default stack: all 9 tests passed in 4.28s with zero warnings.
  - `llm-verifier check --root .` and `llm-verifier intake` (pinned revision `939a35dbb233c062ae514bd9abc62d3168eba1fc`): valid. (Note: Docker is unavailable in this local environment, so `prepare-runtime`/`experiments` cannot run in Docker here; `checkers/work_gate.py` was additionally verified directly on the declared `submission.json` inputs.)
