# Degree-62 `P[63]`-Elimination via `F_63 = 0`, 123-Op Gauss `neg_mul8_scalar`, and Exact `i32x4` Ceiling-Carry Recovery on Zero-Scratch 2-Adic Nussbaumer Convolution

**Reported `WORK`: `1,805,600`**
- Track baseline (polymul.best record 0073): `2,894,758` — reduction: **-1,089,158 WORK (-37.63% total; -48.74% algorithm WORK** after subtracting the immovable `660,128` harness pair-generation, checksum, and loop floor).
- Prior frontier (`4e8e44aa`): `1,808,112` — reduction: **-2,512 WORK (-157 weighted ops per `poly_mul`)**.

All arithmetic is **100% exact wrapping integer arithmetic in $(\mathbb{Z}/2^{64}\mathbb{Z})[X]/(X^{1024}+1)$**, implemented in two compact, zero-warning, std-only Rust files (`src/algorithm/mod.rs` 10,687 B + `src/algorithm/nuss.rs` 44,587 B; **55,274 B / 54.0 KiB total**). Every executed WebAssembly instruction (`i64x2.mul` at weight 3, `v128.load`/`v128.store`/`call` at weight 2, `i64x2` add/sub/neg/shl/shr_u, `i64x2.extend_{low,high}_i32x4_u`, `i8x16.shuffle`, and `i32x4` add/sub/neg at weight 1) matches the exact cost semantics specified in `rules.md`, with **zero floating-point operations, zero odd-divisor constants, zero `ExtMul`/`DotI16x8S`/`LoadSimd` instructions, zero scalar ALU, zero branches, zero scratch memory, and zero heap allocations**.

---

## 1. What Changed and Why It Lowers `WORK`

In the 64-point Nussbaumer DFT over $T = (\mathbb{Z}/2^{64}\mathbb{Z})[y]/(y^{32}+1)$, each input $A(Z), B(Z)$ has degree 31, so their product $C(Z) = A(Z)B(Z)$ has degree at most 62 and the 64th inverse-DFT coefficient vanishes identically:
$$F_{63}(y) = U[31](y) - y^{-31} V[31](y) = U[31](y) + y V[31](y) \equiv 0 \pmod{2^{63}}.$$
Previously (`4e8e44aa`), all 64 pointwise products `P[0..63]` were computed across 32 two-lane calls to `cyc_toom4_32_x4` (`1,530` weighted ops each), and `F_63 = 0` was exploited only at the very end to simplify `final_pair_fold_30_packed`. This submission eliminates the 64th pointwise product **`P[63]`** completely and recovers its exact contribution in `i32x4` at half the SIMD cost:

1. **Drop `P[63]` via Scalar `cyc_toom4_32_scalar` + 123-Op Gauss `neg_mul8_scalar` — `-590` weighted ops / `poly_mul`:**
   - In `pw_16_eo_to_uv_odd`, the 16th slot (`fo15 = (P[62], P[63])`) replaces the 1,530-op 2-lane `cyc_toom4_32_x4` with the 940-op scalar `cyc_toom4_32_scalar`, computing only `P[62]` in lane 0 and leaving lane 1 unmasked/arbitrary (`0` masking ops; linearity recovers $\delta = P[63] - G$ identically regardless of the lane-1 garbage $G$).
   - `cyc_toom4_32_scalar` packs `a[62]` and `b[62]` into `(2m, 2m+1)`-paired `[L; 4]` vectors (`32` shuffles) so both $i = y^4$ and $w = y^2$ in `eval_cyc_toom4_p` are pure vector index shifts with zero shuffles and zero negations (`2 × 44 = 88` adds).
   - Six of the seven Cyclotomic-Toom-4 evaluations are paired into `3 × neg_mul8` (`48` transpose shuffles + `3 × 166 = 498` ops + `24` repack shuffles).
   - The seventh evaluation (`w = y^2`) runs in a dedicated **123-op Gauss `neg_mul8_scalar`** directly in `(2m, 2m+1)` pairing (`ea6[m] = (Ae[m], Ao[m])`, `eb6[m] = (Be[m], Bo[m])`):
     - `P01 = neg_mul4(ea6, eb6)` computes `(Ae * Be, Ao * Bo)` in lockstep with zero transposes via an exact **51-op `neg_mul4`** (`9` `i64x2.mul` + `7` U-adds + `6` V-adds + `11` W-adds).
     - `P2 = (Ae + Ao) * (Be + Bo)` runs in an exact **44-op `neg_mul4_ab_lockstep`** (`5` pre-adds + `9` shuffles + `5` `i64x2.mul` + `15` post-ops), plus `12` pre-ops for `s_ab` and `16` Gauss recombine ops = **`123` ops** (saving `55` ops vs running a 4th `neg_mul8` plus transposes).
   - `(2m, 2m+1)`-paired inline interpolation (`3 × fold_y8_p` + `16` odd-index unpack shuffles) costs `127` ops, bringing `cyc_toom4_32_scalar` to **`940` ops** (`-590` ops vs `1,530`).

2. **Exact `F_63 = 0` Recovery + `i32x4` Ceiling-Carry Identity (`build_p63_corr`) — `+433` weighted ops / `poly_mul`:**
   - Replacing `P[63]` (slot 15, lane 1 of `lo`) with arbitrary $G$ leaves `U[j]` exact for every $j \in \{0,\dots,31\}$ and perturbs `V[j]` by $V[j] - \tilde{V}[j] = y^{2j}\delta \pmod{2^{63}}$ where $\delta = P[63] - G$.
   - Computing `(r3_q3, r19) = inv_bfly32::<30>(u_hi[15], u_lo[15])` first (restoring the 16 odd-index `h = 16` butterflies vs `inv_bfly32_even_lo`) exposes $U[31]$ and $\tilde{V}[31]$ in `(k, k+16)` pairing (`32` shuffles), from which:
     $$\tilde{F}_{63} = U[31] + y \tilde{V}[31] = -y^{-1}\delta, \qquad h = (y - 1)\tilde{F}_{63}, \qquad D = (1 - y)\delta = y h = [-h_{31}, h_0, \dots, h_{30}] \pmod{2^{63}}.$$
   - Every folded output digit satisfies $C_j = \tilde{C}_j + y^j D \equiv 0 \pmod{256}$. Because $X + Y \equiv 0 \pmod{256}$ implies
     $$\frac{X + Y}{256} \equiv \left\lfloor \frac{X}{256} \right\rfloor + \left\lceil \frac{Y}{256} \right\rceil \pmod{2^{32}},$$
     the entire $y^j D$ correction moves after `L::pack_u32x4_shr8` into 4-lane **`i32x4` arithmetic** (halving the 496 `i64x2` adds to 256 `i32x4` add/sub ops!):
     - Non-wrapped terms add `d_pos_h[k] = ((h[k] + 255) >> 8) as u32`.
     - Wrapped terms (and `D[0] = -h[31]`) subtract `floor_h[k] = (h[k] >> 8) as u32` directly (`ceil(-x/256) = -floor(x/256)` for every integer $x$).
   - Packing `d_pos_h` and `floor_h` into reversed 4-tuples `p_rev[0..7]` and `f_rev[0..7]` produces a single unified 60-entry `U4` table `corr[0..60]` (`45` shuffles; `15` aligned entries and `corr[28] = f_rev[7]` are free aliases). Keeping `f_rev[0..7]` positive and using `i32x4.sub` for all-negative entries `idx <= 28` requires only **one** `i32x4.neg` (`f_rev[7].neg()` for straddles `corr[29..=31]`).
   - On quad 7 (`j = 28, 29, 30, 31`), digit 31's correction entry in lane 3 is uniformly `-(h[c] >> 8)` for **all** $c \in \{0,\dots,31\}$ (including $c = 31$ since $+D[0] = -h[31]$). Pre-adding `h` into `s31_adj = 2 * U[31] + h` (`(2 * U[31]) & 0xff == 0`, so `((2*U[31] + h) >> 8) == out_31 + (h >> 8)` bit-exactly) and packing directly with `L::pack_interleave_shr8(out30[k], s31_adj[k])` keeps quad 7 completely unmasked at zero net cost vs `4e8e44aa`'s `final_pair_fold_30_packed`.

3. **Net Savings vs Prior Frontier (`4e8e44aa`):**
   - `-94` `i64x2.mul` (`-282`), `-380` `i64x2.add/sub`, `-12` `i64x2.shl`, `-4` `i64x2.shr_u`, `-7` `i32x4.neg`, `+7` `i64x2.neg`, `+256` `i32x4.add/sub`, `+265` `i8x16.shuffle` = **`-157` weighted ops / `poly_mul` = `-2,512` WORK**.

---

## 2. Algebraic Proof of Exactness Modulo $2^{32}$

1. **Pointwise & Inverse-DIT Modulo $2^{63}$:**
   - `neg_mul8`, `neg_mul4`, `neg_mul4_ab_lockstep`, and `neg_mul8_scalar` are exact over $\mathbb{Z}$ (hence mod $2^{64}$).
   - Both `cyc_toom4_32_x4` and `cyc_toom4_32_scalar` return $4(ab \bmod (y^{32}+1))$ exact mod $2^{63}$ (1-bit loss from `r1_8 >> 1`).
   - Tracing an impulse $\delta = P[63] - G$ at `lo_in[15]` lane 1 through `dit16_inv_uv` (stages $h = 1, 2, 4, 8$) gives $+y^{4k}\delta$ at `u_lo[k]` lane 1 ($k \in \{0,\dots,15\}$), and stage $h = 16$ (`inv_bfly32::<2k>`) gives $+y^{2j}\delta$ at $V[j]$ for every $j \in \{0,\dots,31\}$ while leaving $U[j]$ untouched.
   - Substituting $V[j] = \tilde{V}[j] + y^{2j}\delta$ into $C_j = (1+y)U[j] + (1-y)y^{-j}V[j]$ yields $C_j = \tilde{C}_j + y^j(1-y)\delta = \tilde{C}_j + y^j D \pmod{2^{63}}$.
   - At $j = 31$, $F_{63} = U[31] + y V[31] \equiv 0 \pmod{2^{63}}$ gives $\tilde{F}_{63} = U[31] + y\tilde{V}[31] \equiv -y\cdot y^{62}\delta = -y^{-1}\delta \pmod{2^{63}}$, hence $D = (1-y)\delta \equiv y(y-1)\tilde{F}_{63} = y h \pmod{2^{63}}$.
2. **Bit-Exactness of `i32x4` Ceiling-Carry Recovery:**
   - Write $X = \tilde{C}_j[c] \bmod 2^{63}$ and $Y = (y^j D)[c] \bmod 2^{63}$. Because $X + Y \equiv 256 \cdot \mathrm{out}_j[c] \pmod{2^{63}}$, we have $(X \bmod 256) + (Y \bmod 256) \in \{0, 256\}$, so the carry from bits $0..7$ into bit $8$ equals $1$ iff $Y \bmod 256 \ne 0$, i.e. iff $\lceil Y/256 \rceil = \lfloor Y/256 \rfloor + 1$.
   - Since bits $0..39$ of $X$, $Y$, and $X+Y$ sit 23 bits below bit 63, unsigned `((h[k].wrapping_add(255)) >> 8) as u32` (for $+h[k]$) and `((h[k] >> 8) as u32)` subtracted via `i32x4.sub` (for $-h[k]$, using $\lceil -x/256 \rceil = -\lfloor x/256 \rfloor$) recover $\mathrm{out}_j[c] \bmod 2^{32}$ bit-identically for all inputs on both native and `wasm32`.
   - For digit $31$, `2 * U[31][c]` is exact mod $2^{64}$ with low byte `0x00`, so `(((2 * U[31][c]).wrapping_add(h[c])) >> 8) as u32 - (h[c] >> 8) as u32 == ((2 * U[31][c]) >> 8) as u32 == out_31[c] (mod 2^32)` bit-identically for all $c \in \{0,\dots,31\}$.

---

## 3. Exact Weighted Operation Accounting (Matching `rules.md` Weights)

Audited directly on the compiled `polymul_wasm_meter.wasm` (`wasm32-unknown-unknown`, Rust `1.100.1`, `compute_all` function #8: `508,667` bytes, `v128_locals = 5,809`, `0` scalar locals, `0` stack spills):

| Instruction / Component | Count / `poly_mul` | Weight | Weighted / `poly_mul` | × 16 Pairs |
|---|---:|---:|---:|---:|
| `i64x2.mul` (`31×7×27 + 3×27 + 9 + 5 = 5,954`) | **5,954** | 3 | **17,862** | **285,792** |
| `i64x2.add` (`24,384`) + `i64x2.sub` (`21,860`) | **46,244** | 1 | **46,244** | **739,904** |
| `i64x2.shl` (`31×24 + 12` Toom-4 + `16` `2 * u31`, lowered by LLVM from `u31.add(u31)`) | **772** | 1 | **772** | **12,352** |
| `i64x2.shr_u` (`31×8 + 4`) | **252** | 1 | **252** | **4,032** |
| `i8x16.shuffle` | **3,586** | 1 | **3,586** | **57,376** |
| `i64x2.extend_{low,high}_i32x4_u` (`512` low + `512` high) | 1,024 | 1 | 1,024 | 16,384 |
| `i64x2.neg` | **57** | 1 | **57** | **912** |
| `i32x4.add` (`136`) + `i32x4.sub` (`120`) | **256** | 1 | **256** | **4,096** |
| `i32x4.neg` (`f_rev[7].neg()`) | **1** | 1 | **1** | **16** |
| `v128.load` (`256` `a` + `256` `b`, zero scratch) | 512 | 2 | 1,024 | 16,384 |
| `v128.store` (`256` `out`, zero scratch) | 256 | 2 | 512 | 8,192 |
| `call` (`poly_mul` -> `compute_all`) | 1 | 2 | 2 | 32 |
| **Algorithm Subtotal** | **58,915** | | **71,592** | **1,145,472** |
| Fixed Harness Floor (`pair_from_seeds` + `checksum` + `bench_polymul`; `0` allocator ops) | — | — | 41,258 | 660,128 |
| **Total `WORK`** | | | **112,850** | **1,805,600** |

Exact reconciliation with `run.log` (run seed `55bf85ea1ea61709`): `3,611,208 - 1,805,608 = 1,805,600` (`-2,512` WORK vs `4e8e44aa`'s `1,808,112`).

---

## 4. Verification & Contract Compliance

- **Frozen contract preserved** in `src/algorithm/mod.rs`: `pub struct Plan;`, `pub fn plan_new() -> Plan`, `pub fn poly_mul(_plan: &mut Plan, a: &[u32; 1024], b: &[u32; 1024]) -> [u32; 1024]`.
- **Native / wasm32 equivalence:** `U4::add`, `U4::sub`, `U4::neg`, `U4::shuffle`, `L::const_splat`, `L::pack_u32x4_shr8`, `L::pack_interleave_shr8`, `L::pack_shr8_with_u32x2_lo`, and `L::pack_shr8_with_u32x2_hi` compute bit-identical lanes on both native and `wasm32`.
- **No prohibited behavior:** Zero input special-casing, zero embedded fixtures, no filesystem/clock/env/network/randomness access, no `#[global_allocator]`, no external dependencies, zero compiler warnings.
- **Local checks executed:**
  - Debug `cargo test --locked` (default thread stack): 9/9 tests passed, zero warnings.
  - `cd harness && bash scoring/run.sh` (unmodified `harness/`, Rust `1.100.1`, run seed `55bf85ea1ea61709`): 9/9 native tests passed, `32/32 fixed pairs exact`, `metered outputs vs reference: full OK / half OK; fresh full-output check: 0 of 32 wrong`, `WORK: 1805600` (recorded unabridged in `submission/run.log`).
  - Pinned `llm-verifier@939a35dbb233c062ae514bd9abc62d3168eba1fc`: `check --root .`, fresh `intake`, and direct `checkers/work_gate.py` all passed (Docker is unavailable in this VM, so container-based `prepare-runtime` / `experiments` cannot run locally and are disclosed transparently).
