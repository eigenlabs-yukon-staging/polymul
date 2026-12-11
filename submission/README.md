# Rotation-Free Degree-62 `P[0]`-Elimination via `F_63 = 0` with Direct Splat Floor-Subtraction Recovery on Zero-Scratch 2-Adic Nussbaumer Convolution

**Reported `WORK`: `1,804,576`**
- Track baseline (polymul.best record 0073): `2,894,758` — reduction: **-1,090,182 WORK (-37.66% total; -48.79% algorithm WORK** after subtracting the immovable `660,128` harness pair-generation, checksum, and loop floor).
- Prior frontier (`21e61d26`): `1,805,568` — reduction: **-992 WORK (-62 weighted ops per `poly_mul`)**.
- Cumulative reduction over pre-elimination frontier (`4e8e44aa`, `1,808,112`): **-3,536 WORK (-221 weighted ops per `poly_mul`)**.

All arithmetic is **100% exact wrapping integer arithmetic in $(\mathbb{Z}/2^{64}\mathbb{Z})[X]/(X^{1024}+1)$**, implemented in two compact, zero-warning, std-only Rust files (`src/algorithm/mod.rs` 9,854 B + `src/algorithm/nuss.rs` 42,080 B; **51,934 B / 50.7 KiB total**). Every executed WebAssembly instruction (`i64x2.mul` at weight 3, `v128.load`/`v128.store`/`call` at weight 2, `i64x2` add/sub/neg/shl/shr_u, `i64x2.extend_{low,high}_i32x4_u`, `i8x16.shuffle`, and `i32x4.sub` at weight 1) matches the exact cost semantics specified in `rules.md`, with **zero floating-point operations, zero `v128.const` constants, zero `i32x4.add`/`i32x4.neg`, zero `ExtMul`/`DotI16x8S`/`LoadSimd` instructions, zero scalar ALU, zero branches, zero scratch memory, and zero heap allocations**.

---

## 1. What Changed and Why It Lowers `WORK`

In the prior frontier (`21e61d26`), the degree-62 structural zero $F_{63}(y) = U[31](y) + y V[31](y) \equiv 0 \pmod{2^{63}}$ was used to omit the 64th pointwise product **`P[63]`** (slot `fo15`, frequency 63). Because frequency 63 carries inverse-DFT twiddle $y^{-2 \cdot 31 \cdot j} = y^{2j}$, omitting `P[63]` shifted each folded digit $C_j$ by a **$j$-dependent rotation** $y^j D$ (`build_p63_corr`, `161` ops), requiring:
- `h_plus = h + 255` (`16` `i64x2.add` + `1` `v128.const(255)`) for ceiling division on positive/non-wrapped lanes,
- `p_rev[0..7]` and `f_rev[0..7]` reversed 4-tuple packing (`32` `i8x16.shuffle`),
- `f_rev[7].neg()` (`1` `i32x4.neg`) for straddle vectors, and
- a 60-entry sliding `U4` table `corr[0..60]` (`45` `i8x16.shuffle`).

Switching the omitted frequency from **`P[63]`** to the DC frequency **`P[0]`** (slot `fe0`, lane 0 of `hi[0]`) eliminates the rotation completely and cuts recovery cost from **`161` ops down to `99` ops (`-62` weighted ops / `poly_mul` = `-992` WORK)**:

1. **Omit `P[0]` on Slot `fe0` (`pw_16_eo_to_uv_even` + `cyc_toom4_32_scalar_hi`) — `0` extra ops:**
   - `pw_16_eo_to_uv_even` runs `cyc_toom4_32_scalar_hi` (`938` ops, exact same cost as `21e61d26`'s `cyc_toom4_32_scalar`) on `a_hi[0], b_hi[0]` (`fe0 = (P[0], P[1])`), reading lane 1 (`P[1]`) via `hi_pair`, computing `P[1]` in lane 1 (`16` `lo_pair` shuffles for even `j`, `0` shuffles for odd `j`), and leaving lane 0 (`P[0]`) arbitrary (`0` masking ops). All 16 slots of `pw_16_eo_to_uv(a_lo, b_lo)` run `cyc_toom4_32_x4`.

2. **Rotation-Free `P[0]` Recovery + Direct Splat Floor-Subtraction (`build_p0_corr`) — `-62` weighted ops / `poly_mul` (`-992` WORK):**
   - Because frequency $0$ has twiddle $y^{0 \cdot j} = +1$ for every digit $j \in \{0,\dots,31\}$, replacing `P[0]` with arbitrary $G$ leaves every `V[j]` exact and adds the **exact same constant** $\delta = P[0] - G$ to every `U[j]` (zero $y^j$ rotation!).
   - Computing `(r3_q3, r19) = inv_bfly32::<30>(u_hi[15], u_lo[15])` first gives `u31 = U_tilde[31]` (`16` shuf), `v31 = V[31]` (`15` shuf, `v31[15]` fused by LLVM into `yv31_0`), `yv31 = y * V[31]` (`1` neg + `1` shuf), `f63 = u31 + yv31 = -delta` (`16` adds), and `E = (1 + y) * f63 = -(1 + y) * delta` (`1` neg + `1` shuf + `16` adds).
   - Every folded digit satisfies $C_j = \tilde{C}_j - E \equiv 0 \pmod{256}$ **independently of $j$**. Because $X - E \equiv 0 \pmod{256}$ implies $X \bmod 256 = E \bmod 256$ and therefore
     $$\frac{X - E}{256} \equiv \left\lfloor\frac{X}{256}\right\rfloor - \left\lfloor\frac{E}{256}\right\rfloor \pmod{2^{32}},$$
     **no `+ 255` ceiling adjustment, no `i32x4.neg`, and no 60-entry sliding table are needed!**
   - Each `E[k]` (`k = 0..15`) broadcasts directly to two splatted `U4` vectors via single-instruction byte shuffles `L::splat_lo_shr8(E[k])` and `L::splat_hi_shr8(E[k])` (`32` shuffles total vs `16 + 16 + 45 = 77` shuffles in `build_p63_corr`), and every one of the 256 packed outputs across all 8 quads uniformly executes `.sub(corr[c])` (`256` `i32x4.sub`, zero `i32x4.add`).
   - On quad 7 (`j = 28..31`), since `V[31]` is exact and `F_63 = U[31] + y V[31] == 0`, exact digit 31 is $C_{31} = 2 U[31] = -2 (y V[31])$ (low byte `0x00`). Setting `s31_adj[k] = E[k] - 2 * yv31[k]` (`16` shl + `16` sub, reusing already-computed `yv31`) makes `(s31_adj >> 8) - (E >> 8) == out_31 (mod 2^32)` bit-exact with zero masking and zero extra ops.

3. **Net Instruction Delta vs Prior Frontier (`21e61d26`):**
   - `-16` `i64x2.add/sub` (`h_plus` eliminated), `-45` `i8x16.shuffle` (`77 -> 32` shuffles in `build_p0_corr`), `-1` `i32x4.neg` (`1 -> 0`), plus `-1` `v128.const` (weight 0) = **`-62` weighted ops / `poly_mul` = `-992` WORK**, and `3,808 B` smaller source.

---

## 2. Algebraic Proof of Exactness Modulo $2^{32}$

1. **Impulse Propagation for Omitted `P[0]` (`hi_in[0]` Lane 0):**
   - Adding $\delta = P[0] - G$ to `a[0]` lane 0 of `dit16_inv_uv(a)` (where all `b` operands on the `a[0]` branch carry zero impulse through stages $h = 1, 2, 4, 8$) adds $+\delta$ to lane 0 of every `u_hi[k]` ($k = 0..15$) and $0$ to lane 1 and `u_lo`.
   - Stage $h = 16$ (`inv_bfly32::<2k>(u_hi[k], u_lo[k])`) therefore gives $U[j] = \tilde{U}[j] + \delta$ and $V[j] = \tilde{V}[j]$ (exact) for every $j \in \{0,\dots,31\}$.
   - Consequently $F_j = \tilde{F}_j + \delta$ and $F_{j+32} = \tilde{F}_{j+32} + \delta$ for all $j = 0..31$, so every folded output satisfies
     $$C_j = F_j + y F_{j+32} = \tilde{C}_j + (1 + y)\delta \pmod{2^{63}}.$$
   - At $j = 31$, $F_{63} = U[31] + y V[31] \equiv 0 \pmod{2^{63}}$ implies $\tilde{F}_{63} = \tilde{U}[31] + y V[31] \equiv -\delta \pmod{2^{63}}$, so $E = (1 + y)\tilde{F}_{63} \equiv -(1 + y)\delta \pmod{2^{63}}$ and $C_j \equiv \tilde{C}_j - E \pmod{2^{63}}$ identically for all $j \in \{0,\dots,31\}$.
2. **Bit-Exactness of Floor Subtraction Modulo $2^{32}$:**
   - Write $X = \tilde{C}_j[c] \bmod 2^{63}$ and $Y = E[c] \bmod 2^{63}$. Because $X - Y \equiv 256 \cdot \mathrm{out}_j[c] \pmod{2^{63}}$, we have $X \equiv Y \pmod{256}$, i.e. $X = 256 q_X + r$ and $Y = 256 q_Y + r$ with identical low byte $r \in \{0,\dots,255\}$.
   - Hence $(X - Y)/256 = q_X - q_Y = \lfloor X/256 \rfloor - \lfloor Y/256 \rfloor \pmod{2^{32}}$. Since bits `0..39` sit 23 bits below bit 63, unsigned `((X >> 8) as u32).wrapping_sub((Y >> 8) as u32)` recovers $\mathrm{out}_j[c] \bmod 2^{32}$ bit-identically for all inputs on both native and `wasm32`.
   - For digit 31, $C_{31} = 2 U[31] = -2 y V[31]$ is exact mod $2^{64}$ with low byte `0x00`, so `s31_adj[c] = E[c] - 2*(y V[31])[c] = E[c] + 256 * out_31[c]` satisfies `((s31_adj[c] >> 8) as u32).wrapping_sub((E[c] >> 8) as u32) == out_31[c] (mod 2^32)` bit-identically for all $c \in \{0,\dots,31\}$.

---

## 3. Exact Weighted Operation Accounting (Matching `rules.md` Weights)

Audited directly on the compiled `polymul_wasm_meter.wasm` (`wasm32-unknown-unknown`, Rust `1.100.1`, `compute_all` function #8: `512,106` bytes, `v128_locals = 7,512`, `0` scalar locals, `0` stack spills):

| Instruction / Component | Count / `poly_mul` | Weight | Weighted / `poly_mul` | × 16 Pairs |
|---|---:|---:|---:|---:|
| `i64x2.mul` (`31×7×27 + 3×27 + 9 + 5 = 5,954`) | 5,954 | 3 | 17,862 | 285,792 |
| `i64x2.add` (`24,369`) + `i64x2.sub` (`21,859`) (`-16` vs `21e61d26`) | **46,228** | 1 | **46,228** | **739,648** |
| `i64x2.shl` (`31×24 + 12` Toom-4 + `16` `2 * yv31`, lowered by LLVM from `yv31.add(yv31)`) | 772 | 1 | 772 | 12,352 |
| `i64x2.shr_u` (`31×8 + 4`) | 252 | 1 | 252 | 4,032 |
| `i8x16.shuffle` (`-45` vs `21e61d26`'s `3,584`) | **3,539** | 1 | **3,539** | **56,624** |
| `i64x2.extend_{low,high}_i32x4_u` (`512` low + `512` high) | 1,024 | 1 | 1,024 | 16,384 |
| `i64x2.neg` | 57 | 1 | 57 | 912 |
| `i32x4.sub` (`8 × 32` uniform floor subtractions; `0` `i32x4.add`, `0` `i32x4.neg`) | **256** | 1 | **256** | **4,096** |
| `v128.load` (`256` `a` + `256` `b`, zero scratch) | 512 | 2 | 1,024 | 16,384 |
| `v128.store` (`256` `out`, zero scratch) | 256 | 2 | 512 | 8,192 |
| `call` (`poly_mul` -> `compute_all`) | 1 | 2 | 2 | 32 |
| **Algorithm Subtotal** | **58,851** | | **71,528** | **1,144,448** |
| Fixed Harness Floor (`pair_from_seeds` + `checksum` + `bench_polymul`; `0` allocator ops) | — | — | 41,258 | 660,128 |
| **Total `WORK`** | | | **112,786** | **1,804,576** |

Exact reconciliation with `run.log` (run seed `108cd121a0923e17`): `3,609,160 - 1,804,584 = 1,804,576` (`-992` WORK vs `21e61d26`'s `1,805,568`).

---

## 4. Verification & Contract Compliance

- **Frozen contract preserved** in `src/algorithm/mod.rs`: `pub struct Plan;`, `pub fn plan_new() -> Plan`, `pub fn poly_mul(_plan: &mut Plan, a: &[u32; 1024], b: &[u32; 1024]) -> [u32; 1024]`.
- **Native / wasm32 equivalence:** `U4::sub`, `L::splat_lo_shr8`, `L::splat_hi_shr8`, and all preserved `U4`/`L` helpers compute bit-identical lanes on both native and `wasm32`.
- **No prohibited behavior:** Zero input special-casing, zero embedded fixtures, no filesystem/clock/env/network/randomness access, no `#[global_allocator]`, no external dependencies, zero compiler warnings.
- **Local checks executed:**
  - Debug `cargo test --locked` (default thread stack): 9/9 tests passed, zero warnings.
  - `cd harness && bash scoring/run.sh` (unmodified `harness/`, Rust `1.100.1`, run seed `108cd121a0923e17`): 9/9 native tests passed, `32/32 fixed pairs exact`, `metered outputs vs reference: full OK / half OK; fresh full-output check: 0 of 32 wrong`, `WORK: 1804576` (recorded unabridged in `submission/run.log`).
  - Pinned `llm-verifier@939a35dbb233c062ae514bd9abc62d3168eba1fc`: `check --root .`, fresh `intake`, and direct `checkers/work_gate.py` all passed (Docker is unavailable in this VM, so container-based `prepare-runtime` / `experiments` cannot run locally and are disclosed transparently).
