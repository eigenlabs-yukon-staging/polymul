# Pre-Paired 121-Op Gauss `neg_mul8_scalar` on Degree-62 `P[63]`-Eliminated Zero-Scratch 2-Adic Nussbaumer Convolution with Exact `i32x4` Ceiling-Carry Recovery

**Reported `WORK`: `1,805,568`**
- Track baseline (polymul.best record 0073): `2,894,758` — reduction: **-1,089,190 WORK (-37.63% total; -48.74% algorithm WORK** after subtracting the immovable `660,128` harness pair-generation, checksum, and loop floor).
- Prior frontier (`985bd26d`): `1,805,600` — reduction: **-32 WORK (-2 weighted ops per `poly_mul`)**.

All arithmetic is **100% exact wrapping integer arithmetic in $(\mathbb{Z}/2^{64}\mathbb{Z})[X]/(X^{1024}+1)$**, implemented in two compact, zero-warning, std-only Rust files (`src/algorithm/mod.rs` 10,721 B + `src/algorithm/nuss.rs` 45,021 B; **55,742 B / 54.4 KiB total**). Every executed WebAssembly instruction (`i64x2.mul` at weight 3, `v128.load`/`v128.store`/`call` at weight 2, `i64x2` add/sub/neg/shl/shr_u, `i64x2.extend_{low,high}_i32x4_u`, `i8x16.shuffle`, and `i32x4` add/sub/neg at weight 1) matches the exact cost semantics specified in `rules.md`, with **zero floating-point operations, zero odd-divisor constants, zero `ExtMul`/`DotI16x8S`/`LoadSimd` instructions, zero scalar ALU, zero branches, zero scratch memory, and zero heap allocations**.

---

## 1. What Changed and Why It Lowers `WORK`

1. **Direct Pre-Paired `(sa01, sa23, sb01, sb23)` Input Schedule for `neg_mul4_ab_lockstep` (`123 -> 121` Ops in `neg_mul8_scalar`) — `-32` WORK (`-2` `i8x16.shuffle` / `poly_mul`):**
   - In the prior frontier (`985bd26d`), `neg_mul8_scalar` computed `P2 = (Ae + Ao) * (Be + Bo)` by first building four `(a, b)`-interleaved vectors `s_ab[m] = (sa[m], sb[m]) = lo_pair(ea6[m], eb6[m]) + hi_pair(ea6[m], eb6[m])` (`8` shuffles + `4` adds = `12` ops), and then `neg_mul4_ab_lockstep(s_ab)` immediately unpacked `s_ab[0..3]` back into same-operand pairs `(sa0, sa1), (sb0, sb1), (sa2, sa3), (sb2, sb3)` and `(u4, u5)` via `9` shuffles (`5` pre-adds + `9` shuffles = `14` pre-ops; `26` pre-ops total before the 5 `i64x2.mul`s).
   - Building same-operand sum pairs directly from `ea6` and `eb6`:
     - `sa01 = lo_pair(ea6[0], ea6[1]) + hi_pair(ea6[0], ea6[1]) = (sa0, sa1)`
     - `sa23 = lo_pair(ea6[2], ea6[3]) + hi_pair(ea6[2], ea6[3]) = (sa2, sa3)`
     - `sb01 = lo_pair(eb6[0], eb6[1]) + hi_pair(eb6[0], eb6[1]) = (sb0, sb1)`
     - `sb23 = lo_pair(eb6[2], eb6[3]) + hi_pair(eb6[2], eb6[3]) = (sb2, sb3)`
     uses the **exact same `8` shuffles + `4` adds = `12` ops**, but feeds `m01 = sa01 * sb01`, `m23 = sa23 * sb23`, and `m45 = (sa01 + sa23) * (sb01 + sb23)` with **zero transposes** (eliminating `6` of the `9` shuffles in `neg_mul4_ab_lockstep` while adding `4` shuffles for `(u67_a, u67_b)` alongside `3` for `u8_ab`/`m8`: `9 -> 7` shuffles + `5` pre-adds = `12` pre-ops; `24` pre-ops total vs `26`).
   - Net reduction: **`-2` `i8x16.shuffle` per `poly_mul` (`-32` WORK across 16 metered multiplications)**, reducing `neg_mul4_ab_lockstep` to `42` ops, `neg_mul8_scalar` to `121` ops, and `cyc_toom4_32_scalar` to `938` ops (`-592` ops vs `cyc_toom4_32_x4`).

2. **Preserved Architecture from `985bd26d`:**
   - Shuffle-free adjacent-pair `u32x4 -> i64x2` loads (`512` `v128.load` + `1,024` extends), 4 stages of `(2p, 2p+1)`-lockstep forward DIT (`0` shuffles, `0` negs), single Stage-5 transpose-combine (`2,048` shuffles + `32` `i64x2.neg`), 31 two-lane calls to scale-4 7-point Cyclotomic-Toom-4 over $S_8$ using the exact 166-op `neg_mul8` (`1,530` ops each), degree-62 `P[63]`-elimination via `F_63 = 0` on slot `fo15` (`cyc_toom4_32_scalar`), lockstep `(U, V)` inverse DIT, exact 60-entry `i32x4` ceiling-carry recovery (`build_p63_corr`, `1` `i32x4.neg`, `.sub` for `idx <= 28` and `.add` for `idx >= 29`), unmasked `s31_adj = 2*U[31] + h` quad-7 packing, and zero-scratch single-function register-resident execution (`v128_locals = 5,809`, `0` stack spills).

---

## 2. Algebraic Proof of Exactness Modulo $2^{32}$

1. **Equivalence of Pre-Paired `neg_mul4_ab_lockstep`:**
   - With `ea6[m] = (Ae[m], Ao[m])` and `eb6[m] = (Be[m], Bo[m])` (`m = 0..3`), `sa01 = (sa0, sa1)`, `sa23 = (sa2, sa3)`, `sb01 = (sb0, sb1)`, `sb23 = (sb2, sb3)` where `sa_m = Ae[m] + Ao[m]` and `sb_m = Be[m] + Bo[m]`.
   - Then `u45_a = (sa0 + sa2, sa1 + sa3)`, `u45_b = (sb0 + sb2, sb1 + sb3)`, `u67_a = (sa0 + sa1, sa2 + sa3)`, `u67_b = (sb0 + sb1, sb2 + sb3)`, and `u8_ab = (sa0 + sa1 + sa2 + sa3, sb0 + sb1 + sb2 + sb3)`.
   - The five `i64x2.mul` instructions `m01, m23, m45, m67, m8` compute the exact same nine scalar Karatsuba products `m0..m8` over $\mathbb{Z}$ as `985bd26d`, so `neg_mul4_ab_lockstep`, `neg_mul8_scalar`, and `cyc_toom4_32_scalar` produce bit-identical results for all inputs.
2. **Exactness of `P[63]`-Omission and `i32x4` Ceiling-Carry Recovery:**
   - Unchanged from `985bd26d`: `neg_mul8`, `neg_mul4`, `neg_mul4_ab_lockstep`, and `neg_mul8_scalar` are exact over $\mathbb{Z}$; `cyc_toom4_32_x4` and `cyc_toom4_32_scalar` return scale-4 products exact mod $2^{63}$; `F_63 = U[31] + y V[31] == 0 (mod 2^63)` gives `D = (1 - y) delta = y h` where `f63 = U[31] + y V_tilde[31]` and `h = (y - 1) f63`; and `C_j = C_tilde_j + y^j D == 0 (mod 256)` makes `(C_j >> 8) == (C_tilde_j >> 8) + ceil((y^j D) / 256) (mod 2^32)` bit-exact on both native and `wasm32`, with `(((2 * U[31][c]).wrapping_add(h[c])) >> 8) as u32 - (h[c] >> 8) as u32 == out_31[c] (mod 2^32)` on quad 7.

---

## 3. Exact Weighted Operation Accounting (Matching `rules.md` Weights)

Audited directly on the compiled `polymul_wasm_meter.wasm` (`wasm32-unknown-unknown`, Rust `1.100.1`, `compute_all` function #8: `508,621` bytes, `v128_locals = 5,809`, `0` scalar locals, `0` stack spills):

| Instruction / Component | Count / `poly_mul` | Weight | Weighted / `poly_mul` | × 16 Pairs |
|---|---:|---:|---:|---:|
| `i64x2.mul` (`31×7×27 + 3×27 + 9 + 5 = 5,954`) | 5,954 | 3 | 17,862 | 285,792 |
| `i64x2.add` (`24,384`) + `i64x2.sub` (`21,860`) | 46,244 | 1 | 46,244 | 739,904 |
| `i64x2.shl` (`31×24 + 12` Toom-4 + `16` `2 * u31`, lowered by LLVM from `u31.add(u31)`) | 772 | 1 | 772 | 12,352 |
| `i64x2.shr_u` (`31×8 + 4`) | 252 | 1 | 252 | 4,032 |
| `i8x16.shuffle` (`-2` vs `985bd26d`'s `3,586`) | **3,584** | 1 | **3,584** | **57,344** |
| `i64x2.extend_{low,high}_i32x4_u` (`512` low + `512` high) | 1,024 | 1 | 1,024 | 16,384 |
| `i64x2.neg` | 57 | 1 | 57 | 912 |
| `i32x4.add` (`136`) + `i32x4.sub` (`120`) | 256 | 1 | 256 | 4,096 |
| `i32x4.neg` (`f_rev[7].neg()`) | 1 | 1 | 1 | 16 |
| `v128.load` (`256` `a` + `256` `b`, zero scratch) | 512 | 2 | 1,024 | 16,384 |
| `v128.store` (`256` `out`, zero scratch) | 256 | 2 | 512 | 8,192 |
| `call` (`poly_mul` -> `compute_all`) | 1 | 2 | 2 | 32 |
| **Algorithm Subtotal** | **58,913** | | **71,590** | **1,145,440** |
| Fixed Harness Floor (`pair_from_seeds` + `checksum` + `bench_polymul`; `0` allocator ops) | — | — | 41,258 | 660,128 |
| **Total `WORK`** | | | **112,848** | **1,805,568** |

Exact reconciliation with `run.log` (run seed `8d5440b9d85c374b`): `3,611,144 - 1,805,576 = 1,805,568` (`-32` WORK vs `985bd26d`'s `1,805,600`).

---

## 4. Verification & Contract Compliance

- **Frozen contract preserved** in `src/algorithm/mod.rs`: `pub struct Plan;`, `pub fn plan_new() -> Plan`, `pub fn poly_mul(_plan: &mut Plan, a: &[u32; 1024], b: &[u32; 1024]) -> [u32; 1024]`.
- **Native / wasm32 equivalence:** All `U4` and `L` methods compute bit-identical lanes on both native and `wasm32`.
- **No prohibited behavior:** Zero input special-casing, zero embedded fixtures, no filesystem/clock/env/network/randomness access, no `#[global_allocator]`, no external dependencies, zero compiler warnings.
- **Local checks executed:**
  - Debug `cargo test --locked` (default thread stack): 9/9 tests passed, zero warnings.
  - `cd harness && bash scoring/run.sh` (unmodified `harness/`, Rust `1.100.1`, run seed `8d5440b9d85c374b`): 9/9 native tests passed, `32/32 fixed pairs exact`, `metered outputs vs reference: full OK / half OK; fresh full-output check: 0 of 32 wrong`, `WORK: 1805568` (recorded unabridged in `submission/run.log`).
  - Pinned `llm-verifier@939a35dbb233c062ae514bd9abc62d3168eba1fc`: `check --root .`, fresh `intake`, and direct `checkers/work_gate.py` all passed (Docker is unavailable in this VM, so container-based `prepare-runtime` / `experiments` cannot run locally and are disclosed transparently).
