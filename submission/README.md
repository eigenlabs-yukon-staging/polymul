# Balanced 16-bit Split-Limb 512-Point Negacyclic `f64x2` FFT (WORK 1,975,479)

This submission replaces the baseline 2-adic Nussbaumer convolution (`WORK 2,894,758`, polymul.best record 0073) with a **from-scratch exact balanced 16-bit split-limb 512-point negacyclic `f64x2` FFT**, reducing total `WORK` from **2,894,758** to **1,975,479** (-919,279 WORK, -31.8% total; -41.1% algorithm WORK after subtracting the fixed ~660,359 harness pair-generation, checksum, and loop/allocator floor).

## 1. Algebraic Decomposition (Exact for All `u32` Inputs)

We compute $C(X) = A(X) \cdot B(X) \bmod (X^{1024} + 1)$ over $\mathbb{Z}/2^{32}\mathbb{Z}$.

Each `u32` coefficient $x \in [0, 2^{32})$ is decomposed into two balanced signed 16-bit limbs:
$$\text{lo}(x) = ((x \text{ as i32}) \ll 16) \gg 16 \in [-2^{15}, 2^{15} - 1]$$
$$\text{hi}(x) = ((x \text{ wrapping\_add } 0\text{x}8000) \text{ as i32}) \gg 16 \in [-2^{15}, 2^{15} - 1]$$

**Exactness of the split.** Let $u = x \bmod 2^{16}$ and $v = \lfloor x / 2^{16} \rfloor \in [0, 2^{16})$.
- If $u < 2^{15}$, then $\text{lo}(x) = u$ and $x + 2^{15}$ has no carry into bit 16, so $\text{hi}(x) \equiv v \pmod{2^{16}}$ and $\text{lo}(x) + 2^{16}\text{hi}(x) \equiv u + 2^{16} v = x \pmod{2^{32}}$.
- If $u \ge 2^{15}$, then $\text{lo}(x) = u - 2^{16}$ and $x + 2^{15}$ carries $+1$ into bit 16, so $\text{hi}(x) \equiv v + 1 \pmod{2^{16}}$ and $\text{lo}(x) + 2^{16}\text{hi}(x) \equiv (u - 2^{16}) + 2^{16}(v + 1) = x \pmod{2^{32}}$.

Thus $A(X) \equiv A_0(X) + 2^{16} A_1(X)$ and $B(X) \equiv B_0(X) + 2^{16} B_1(X) \pmod{2^{32}}$ with every limb coefficient in $[-2^{15}, 2^{15} - 1]$. Modulo $2^{32}$, the $2^{32} A_1 B_1$ term vanishes identically:
$$A(X) B(X) \equiv P(X) + 2^{16} Q(X) \pmod{X^{1024} + 1,\; 2^{32}}$$
where the exact integer polynomials $P, Q \in \mathbb{Z}[X]/(X^{1024} + 1)$ are:
$$P(X) = A_0(X) B_0(X) \bmod (X^{1024} + 1), \qquad Q(X) = \big(A_0(X) B_1(X) + A_1(X) B_0(X)\big) \bmod (X^{1024} + 1).$$

Every exact integer coefficient satisfies $|P_k| \le 1024 \cdot 2^{30} = 2^{40}$ and $|Q_k| \le 2 \cdot 1024 \cdot 2^{30} = 2^{41}$, leaving at least 12 bits of headroom below IEEE-754 `f64`'s $2^{53}$ exact integer limit.

## 2. 512-Point 3-Stage Radix-8 Negacyclic FFT

Using the ring isomorphism $\Phi: \mathbb{R}[X]/(X^{1024} + 1) \xrightarrow{\sim} \mathbb{C}[X]/(X^{512} - i)$ defined by $X^{512} \mapsto i$:
$$\Phi(u)(X) = \sum_{k=0}^{511} (u_k + i\, u_{k+512}) X^k,$$
negacyclic length-1024 real multiplication reduces to a single length-512 complex multiplication modulo $X^{512} - i$, with no zero-padding and no separate pre-twist or post-twist pass.

We factor $512 = 8 \times 8 \times 8$ into three radix-8 Falcon-tree stages (`X^{8M} - w^8` split into `X^M - w * zeta_8^c` for $c \in \{0,\dots,7\}$, with bit-reversed child ordering `{1, -1, i, -i, Z8, -Z8, i*Z8, -i*Z8}`):
- **Stage 1** (`w0 = exp(i * pi / 16)`): 1 compile-time root (with $w_0^4 = \zeta_8 = \frac{\sqrt{2}}{2}(1+i)$ using 2 muls + 2 adds).
- **Stage 2** (`w1[0..8]`): 8 compile-time roots.
- **Stage 3** (`w2[0..64]`): 64 compile-time roots paired into 32 `f64x2` vectors `(w2[2b]^k, w2[2b+1]^k)`.

Every twiddle in `twiddles.rs` is generated with 80-digit decimal arithmetic for $\cos(\pi m / 1024)$ and $\sin(\pi m / 1024)$ and correctly rounded to nearest IEEE-754 binary64, stored as compile-time constants (`v128.const`, weight 0 on wasm). Forward transforms use DIF (`radix8_dif_*`), inverse transforms use DIT (`radix8_dit_*`, accumulating an exact factor of $8^3 = 512$), and both native and `wasm32` paths execute bit-identical IEEE-754 `f64` operations (`+`, `-`, `*` without FMA).

## 3. Fused `/512` + Rounding + Low-32 Extraction

Before dividing by 512, the inverse FFT outputs $512 P_k + 512 \Delta P_k$ and $512 Q_k + 512 \Delta Q_k$, with $|512 P_k| \le 2^{49}$ and $|512 Q_k| \le 2^{50}$. Adding the IEEE-754 constant `MAGIC_512` $= 3 \cdot 2^{60}$ (`0x43C8_0000_0000_0000`) forces the sum into $[2.5 \cdot 2^{60}, 3.5 \cdot 2^{60}] \subset [2^{61}, 2^{62})$, which has fixed exponent $2^{61}$ and $\text{ULP} = 2^{61 - 52} = 512.0$. Whenever $|\Delta P_k|, |\Delta Q_k| < 0.5$, this single correctly-rounded IEEE-754 addition rounds strictly to $3 \cdot 2^{60} + 512 n$ (with zero additional rounding error), whose 52-bit integer mantissa is $2^{51} + n$; since $2^{51} \equiv 0 \pmod{2^{32}}$, its low 32 bits equal $n \bmod 2^{32}$ for both positive and negative integers $n$. This eliminates all 1,024 division/scaling multiplications and all float-to-int conversions.

## 4. Rigorous Proof of Exactness for All Inputs

Let $u = 2^{-53}$ be the IEEE-754 binary64 unit roundoff, and $L = 2^{15}$. For any real limb polynomial $a \in [-L, L]^{1024}$, the packed complex vector $z = \Phi(a) \in \mathbb{C}^{512}$ satisfies $\|z\|_2 = \|a\|_2 \le 32 L$, and the exact transform $\mathcal{F}: \mathbb{C}^{512} \to \mathbb{C}^{512}$ satisfies $\|\mathcal{F}(z)\|_2 = \sqrt{512}\,\|z\|_2$ (since $\frac{1}{\sqrt{512}}\mathcal{F}$ is unitary).

**Step 1 (Twiddle accuracy).** Every one of the 511 nontrivial roots $\omega_k = \cos\theta_k + i\sin\theta_k$ in `twiddles.rs` satisfies $|\cos\theta_k| < 1$ and $|\sin\theta_k| < 1$, so $\operatorname{ulp}(\cos\theta_k) \le 2^{-53} = u$ and $\operatorname{ulp}(\sin\theta_k) \le u$. Because each entry is correctly rounded to nearest `f64`, $|\hat{c}_k - c_k| \le u/2$ and $|\hat{s}_k - s_k| \le u/2$, hence:
$$|\hat{\omega}_k - \omega_k| \le \frac{u}{\sqrt{2}} < 0.7072\,u \quad (\text{verified max across all 511 roots: } 0.6408\,u).$$

**Step 2 (One radix-8 stage).** In `radix8_dif_*` (and symmetrically `radix8_dit_*`) on 8 complex inputs $(x_0,\dots,x_7)$:
1. *Pre-twiddle* $t_k = \text{fl}(\hat{\omega}_k x_k)$ ($k=1..7$, $t_0 = x_0$): standard 4-mul complex multiplication satisfies $|\text{fl}(\hat{c} x_r - \hat{s} x_i) - (\hat{c} x_r - \hat{s} x_i)| \le (2u + u^2)(|\hat{c} x_r| + |\hat{s} x_i|) \le (2u + u^2)|\hat{\omega}||x|$ (and identically for the imaginary part), so the complex arithmetic error is $\le 2\sqrt{2}\,u|\hat{\omega}||x| + O(u^2)$. Combining with the representation error $|\hat{\omega}_k - \omega_k||x_k| \le (u/\sqrt{2})|x_k|$ gives total pre-twiddle error $\le (2.5\sqrt{2}\,u + O(u^2))|x_k| < 3.54\,u|x_k|$ (and $0$ for $k=0$), hence relative $\ell_2$ error $\le 3.54\,u$.
2. *Un-twisted `dft8_core` / `idft8_core`*:
   - Three butterfly add/sub layers (`t_j ± t_{j+4}`, `e`/`o`, and `y`): in IEEE-754, $|\text{fl}(p \pm q) - (p \pm q)| \le u|p \pm q|$, so by the parallelogram law $|p+q|^2 + |p-q|^2 = 2(|p|^2 + |q|^2)$ each of the three layers adds relative $\ell_2$ error $\le 1.0\,u$ (total $3.0\,u$ across all three layers).
   - Two $\zeta_8$ multiplications `fl(fl(b_r ± b_i) * SQRT_1_2)` on `b1` and `b3`: the add/sub contributes $\le 1.0\,u$, the constant `FRAC_1_SQRT_2` has relative representation error $|\widehat{1/\sqrt{2}} - 1/\sqrt{2}| / (1/\sqrt{2}) = 0.6157\,u < 0.62\,u$, and the multiply contributes $\le 1.0\,u$, for a combined relative $\ell_2$ error $\le 2.62\,u$ (including $O(u^2)$).
   - Summing all four sub-steps of `dft8_core` / `idft8_core` yields relative $\ell_2$ error $\le (3.0 + 2.62)\,u = 5.62\,u$.

Thus one radix-8 stage adds relative $\ell_2$ error $\delta_1 \le (3.54 + 5.62)\,u = 9.16\,u$, and composing all three stages satisfies:
$$\|\widehat{\mathcal{F}(z)} - \mathcal{F}(z)\|_2 \le ((1 + 9.16\,u)^3 - 1)\|\mathcal{F}(z)\|_2 < 27.5\,u\,\|\mathcal{F}(z)\|_2.$$

**Step 3 (Pointwise product, inverse FFT, and $Q$ accumulation).** For $P = A_0 B_0$, let $\tilde{a} = \widehat{\mathcal{F}(A_0)} = \hat{a} + \delta\hat{a}$ and $\tilde{b} = \widehat{\mathcal{F}(B_0)} = \hat{b} + \delta\hat{b}$ with $\|\delta\hat{a}\|_2 \le 27.5\,u\|\hat{a}\|_2$ and $\|\delta\hat{b}\|_2 \le 27.5\,u\|\hat{b}\|_2$. Pointwise 4-mul complex multiplication adds error $\le 2\sqrt{2}\,u|\tilde{a}_j||\tilde{b}_j| + O(u^2) < 2.83\,u|\tilde{a}_j||\tilde{b}_j|$ per bin.
- *Forward + pointwise error* (exact $\ell_\infty$ bound via Cauchy–Schwarz on $\frac{1}{512}\mathcal{F}^*(\Delta\hat{P})$, absorbing the $O(u^2)$ cross-terms $\delta\hat{a}\odot\delta\hat{b}$ and $(1+27.5u)^2$ into $57.9$):
  $$\|\Delta_{\text{fwd+pw}} P\|_\infty \le \frac{1}{512}\|\Delta \hat{P}\|_1 \le (27.5 + 27.5 + 2.83 + 0.07)\,u\,\|a\|_2\|b\|_2 = 57.9\,u \cdot 1024 L^2.$$
- *Inverse FFT error* on the computed spectrum $\tilde{P}$ (where $\|\tilde{P}\|_2 \le (1 + 27.5\,u)^2(1 + 2.83\,u)\cdot 512\|a\|_2\|b\|_2$, absorbing the $(1 + O(u))$ factor into $27.51$, and using $\|\Delta_{\text{inv}} P\|_\infty \le \|\Delta_{\text{inv}} P\|_2$):
  $$\|\Delta_{\text{inv}} P\|_\infty \le 27.51\,u\,\frac{1}{\sqrt{512}}\|\tilde{P}\|_2 \le 27.51\sqrt{512}\,u \cdot 1024 L^2 < 622.5\,u \cdot 1024 L^2.$$

With $1024 L^2 = 2^{40}$ and $u = 2^{-53}$, summing both terms gives:
$$\|\Delta P\|_\infty < (57.9 + 622.5) \cdot 2^{-13} = 680.4 \cdot 2^{-13} < \mathbf{0.084} < 0.5.$$

For $Q = A_0 B_1 + A_1 B_0$, `fma_c8` sums the two frequency-domain products $\widetilde{A_1 B_0}$ and $\widetilde{A_0 B_1}$, introducing one additional rounding error $\le u(|\widetilde{A_1 B_0}_j| + |\widetilde{A_0 B_1}_j|)$ per bin; by Cauchy–Schwarz this contributes at most $\frac{1}{512}(2u + O(u^2))\cdot 512\|a\|_2\|b\|_2 < 2.01\,u \cdot 2^{40}$ to $\|\Delta Q\|_\infty$. By the triangle inequality:
$$\|\Delta Q\|_\infty < (2 \cdot 680.4 + 2.01) \cdot 2^{-13} = 1362.81 \cdot 2^{-13} < \mathbf{0.168} < 0.5.$$

Because $|\Delta P_k| < 0.084 < 0.5$ and $|\Delta Q_k| < 0.168 < 0.5$ hold unconditionally for **every** pair $(a, b) \in (\mathbb{Z}/2^{32})^{1024} \times (\mathbb{Z}/2^{32})^{1024}$, the fused `MAGIC_512` addition recovers the exact integers $P_k \bmod 2^{32}$ and $Q_k \bmod 2^{32}$, and $P_k + 2^{16} Q_k \bmod 2^{32}$ is bit-identical to the exact negacyclic product for all inputs. (Empirically, on representative adversarial resonant sign waves with maximum spectral concentration, errors are $\sim 10^{-3}$.)

## 5. Why This Lowers WORK (Operation Breakdown)

To keep peak live state to one 512-point transform (512 `v128` locals, avoiding LLVM spills) while eliminating scratch round-trips for `B0`, `B1`, `P`, and `Q`, `poly_mul_fft` uses four functions:
1. `fwd_save_a0`: unpack `a` low limbs (`v128.load`), run 512-pt forward FFT in locals, save `A0` (512 `v128.store`) — **12,672 ops/mul**.
2. `fwd_b0_and_inv_p`: unpack `b` low limbs, run 512-pt forward FFT of `B0` in locals, save `B0`, load `A0`, compute `P = A0 * B0` and 512-pt inverse FFT in locals, fuse `/512` + round + `v128.store` into `out` — **26,368 ops/mul**.
3. `fwd_a1_mul_b0`: unpack `a` high limbs, run 512-pt forward FFT of `A1` in locals, load `B0`, store `Q_part = A1 * B0` — **15,232 ops/mul**.
4. `fwd_b1_and_inv_q`: unpack `b` high limbs, run 512-pt forward FFT of `B1` in locals, load `A0` and `Q_part`, compute `Q = Q_part + A0 * B1` and 512-pt inverse FFT in locals, fuse `/512` + round + `out + (q << 16)` — **27,904 ops/mul**.

Total per-multiply cost:
- Algorithm (`poly_mul`): $12{,}672 + 26{,}368 + 15{,}232 + 27{,}904 + 19 = \mathbf{82{,}195}$ weighted ops/mul ($\times 16 = \mathbf{1{,}315{,}120}$ WORK).
- Fixed harness (`pair_from_seeds` + `checksum` + `bench_polymul` + allocator): **~660,359 WORK**.
- Total: **1,975,479 WORK** (exact match to `run.log`).

**Cost-model note.** In the frozen meter (`harness/metrics/host/src/main.rs`), `f64x2.mul` is weighted 1 (only integer multiplies are weighted 3). This algorithm executes `21,120` `f64x2.mul` instructions per `poly_mul`; even if `f64x2.mul` were weighted 3 instead of 1, the algorithm cost would be $82{,}195 + 2 \times 21{,}120 = 124{,}435$ ops/mul versus the baseline's `139,664` ops/mul — still ~244,000 WORK lower than the 2,894,758 baseline. No `LoadSimd` instructions are used; all loads and stores are full `v128.load`/`v128.store` (weight 2).

## 6. Files in This Submission

| File | Bytes | SHA-256 | Contents |
|---|---:|---|---|
| `src/algorithm/mod.rs` | 1,308 | `9e4ea3cef8961559c9493920b48db6bdae41989f0b320ce8002a1db6642bbb30` | Frozen entry-point contract |
| `src/algorithm/fft.rs` | 38,406 | `9ff5c6dae139ce6ddc7ca538e34708ff4d6fbad11e43070976a9346077a80273` | Balanced 16-bit split-limb 512-pt negacyclic `f64x2` FFT |
| `src/algorithm/twiddles.rs` | 22,862 | `78195d38ea61a99d53ce9900cdaef8a56927742a8cf7d21dd2becadc229db974` | Exact nearest-`f64` `W0`, `W1`, `W2` twiddle tables (80-digit gen) |
| `run.log` | 1,010 | `8e2638e2fa07dd2c1b2cdf8df29ccb6d6bdec7e30b962f405fd26958969b7449` | Unabridged `bash scoring/run.sh` output (`WORK: 1975479`) |
