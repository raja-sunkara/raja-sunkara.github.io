---
layout: page
title: "Lecture 17: Quasi-Newton Methods"
description: "Guest lecture (Zico Kolter): the quasi-Newton template, the secant equation, SR1 and Sherman–Morrison, BFGS and the Woodbury formula, positive definiteness, DFP and the Broyden class, superlinear convergence, implicit BFGS and L-BFGS, and stochastic quasi-Newton."
lecture: 17
video: https://www.youtube.com/watch?v=yKf_ZoeoKmc
slides: https://www.stat.cmu.edu/~ryantibs/convexopt-F18/lectures/quasi-newton.pdf
---

[&larr; All lectures]({{ '/convex-optimization/' | relative_url }}) · [Video](https://www.youtube.com/watch?v=yKf_ZoeoKmc) (~80 min) · [Slides](https://www.stat.cmu.edu/~ryantibs/convexopt-F18/lectures/quasi-newton.pdf)

_Guest lecturer: Zico Kolter (CMU Computer Science). The lecture opened with a moment of silence for the victims of the Tree of Life synagogue attack in Pittsburgh._

### 17.1 Context (3:30–6:45)

Recap of primal–dual interior-point methods: Newton's method on the perturbed KKT residual, with iterates that become feasible as they converge. Kolter's view: interior-point methods are an under-appreciated breakthrough; we now take for granted that medium-scale SDPs can be solved at all. Quasi-Newton methods are another such "taken for granted" technology.

Plan: SR1, BFGS, DFP and the Broyden class; convergence (stated, not proved); L-BFGS; a glance at stochastic quasi-Newton methods.

---

### 17.2 Motivation: between gradient descent and Newton (6:45–12:30)

Back to **unconstrained, smooth convex** minimization $$\min_xf(x)$$, with $$f$$ convex and twice differentiable.

- Gradient descent: $$x^+=x-t\nabla f(x)$$, $$O(n)$$ per step.
- Newton: $$x^+=x-t(\nabla^2f(x))^{-1}\nabla f(x)$$, locally quadratic convergence, but (1) the $$n\times n$$ Hessian may be too big to **compute or store**, and (2) **solving** $$\nabla^2f(x)\Delta x=-\nabla f(x)$$ costs $$O(n^3)$$ when dense.

**Quasi-Newton:** solve instead

$$
B\,\Delta x=-\nabla f(x),
$$

where $$B\approx\nabla^2f(x)$$ is **easy to compute or represent** and **easy to solve with**.

|               | Newton     | Quasi-Newton (BFGS) | L-BFGS    | Gradient descent |
| ------------- | ---------- | ------------------- | --------- | ---------------- |
| Cost per step | $$O(n^3)$$ | $$O(n^2)$$          | $$O(mn)$$ | $$O(n)$$         |

Surprisingly, quasi-Newton methods typically **don't need $$n$$ times more iterations** than Newton, so they're often faster overall.

---

### 17.3 History (12:30–14:40)

**William Davidon** (physicist/mathematician, Argonne National Lab, 1950s) invented quasi-Newton methods because his coordinate-descent computation kept crashing before finishing, so he needed a faster algorithm. Fletcher and Powell built on it (DFP). Davidon's original paper was **rejected** and only published about 30 years later, in the first issue of _SIAM Journal on Optimization_ (1991). He was also a peace activist, among the organizers of the 1971 break-in at an FBI office that exposed illegal surveillance.

---

### 17.4 The template and the secant equation (14:40–24:40)

**Quasi-Newton template:** choose $$x^{(0)}$$ and $$B^{(0)}$$ (e.g. $$I$$). For $$k=1,2,3,\dots$$:

1. Solve $$B^{(k-1)}\Delta x^{(k-1)}=-\nabla f(x^{(k-1)})$$.
2. Update $$x^{(k)}=x^{(k-1)}+t_k\Delta x^{(k-1)}$$.
3. Compute $$B^{(k)}$$ from $$B^{(k-1)}$$.

Methods differ in step 3. The key requirement is the **secant equation**:

$$
\nabla f(x^+)=\nabla f(x)+B^+(x^+-x),\qquad\text{i.e.}\qquad B^+s=y,\quad s=x^+-x,\ \ y=\nabla f(x^+)-\nabla f(x).
$$

**Intuition (1D root finding).** Newton's root-finding method uses the tangent line, $$F(x)\approx F(x_k)+F'(x_k)(x-x_k)$$. If $$F'$$ is unavailable, the **secant method** uses the line through the last two iterates:

$$
F(x)\approx F(x_k)+\frac{F(x_k)-F(x_{k-1})}{x_k-x_{k-1}}(x-x_k).
$$

For optimization, $$F=\nabla f$$ and the slope approximates the Hessian. In $$n$$ dimensions, two points don't determine $$B$$ uniquely; the secant equation is the multivariate generalization.

{% include figure.liquid loading="eager" path="assets/img/convex-optimization/lecture-17/secant.svg" class="img-fluid rounded" zoomable=true %}

<div class="caption">Root finding in 1D: Newton's method (left) uses the tangent line at x_k, while the secant method (right) replaces the unknown derivative by the slope through the last two iterates, the one-dimensional version of the secant equation B⁺s = y.</div>

**Additional desiderata** (the secant equation is $$n$$ equations for $$n^2$$ unknowns): $$B^+$$ should be **symmetric**, **close to $$B$$**, and **positive definite** whenever $$B$$ is (as Hessians of strictly convex functions are).

_Q: how to initialize $$B$$?_ Don't worry much: the identity works. It improves as the method proceeds.

---

### 17.5 Symmetric rank-one (SR1) update (24:40–35:40)

Try $$B^+=B+a\,uu^T$$. The secant equation gives

$$
Bs+a(u^Ts)u=y\iff a(u^Ts)\,u=y-Bs,
$$

so $$u$$ must be a multiple of $$y-Bs$$. Take $$u=y-Bs$$ and $$a(u^Ts)=1$$, i.e. $$a=1/((y-Bs)^Ts)$$:

$$
B^+=B+\frac{(y-Bs)(y-Bs)^T}{(y-Bs)^Ts}.
$$

**Updating the inverse directly.** Solving with $$B^+$$ would still cost $$O(n^3)$$, so maintain $$C=B^{-1}$$ via the **Sherman–Morrison formula**:

$$
(A+uv^T)^{-1}=A^{-1}-\frac{A^{-1}uv^TA^{-1}}{1+v^TA^{-1}u}.
$$

A rank-one update of a matrix is a rank-one update of its inverse:

$$
C^+=C+\frac{(s-Cy)(s-Cy)^T}{(s-Cy)^Ty}.
$$

Now every step (update $$C$$, multiply $$C\nabla f$$, update $$x$$) costs $$O(n^2)$$.

**The flaw:** SR1 **does not preserve positive definiteness**. Even on a strictly convex function, $$B$$ can become indefinite (or singular), and then nothing can be said about convergence. "Nobody uses SR1"; it's instructive.

---

### 17.6 BFGS: a rank-two update (35:40–46:40)

Try $$B^+=B+a\,uu^T+b\,vv^T$$. The secant equation requires

$$
y-Bs=a(u^Ts)\,u+b(v^Ts)\,v.
$$

Choose $$u=y$$, $$v=Bs$$ (other choices give rotated versions of the same thing), with $$a(y^Ts)=1$$ and $$b(s^TBs)=-1$$:

$$
B^+=B-\frac{Bss^TB}{s^TBs}+\frac{yy^T}{y^Ts}.
$$

This is the **Broyden–Fletcher–Goldfarb–Shanno (BFGS)** update. The four found it largely independently: "algorithm names that mean nothing but the people."

**Inverse form via the Woodbury formula** (the rank-$$k$$ generalization of Sherman–Morrison):

$$
(A+UDV)^{-1}=A^{-1}-A^{-1}U(D^{-1}+VA^{-1}U)^{-1}VA^{-1},
$$

where the middle inverse is only $$2\times2$$ here. After some algebra:

$$
C^+=\Big(I-\frac{sy^T}{y^Ts}\Big)C\Big(I-\frac{ys^T}{y^Ts}\Big)+\frac{ss^T}{y^Ts}.
$$

This is the form used in practice, at $$O(n^2)$$ per step.

**BFGS preserves positive definiteness.** If $$C\succ0$$ and $$y^Ts>0$$ (guaranteed by **strict convexity** of $$f$$), then $$C^+\succ0$$. _Proof:_ for any $$x$$,

$$
x^TC^+x=\Big(x-\frac{s^Tx}{y^Ts}y\Big)^TC\Big(x-\frac{s^Tx}{y^Ts}y\Big)+\frac{(s^Tx)^2}{y^Ts}.
$$

Both terms are $$\ge0$$. The second is zero only if $$s^Tx=0$$, and then the first equals $$x^TCx$$, which is zero only if $$x=0$$. ∎ This is why BFGS became **the standard**.

_Q: why use primal–dual interior-point methods instead?_ Different settings. BFGS is for (large) **unconstrained** smooth problems; constrained quasi-Newton (inside interior-point methods) exists but is far less mature. The right comparison is Newton vs. quasi-Newton, where quasi-Newton is often superior.

---

### 17.7 DFP and the Broyden class (46:40–56:50)

**DFP (Davidon–Fletcher–Powell)**, historically first: apply the rank-two construction directly to the **inverse** $$C$$ (swap the roles of $$s$$ and $$y$$):

$$
C^+=C-\frac{Cyy^TC}{y^TCy}+\frac{ss^T}{y^Ts},\qquad
B^+=\Big(I-\frac{ys^T}{y^Ts}\Big)B\Big(I-\frac{sy^T}{y^Ts}\Big)+\frac{yy^T}{y^Ts}.
$$

Same $$O(n^2)$$ cost, same positive-definiteness proof, same convergence theory, but it has "fallen out of favor"; BFGS is the default. (Fletcher appears in both names.)

**Broyden class:** convex combinations interpolating BFGS and DFP,

$$
B^+=(1-\phi)B^+_{\mathrm{BFGS}}+\phi B^+_{\mathrm{DFP}},
$$

which can be written as the BFGS update plus an extra rank-one term scaled by $$\phi$$. A particular $$\phi$$ even recovers **SR1**. In practice everyone uses BFGS.

_Q: intuition for the BFGS/DFP choice?_ Constrain to a rank-two update (on $$B$$ or on $$C$$) that satisfies the secant equation and stays close to the previous matrix. _Q: isn't strict convexity strong?_ Newton itself needs a positive definite Hessian; an approximation to it should too.

---

### 17.8 Superlinear convergence (56:50–1:02:40)

- **Linear** (gradient descent): $$\Vert x^{(k)}-x^\star\Vert\le c\,\Vert x^{(k-1)}-x^\star\Vert$$ with fixed $$c<1$$.
- **Quadratic** (Newton, locally): $$\Vert x^{(k)}-x^\star\Vert\le c\,\Vert x^{(k-1)}-x^\star\Vert^2$$.
- **Superlinear** (BFGS, DFP, Broyden class, under suitable conditions): $$\Vert x^{(k)}-x^\star\Vert\le c_k\Vert x^{(k-1)}-x^\star\Vert$$ with $$c_k\to0$$. Eventually better than any linear rate, without a quadratic guarantee.

(The proof resembles Newton's analysis; not covered.) **Caution:** L-BFGS is _not_ a true quasi-Newton method in this sense: it only has linear convergence.

**Example** (Vandenberghe's notes): $$\min\ c^Tx-\sum_{i=1}^{500}\log(b_i-a_i^Tx)$$ with $$n=100$$. Newton converges in about 12 iterations; BFGS takes roughly 10× more, but each step is $$n^2=10^4$$ versus $$n^3=10^6$$ flops, so BFGS wins on total computation. This pattern is typical for anything remotely large.

{% include figure.liquid loading="eager" path="assets/img/convex-optimization/lecture-17/quasi-newton-convergence.svg" class="img-fluid rounded" zoomable=true %}

<div class="caption">A rerun of this example with backtracking: Newton needs a handful of O(n³) steps, BFGS and L-BFGS (memory 10) need a few dozen much cheaper steps with a curve that bends downward (superlinear-looking), and gradient descent converges only linearly.</div>

---

### 17.9 Implicit BFGS (1:02:40–1:13:50)

If $$n$$ is in the millions, even storing $$C$$ ($$n^2$$ entries) is impossible, whereas gradient descent handles millions of parameters routinely. **Idea:** never form $$C$$. Store all past pairs $$(s_i,y_i)$$ and compute $$C^{(k)}g$$ recursively. From the BFGS inverse update,

$$
C^+g=\Big(I-\frac{sy^T}{y^Ts}\Big)C\Big(I-\frac{ys^T}{y^Ts}\Big)g+\frac{s^Tg}{y^Ts}s,
$$

so a product with $$C^+$$ reduces to a product with $$C$$ plus $$O(n)$$ vector operations. Unrolling to $$C^{(0)}$$ gives the **two-loop recursion**: a backward loop computing $$\alpha_i=s_i^Tq/(y_i^Ts_i)$$ and $$q\leftarrow q-\alpha_iy_i$$, then $$p=C^{(0)}q$$, then a forward loop with $$\beta_i=y_i^Tp/(y_i^Ts_i)$$ and $$p\leftarrow p+(\alpha_i-\beta_i)s_i$$.

|                          | Explicit BFGS | Implicit BFGS           |
| ------------------------ | ------------- | ----------------------- |
| Memory                   | $$O(n^2)$$    | $$O(kn)$$               |
| Time per step            | $$O(n^2)$$    | $$O(kn)$$               |
| Total time to step $$k$$ | $$O(kn^2)$$   | $$O(k^2n)$$ (class Q&A) |

Better only when $$k\ll n$$. In practice people don't use implicit full BFGS (exact convergence often needs more than $$n$$ steps), but it leads to L-BFGS.

---

### 17.10 L-BFGS (1:13:50–1:19:00)

**Limited-memory BFGS:** run the same two-loop recursion but only over the **$$m$$ most recent** pairs $$(s_i,y_i)$$, $$i=k-m,\dots,k-1$$, starting from a simple $$C^{(k-m)}$$ (e.g. the identity, or a scaled identity). Memory $$O(mn)$$, time per step $$O(mn)$$: the same complexity as gradient descent up to the constant $$m$$.

- It is **not** a true quasi-Newton method (no superlinear guarantee) but works very well in practice.
- It is often the **state of the art** for large-scale smooth convex problems such as large-scale logistic regression.

**Stochastic quasi-Newton:** variants of L-BFGS that update curvature every few iterations using mini-batches (e.g. Byrd, Hansen, Nocedal & Singer). They can beat SGD on some problems, but "the jury is still out" on how widely useful they'll be.

---

### 17.11 Lecture 17 takeaways

- Quasi-Newton methods solve $$B\Delta x=-\nabla f(x)$$ with $$B\approx\nabla^2f$$ satisfying the **secant equation** $$B^+s=y$$, ideally symmetric, close to $$B$$, and positive definite.
- **SR1** (rank one) is simple but can lose positive definiteness. **BFGS** (rank two) preserves positive definiteness when $$y^Ts>0$$ and is the standard.
- Maintain the **inverse** directly (Sherman–Morrison / Woodbury): $$C^+=(I-\rho sy^T)C(I-\rho ys^T)+\rho ss^T$$ with $$\rho=1/y^Ts$$, at $$O(n^2)$$ per step.
- **DFP** is the dual (inverse-side) rank-two update; the **Broyden class** interpolates and includes SR1.
- **Superlinear** convergence: often far less total work than Newton.
- **L-BFGS:** the two-loop recursion over the last $$m$$ pairs gives $$O(mn)$$ per step, linear convergence in theory, and excellent practical performance.

**Coming next (Lecture 18):** proximal Newton methods.
