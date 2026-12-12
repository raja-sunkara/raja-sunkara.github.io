---
layout: page
title: "Lecture 18: Proximal Newton Method"
description: "Guest lecture (Zico Kolter): the landscape of first- and second-order methods, proximal Newton via scaled proximal maps, backtracking without extra prox calls, local quadratic convergence with proof sketch, inexact inner solves, proximal quasi-Newton, and why naive projected Newton fails (and the bound-constrained projected Newton method that works)."
lecture: 18
video: https://www.youtube.com/watch?v=wE61PqywWkw
slides: https://www.stat.cmu.edu/~ryantibs/convexopt-F18/lectures/prox-newton.pdf
---

[&larr; All lectures]({{ '/convex-optimization/' | relative_url }}) · [Video](https://www.youtube.com/watch?v=wE61PqywWkw) (~74 min) · [Slides](https://www.stat.cmu.edu/~ryantibs/convexopt-F18/lectures/prox-newton.pdf)

_Guest lecturer: Zico Kolter._

### 18.1 Recap and the landscape (0:00–7:00)

Quasi-Newton recap: replace $$(\nabla^2f)^{-1}$$ by an approximation $$C$$ (or $$\nabla^2f$$ by $$B$$), updated cheaply: SR1 (rank one), BFGS (rank two on $$B$$), DFP (rank two on $$C$$), L-BFGS (limited memory). Everything today extends to quasi-Newton variants.

The landscape of methods:

| Problem class                                    | First-order               | Second-order                     |
| ------------------------------------------------ | ------------------------- | -------------------------------- |
| Unconstrained smooth                             | gradient descent          | Newton (quasi-Newton in between) |
| Nonsmooth but **simple** (cheap prox/projection) | proximal gradient         | **proximal Newton (today)**      |
| General constrained / nonsmooth                  | subgradient method (slow) | interior-point methods           |

Typical target: a general smooth loss plus an $$\ell_1$$ penalty, exploiting structure like the prox.

---

### 18.2 From proximal gradient to proximal Newton (7:00–15:00)

Problem: $$\min_xg(x)+h(x)$$, with $$g$$ convex and smooth (twice differentiable) and $$h$$ convex, simple, nonsmooth (e.g. $$\Vert\cdot\Vert_1$$).

**Proximal gradient:** $$x^{(k)}=\operatorname{prox}_{t_k}\big(x^{(k-1)}-t_k\nabla g(x^{(k-1)})\big)$$, with $$\operatorname{prox}_t(x)=\arg\min_z\frac1{2t}\Vert x-z\Vert_2^2+h(z)$$. It inherits gradient descent's properties _if_ the prox is cheap (e.g. soft-thresholding for $$\ell_1$$). Equivalently, it minimizes a quadratic model of $$g$$ with **identity curvature** $$\frac1tI$$:

$$
v^{(k)}=\arg\min_v\ \nabla g(x^{(k-1)})^Tv+\frac{1}{2t}\Vert v\Vert_2^2+h(x^{(k-1)}+v).
$$

That model ignores the true geometry. **Proximal Newton** uses the true Hessian $$H^{(k-1)}=\nabla^2g(x^{(k-1)})$$ of the **smooth part**:

$$
v^{(k)}=\arg\min_v\ \nabla g(x^{(k-1)})^Tv+\frac12v^TH^{(k-1)}v+h(x^{(k-1)}+v),\qquad x^{(k)}=x^{(k-1)}+t_kv^{(k)}.
$$

**Scaled proximal map.** With $$\Vert x\Vert_H^2=x^THx$$,

$$
\operatorname{prox}_H(x)=\arg\min_z\ \frac12\Vert x-z\Vert_H^2+h(z),
$$

which reduces to the usual prox when $$H=\frac1tI$$. Then proximal Newton reads

$$
z^{(k)}=\operatorname{prox}_{H^{(k-1)}}\Big(x^{(k-1)}-(H^{(k-1)})^{-1}\nabla g(x^{(k-1)})\Big),\qquad x^{(k)}=x^{(k-1)}+t_k\big(z^{(k)}-x^{(k-1)}\big),
$$

a scaled prox of the Newton step.

**The catch:** proximal Newton inherits Newton's **quadratic convergence**, but the scaled prox **rarely has a closed form**. Its difficulty depends on $$H$$: if $$H$$ is diagonal it's as easy as the ordinary prox, and if dense it's hard. The method can be state of the art, but only with a **good inner solver**.

---

### 18.3 Backtracking without extra prox evaluations (20:45–30:00)

For proximal gradient, each backtracking step re-evaluates the prox: fine when the prox is cheap. Here the scaled prox is expensive, so compute it **once per outer iteration**: let $$v=z^{(k)}-x^{(k-1)}$$, start at $$t=1$$, and while

$$
f(x+tv)>f(x)+\alpha t\,\nabla g(x)^Tv+\alpha\big(h(x+tv)-h(x)\big),
$$

shrink $$t\leftarrow\beta t$$. Only $$f=g+h$$ is re-evaluated, never the prox.

_Q: why does this work?_ It's a sufficient-decrease test on the composite function along a fixed, generalized-gradient-like direction; the extra $$\alpha$$-weighted $$h$$ term is what allows skipping the prox. _Q: do we still compute the prox?_ Yes, once at the start of each iteration, not inside the loop. (For proximal gradient, this variant is no more efficient since prox and function evaluations cost about the same.)

**Summary:** proximal gradient iteratively minimizes $$\Vert b-x\Vert_2^2+h(x)$$ (often closed form, cheap iterations, gradient-descent rates). Proximal Newton minimizes $$b^Tx+x^TAx+h(x)$$ (almost never closed form, expensive iterations, Newton rates). In practice it shines when the inner problem is **efficiently solvable**. For $$\ell_1$$, "quadratic plus $$\ell_1$$" is solved very fast by **coordinate descent** (a later lecture): coordinate updates on a quadratic need no repeated gradient or Hessian evaluations of the original loss.

---

### 18.4 Convergence analysis (30:00–48:45)

**Assumptions:** $$mI\preceq\nabla^2g\preceq LI$$ (strong convexity and Lipschitz gradient), $$\nabla^2g$$ is $$M$$-Lipschitz, and (for now) the scaled prox is computed **exactly**.

> **Theorem.** Proximal Newton with backtracking converges globally, and eventually (for $$k$$ large) **quadratically**:
>
> $$\Vert x^{(k)}-x^\star\Vert_2\le\frac{M}{2m}\Vert x^{(k-1)}-x^\star\Vert_2^2.$$

That's $$O(\log\log(1/\epsilon))$$ iterations, "like 6."

**Proof structure (as for Newton):**

**Step 1: Backtracking terminates.** The exit condition holds for any $$t\le\min\{1,\frac{2m}{L}(1-\alpha)\}$$, giving a fixed decrease per step and global (linear) convergence.

**Step 2: Eventually $$t=1$$.** Close enough to $$x^\star$$, backtracking accepts the full step (as for Newton, using the Lipschitz Hessian).

**Step 3: Local quadratic convergence with $$t=1$$.** With $$H=\nabla^2g(x)$$ and using that $$x^\star$$ is a fixed point, $$x^\star=\operatorname{prox}_H(x^\star-H^{-1}\nabla g(x^\star))$$:

$$
\begin{aligned}
\Vert x^+-x^\star\Vert_2&\le\frac{1}{\sqrt m}\Vert x^+-x^\star\Vert_H\\
&=\frac1{\sqrt m}\Big\Vert\operatorname{prox}_H\big(x-H^{-1}\nabla g(x)\big)-\operatorname{prox}_H\big(x^\star-H^{-1}\nabla g(x^\star)\big)\Big\Vert_H\\
&\le\frac{1}{\sqrt m}\Big\Vert x-H^{-1}\nabla g(x)-x^\star+H^{-1}\nabla g(x^\star)\Big\Vert_H\\
&\le\frac1m\Big\Vert\nabla g(x^\star)-\nabla g(x)-\nabla^2g(x)(x^\star-x)\Big\Vert_2\\
&\le\frac{M}{2m}\Vert x-x^\star\Vert_2^2.
\end{aligned}
$$

- Line 1: $$H\succeq mI$$.
- Line 3: the scaled prox is **nonexpansive in the $$H$$-norm** (like projections: projecting two points onto a convex set can only bring them closer).
- Line 4: $$\Vert w\Vert_H\le\frac1{\sqrt m}\Vert Hw\Vert_2$$, applied to move $$H$$ inside. (Student Q about this step: apply the eigenvalue bound twice to turn $$1/\sqrt m$$ into $$1/m$$ and pull $$H$$ in front.)
- Line 5: a Taylor expansion of $$\nabla g$$ around $$x$$; the remainder is bounded via the $$M$$-Lipschitz Hessian.

_Q: does $$H$$ need to be positive definite?_ Yes, and more: strong convexity (minimum eigenvalue $$m$$). Self-concordance-based analyses relax this. _Q: isn't $$M/(2m)$$ possibly bigger than 1?_ Yes, but quadratic convergence only needs the error to be small enough. Squaring wins eventually.

---

### 18.5 Practice: when is proximal Newton state of the art? (48:45–53:10)

Mostly **$$\ell_1$$-regularized problems with non-quadratic losses** and sufficiently sparse solutions. Examples:

- **glmnet** (sparse GLMs): the inner problems are solved by coordinate descent.
- **QUIC** (graphical lasso): proximal Newton with clever caching/factorization of Hessian pieces, plus coordinate descent inside.

"Notice the pattern: the state of the art uses coordinate descent in the inner loop." Coordinate descent on the original non-quadratic problem would be slower, since it must recompute gradients and Hessians at each update.

**Example:** sparse logistic regression. Proximal Newton needs **far fewer function evaluations** than FISTA or SpaRSA. The wall-clock advantage is smaller (time goes into the inner solves) but still real. The QUIC paper shows cases where proximal Newton looks like a vertical line next to the competitors.

{% include figure.liquid loading="eager" path="assets/img/convex-optimization/lecture-18/prox-newton-convergence.svg" class="img-fluid rounded" zoomable=true %}

<div class="caption">ℓ1-regularized logistic regression with an ill-conditioned design: proximal Newton, with its scaled prox solved by coordinate descent, converges in a handful of outer iterations, while ISTA and FISTA need hundreds to thousands (note the log-scaled iteration axis).</div>

---

### 18.6 Inexact inner solves and proximal quasi-Newton (53:10–59:30)

The scaled prox is solved iteratively, so solve it **loosely early on and tightly near the end**. An adaptive stopping rule, analogous to inexact Newton: stop the inner solve once

$$
\Vert\nabla\hat f_{k-1}(x^{(k)})\Vert_2\le\eta_k\Vert\nabla g(x^{(k-1)})\Vert_2
$$

(with generalized gradients in the nonsmooth case), where $$\eta_k\to0$$ according to a specific rule (Lee, Sun & Saunders). It retains **superlinear** convergence.

- **Experiments:** "adaptive" matches "exact" in iteration counts but takes far less time. A **fixed cap** (e.g. 10 coordinate-descent sweeps) **loses quadratic convergence**, degrading to linear.

**Proximal quasi-Newton:** use $$H\approx\nabla^2g$$ (e.g. BFGS / L-BFGS-type). This avoids computing the Hessian and, if $$H$$ is **structured** (diagonal, block diagonal, low rank), makes the scaled prox much easier. It can even help with ill-conditioning.

---

### 18.7 Projected Newton: why the naive version fails (59:30–1:04:00)

Everyone tries this: projected gradient works, so take a **Newton step, then project** onto $$C$$. **It doesn't work.** Minimizing a quadratic subject to a constraint, the Newton step jumps to the unconstrained minimizer, and projecting that is generally not the constrained solution.

**Why, via the prox view.** With $$h=I_C$$:

- Proximal gradient: $$\operatorname{prox}_t(x)=\arg\min_{z\in C}\Vert x-z\Vert_2^2$$ is the **Euclidean projection**, so projected gradient is legitimate.
- Proximal Newton:

$$
z^{(k)}=\arg\min_{z\in C}\ \nabla g(x)^T(z-x)+\frac12(z-x)^TH(z-x),
$$

a projection in the **$$H$$-norm**: minimizing a quadratic over $$C$$, a hard problem in itself. A Euclidean projection of the Newton point is not this.

{% include figure.liquid loading="eager" path="assets/img/convex-optimization/lecture-18/naive-projected-newton.svg" class="img-fluid rounded" zoomable=true %}

<div class="caption">Minimizing a correlated quadratic over the unit box: the Newton step jumps to the unconstrained minimizer (star), whose Euclidean projection (red X) is not optimal; the true solution (green) is the projection in the Hessian norm, which is what proximal Newton prescribes.</div>

---

### 18.8 Projected Newton for bound constraints (1:04:00–1:14:47)

Googling "projected Newton" leads to Bertsekas's method, which applies to cases where the scaled projection _is_ tractable, most notably **box constraints**:

$$
\min_x\ g(x)\quad\text{s.t.}\quad\ell\le x\le u.
$$

**Active-set idea.** At iteration $$k$$, with a small $$\epsilon$$ (e.g. $$10^{-8}$$), the **binding set** is

$$
B_{k-1}=\Big\{i:\ x_i\le\ell_i+\epsilon\ \text{and}\ \nabla_ig(x)>0\Big\}\cup\Big\{i:\ x_i\ge u_i-\epsilon\ \text{and}\ \nabla_ig(x)<0\Big\}:
$$

variables at a bound where the negative gradient pushes further into the bound. These are held fixed. The rest form the **free set** $$F_{k-1}=\{1,\dots,n\}\setminus B_{k-1}$$. (At a lower bound with negative gradient, moving off the bound makes progress, so the variable stays free.)

**Update:** with $$S=\big[(\nabla^2g(x))_{F,F}\big]^{-1}$$, the inverse of the free-variable block of the Hessian,

$$
x^{(k)}=P_{[\ell,u]}\Big(x^{(k-1)}-t_k\begin{bmatrix}S\,\nabla_Fg(x^{(k-1)})\\ \nabla_Bg(x^{(k-1)})\end{bmatrix}\Big),
$$

i.e. a Newton step in the free variables, then clipping to the box (binding variables are pushed straight back to their bounds). Sets can change between iterations. Bertsekas proves **superlinear** convergence.

**Why it matters:** many problems are, or have duals that are, **box constrained**: nonnegative least squares, and the duals of many $$\ell_1$$-type problems: e.g. the **fused lasso** dual, $$\min_u\Vert y-D^Tu\Vert_2^2$$ s.t. $$\Vert u\Vert_\infty\le\lambda$$, is box constrained. Solving the dual with projected (quasi-)Newton and recovering the primal is among the fastest known approaches, e.g. for the fused lasso. Example: image deblurring/denoising with **projected quasi-Newton** using L-BFGS-type updates (PQN-LBFGS, "lots of new acronyms") outperforms plain L-BFGS variants.

---

### 18.9 Lecture 18 takeaways

- **Proximal Newton:** minimize $$\nabla g^Tv+\frac12v^T\nabla^2g\,v+h(x+v)$$, i.e. a **scaled prox** of the Newton step, then a damped update.
- **Local quadratic convergence** (under strong convexity and a Lipschitz Hessian) via $$H$$-norm nonexpansiveness of the scaled prox and a Taylor bound.
- The scaled prox rarely has a closed form. It is practical when the inner problem is fast, notably **$$\ell_1$$ + quadratic via coordinate descent** (glmnet, QUIC).
- Backtracking re-evaluates only $$f$$, not the prox. **Inexact inner solves** with adaptive tolerances keep superlinear rates; fixed caps lose them.
- Proximal quasi-Newton with structured $$H$$ makes inner problems easier.
- **Naive "Newton + Euclidean projection" is wrong**; the correct projection is in the Hessian norm. For **box constraints**, Bertsekas's **projected Newton** (binding vs. free variables) works, and it powers fast dual solvers.

**Coming next (Lecture 19):** a numerical linear algebra primer.
