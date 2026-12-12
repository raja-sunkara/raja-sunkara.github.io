---
layout: page
title: "Lecture 8: Proximal Gradient Descent (and Acceleration)"
description: "Composite problems g + h, the proximal mapping, proximal gradient descent and its O(1/k) rate, ISTA for the lasso, matrix completion via matrix soft-thresholding (soft-impute), special cases (projected gradient, proximal point), and an introduction to Nesterov acceleration."
lecture: 8
video: https://www.youtube.com/watch?v=guhAnTqhrOc
slides: https://www.stat.cmu.edu/~ryantibs/convexopt-F18/lectures/prox-grad.pdf
---

[&larr; All lectures]({{ '/convex-optimization/' | relative_url }}) · [Video](https://www.youtube.com/watch?v=guhAnTqhrOc) (~76 min) · [Slides](https://www.stat.cmu.edu/~ryantibs/convexopt-F18/lectures/prox-grad.pdf)

### 8.1 Where we are (3:20–6:40)

A short history of the methods so far: gradient descent (Cauchy, 1847), the subgradient method (1960s), and now **proximal gradient**, which is more modern (often credited to Nesterov in the 1980s, related to the older **proximal point method**).

Recap: the subgradient method minimizes any convex Lipschitz $$f$$ at rate $$O(1/\epsilon^2)$$, and Nesterov's lower bound says no method using only subgradients can do better uniformly over that class. The way forward is to **restrict the problem class**: nonsmooth functions with more structure. Proximal gradient recovers the $$O(1/\epsilon)$$ rate of gradient descent for such problems.

---

### 8.2 Composite functions and the proximal mapping (6:40–15:35)

Consider

$$
f(x)=g(x)+h(x),
$$

- $$g$$ convex and differentiable, $$\operatorname{dom}(g)=\mathbb{R}^n$$;
- $$h$$ convex, not necessarily differentiable, but **"simple."**

The nondifferentiability is isolated in $$h$$.

**Derivation.** Recall gradient descent minimizes a quadratic model of $$f$$ around $$x$$:

$$
x^+=\arg\min_z\ \underbrace{f(x)+\nabla f(x)^T(z-x)+\frac{1}{2t}\Vert z-x\Vert_2^2}_{\tilde f_t(z)}=x-t\nabla f(x).
$$

Now apply the quadratic approximation **to $$g$$ only** and leave $$h$$ alone:

$$
x^+=\arg\min_z\ g(x)+\nabla g(x)^T(z-x)+\frac{1}{2t}\Vert z-x\Vert_2^2+h(z).
$$

Completing the square (dropping terms constant in $$z$$; the cross term $$\frac1t(z-x)^T(t\nabla g(x))$$ matches the linear term) gives

$$
x^+=\arg\min_z\ \frac{1}{2t}\big\Vert z-(x-t\nabla g(x))\big\Vert_2^2+h(z).
$$

Two forces: **stay close to the gradient update for $$g$$** (more strongly for small $$t$$), and **make $$h$$ small**.

**Proximal mapping.** For a convex $$h$$ and $$t>0$$,

$$
\operatorname{prox}_{h,t}(x)=\arg\min_z\ \frac{1}{2t}\Vert x-z\Vert_2^2+h(z).
$$

_Q: Is this well defined?_ Yes. The quadratic term is **strictly** convex and $$h$$ is convex, so the sum is strictly convex and the minimizer is unique. It's a genuine map from $$\mathbb{R}^n$$ to $$\mathbb{R}^n$$.

---

### 8.3 Proximal gradient descent (15:35–20:05)

Choose $$x^{(0)}$$ and repeat

$$
x^{(k)}=\operatorname{prox}_{h,t_k}\big(x^{(k-1)}-t_k\nabla g(x^{(k-1)})\big),\quad k=1,2,3,\dots
$$

That is: a gradient step on $$g$$, then the prox of $$h$$.

**Generalized gradient form.** To make it look like gradient descent, write $$x^{(k)}=x^{(k-1)}-t_kG_{t_k}(x^{(k-1)})$$, with

$$
G_t(x)=\frac{x-\operatorname{prox}_{h,t}(x-t\nabla g(x))}{t},
$$

the **generalized gradient** of $$f$$. There is nothing mysterious about it: $$G_t$$ is defined exactly so the two forms agree. But in convergence proofs it **behaves like a gradient**: the proximal gradient proof is the gradient descent proof with $$\nabla f$$ replaced by $$G_t$$ and a few of its properties.

**Why is this a good idea?** We swapped one problem for a sequence of prox problems, which seems no better, but:

- For many important $$h$$, **$$\operatorname{prox}_{h,t}$$ has a closed form**.
- The prox depends **only on $$h$$, not on $$g$$**. Knowing the prox of $$\Vert\cdot\Vert_1$$, you can solve least squares $$+\ \ell_1$$, logistic $$+\ \ell_1$$, or any smooth convex loss $$+\ \ell_1$$; you only need $$\nabla g$$.
- Iteration counts are honest only if the prox is cheap. If the prox is expensive, an "$$O(1/\epsilon)$$" iteration count hides that cost.

---

### 8.4 Example: ISTA for the lasso (20:05–24:40)

Lasso: $$\min_\beta \frac12\Vert y-X\beta\Vert_2^2+\lambda\Vert\beta\Vert_1$$, with $$g(\beta)=\frac12\Vert y-X\beta\Vert_2^2$$ and $$h(\beta)=\lambda\Vert\beta\Vert_1$$.

**The prox.** Multiplying the objective by $$t$$,

$$
\operatorname{prox}_t(\beta)=\arg\min_z\ \frac12\Vert\beta-z\Vert_2^2+\lambda t\Vert z\Vert_1=S_{\lambda t}(\beta),
$$

the **soft-thresholding** operator at level $$\lambda t$$, derived in Lecture 6 with subgradient optimality:

$$
[S_{\lambda t}(\beta)]_i=\begin{cases}\beta_i-\lambda t & \beta_i>\lambda t\\ 0 & -\lambda t\le\beta_i\le\lambda t\\ \beta_i+\lambda t & \beta_i<-\lambda t\end{cases}
$$

It costs $$O(p)$$ operations.

**The gradient.** $$\nabla g(\beta)=-X^T(y-X\beta)$$.

**The update** (**ISTA**, the _iterative soft-thresholding algorithm_, Beck and Teboulle):

$$
\beta^+=S_{\lambda t}\big(\beta+tX^T(y-X\beta)\big).
$$

Move along the correlations of the features with the residual, then soft-threshold. You can see the **sparsity** of lasso solutions directly from the algorithm: each step sets small coordinates exactly to zero.

**Example.** On the same instance where the subgradient method crawled last time (each method given good step sizes), proximal gradient converges dramatically faster, consistent with $$O(1/\epsilon)$$ vs. $$O(1/\epsilon^2)$$.

{% include figure.liquid loading="eager" path="assets/img/convex-optimization/lecture-08/lasso-convergence.svg" class="img-fluid rounded" zoomable=true %}

<div class="caption">A rerun of the comparison on a random lasso problem (n = 100, p = 500): the subgradient method barely moves, ISTA converges steadily, and accelerated proximal gradient is faster still, with its characteristic non-monotone "Nesterov ripples".</div>

---

### 8.5 Backtracking line search (24:40–29:00)

Backtracking works as for gradient descent, but asks for **sufficient descent on $$g$$ only**, with gradients replaced by generalized gradients. Fix $$0<\beta<1$$ and start each iteration at $$t=t_{\mathrm{init}}$$. While

$$
g\big(x-tG_t(x)\big)>g(x)-t\nabla g(x)^TG_t(x)+\frac t2\Vert G_t(x)\Vert_2^2,
$$

shrink $$t\leftarrow\beta t$$. Then update $$x^+=x-tG_t(x)$$. (With $$G_t=\nabla g$$ this is the old rule with $$\alpha=\frac12$$.)

_Q: shouldn't we check descent on $$h$$ too?_ The generalized gradient already carries information about $$h$$, and descent on $$g$$ along it is all the convergence proof needs. Variants that also check $$h$$ exist.

**Caveat:** each inner backtracking step recomputes the prox, because $$G_t$$ depends on $$t$$. If the prox is expensive, use variants that need only one prox per iteration.

---

### 8.6 Convergence analysis (29:00–30:50)

**Assumptions:** $$g$$ convex and differentiable with $$L$$-Lipschitz gradient; $$h$$ convex with a computable prox.

> **Theorem.** Proximal gradient descent with fixed step $$t\le1/L$$ satisfies
>
> $$f(x^{(k)})-f^\star\ \le\ \frac{\Vert x^{(0)}-x^\star\Vert_2^2}{2tk}.$$
>
> With backtracking, the same holds with $$t$$ replaced by $$\beta/L$$.

This is **identical** to the gradient descent result, down to the constants: rate $$O(1/k)$$, or $$O(1/\epsilon)$$ iterations. The proof mirrors gradient descent with $$G_t$$ in place of $$\nabla f$$. Again, it is only a good result when the prox is affordable.

---

### 8.7 Example: matrix completion and soft-impute (30:50–59:40)

**Problem.** A matrix $$Y\in\mathbb{R}^{m\times n}$$ is observed only on entries $$(i,j)\in\Omega$$. The motivating case is the **Netflix prize**: users × movies ratings, with a tiny fraction (well under 1%) observed. Assume a **low-rank** (latent factor) structure and solve

$$
\min_B\ \frac12\sum_{(i,j)\in\Omega}(Y_{ij}-B_{ij})^2+\lambda\Vert B\Vert_{\mathrm{tr}},
$$

where $$\Vert B\Vert_{\mathrm{tr}}=\sum_i\sigma_i(B)$$ is the **trace (nuclear) norm**, a convex surrogate for rank. For a diagonal $$B$$, rank is the $$\ell_0$$ norm of the diagonal and the trace norm its $$\ell_1$$ norm, so this lifts the $$\ell_0\to\ell_1$$ idea to matrices.

**Notation.** Let $$P_\Omega$$ keep the observed entries and zero out the rest, and $$P_\Omega^\perp$$ do the opposite. Then

$$
g(B)=\frac12\Vert P_\Omega(Y)-P_\Omega(B)\Vert_F^2,\qquad h(B)=\lambda\Vert B\Vert_{\mathrm{tr}}.
$$

$$g$$ is a convex quadratic; $$h$$ is a norm (convex, nonsmooth).

**Gradient:** $$\nabla g(B)=-\big(P_\Omega(Y)-P_\Omega(B)\big)$$. Elementwise, $$\partial g/\partial B_{ij}=B_{ij}-Y_{ij}$$ for $$(i,j)\in\Omega$$ and $$0$$ otherwise.

**Prox: matrix soft-thresholding.**

$$
\operatorname{prox}_t(B)=\arg\min_Z\ \frac{1}{2t}\Vert B-Z\Vert_F^2+\lambda\Vert Z\Vert_{\mathrm{tr}}=S_{\lambda t}(B).
$$

If $$B=U\Sigma V^T$$ is an SVD, then $$S_{\lambda t}(B)=U\Sigma_{\lambda t}V^T$$, where $$\Sigma_{\lambda t}$$ has diagonal entries $$\max\{\Sigma_{ii}-\lambda t,0\}$$. Move every singular value toward zero by $$\lambda t$$, stopping at zero.

**Proof sketch via subgradient optimality.** Any prox is computed by setting a subgradient of the prox objective to zero (the solution is unique by strict convexity). Multiplying by $$t$$, we need

$$
0\in Z-B+\lambda t\,\partial\Vert Z\Vert_{\mathrm{tr}}.
$$

The key (hard) fact is the trace-norm subdifferential: for $$Z=U\Sigma V^T$$ (compact SVD),

$$
\partial\Vert Z\Vert_{\mathrm{tr}}=\{UV^T+W:\ \Vert W\Vert_{\mathrm{op}}\le1,\ U^TW=0,\ WV=0\}.
$$

(Showing these are subgradients is easy from the definition; showing they're _all_ of them is harder.) Plug in $$Z=S_{\lambda t}(B)$$ and write $$B-Z=\lambda t\,\Gamma$$. Using the SVD of $$B$$, $$\Gamma=U\frac{\Sigma-\Sigma_{\lambda t}}{\lambda t}V^T$$. The diagonal matrix $$(\Sigma-\Sigma_{\lambda t})/(\lambda t)$$ equals **1** for singular values above $$\lambda t$$ (since $$\sigma-(\sigma-\lambda t)=\lambda t$$) and $$\sigma/(\lambda t)<1$$ below. Splitting off the surviving singular vectors gives $$\Gamma=U_kV_k^T+W$$, with $$W$$ built from the remaining singular vectors: operator norm at most 1 and orthogonal to $$U_k,V_k$$. So $$\Gamma\in\partial\Vert Z\Vert_{\mathrm{tr}}$$ and optimality holds. (In lecture Ryan briefly swapped the roles of $$B$$ and $$Z$$, which flips signs; the version here is the correct one.)

**The algorithm.** $$\nabla g$$ is Lipschitz with $$L=1$$, since $$\nabla g(B)-\nabla g(B')=P_\Omega(B-B')$$ and $$P_\Omega$$ only zeros out entries. So take $$t=1$$:

$$
B^+=S_\lambda\big(P_\Omega(Y)+P_\Omega^\perp(B)\big).
$$

**Interpretation (soft-impute, Mazumder, Hastie & Tibshirani):** fill in the unobserved entries with the current guesses, keep the observed entries of $$Y$$, then **reduce rank** by matrix soft-thresholding (shrink the singular values, zero out the small ones). An SVD per iteration is normally expensive, but here the matrix is **sparse + low-rank** (observed entries are sparse, $$B$$ is kept low rank), and specialized numerical linear algebra computes such SVDs efficiently. At its time this was among the most efficient large-scale matrix completion algorithms.

---

### 8.8 Special cases: why "generalized gradient descent" (59:40–1:07:20)

Proximal gradient is also called **composite gradient descent** (Nesterov's papers) or **generalized gradient descent**, because the analysis covers several algorithms at once:

| $$h$$            | $$g$$   | algorithm                                            |
| ---------------- | ------- | ---------------------------------------------------- |
| $$h=0$$          | smooth  | gradient descent (prox is the identity)              |
| $$h=I_C$$        | smooth  | **projected gradient descent**                       |
| any convex $$h$$ | $$g=0$$ | **proximal minimization** (proximal point algorithm) |

All inherit the $$O(1/\epsilon)$$ rate.

**Projected gradient descent.** $$\min_{x\in C}g(x)$$ is $$\min_x g(x)+I_C(x)$$, and

$$
\operatorname{prox}_{I_C,t}(x)=\arg\min_{z\in C}\Vert x-z\Vert_2^2=P_C(x),
$$

the Euclidean projection ($$t$$ doesn't matter). The update $$x^+=P_C(x-t\nabla g(x))$$ is a gradient step followed by projecting back onto $$C$$, and it converges at the same rate with no new analysis needed.

{% include figure.liquid loading="eager" path="assets/img/convex-optimization/lecture-08/projected-gradient.svg" class="img-fluid rounded" zoomable=true %}

<div class="caption">Projected gradient descent on a quadratic constrained to the unit disk: each gradient step (red) leaves the disk and is projected back (green), and the iterates settle at the boundary point closest, in the objective's geometry, to the unconstrained minimizer.</div>

**The prox generalizes projection.** Prox with an indicator is projection; with a general convex $$h$$ it's an "$$h$$-tailored projection" that keeps key properties of projections. In particular it is **nonexpansive**:

$$
\Vert\operatorname{prox}_{h,t}(x)-\operatorname{prox}_{h,t}(y)\Vert_2\le\Vert x-y\Vert_2.
$$

**Proximal minimization.** With $$g=0$$ the update is $$x^+=\operatorname{prox}_{h,t}(x)$$, minimizing any convex $$h$$ at $$O(1/\epsilon)$$, better than the subgradient method. But it's rarely usable: you'd need the prox of the **entire** criterion. (It goes back to Rockafellar.)

**Inexact prox.** If the prox has no closed form, you can approximate it with an inner solver (the inner problem has a simple quadratic part). If the errors $$e_k=\Vert\widetilde{\operatorname{prox}}(x)-\operatorname{prox}(x)\Vert$$ decay fast enough with $$k$$, the original convergence rates are retained (Schmidt, Le Roux & Bach). Rule of thumb: early iterations tolerate crude prox approximations; near convergence you need accurate ones.

---

### 8.9 Acceleration (1:09:40–1:16:30)

Nesterov showed how to **accelerate** to $$O(1/\sqrt\epsilon)$$, in four landmark papers (1983, 1988, 2005, 2007) covering smooth and composite settings with _different_ acceleration schemes. Ryan presents the simplest: the extension of the 1983 method to $$g+h$$ (Beck and Teboulle, **FISTA**).

**Accelerated proximal gradient.** Choose $$x^{(0)}=x^{(-1)}\in\mathbb{R}^n$$. For $$k=1,2,3,\dots$$:

$$
v=x^{(k-1)}+\frac{k-2}{k+1}\big(x^{(k-1)}-x^{(k-2)}\big),\qquad
x^{(k)}=\operatorname{prox}_{h,t_k}\big(v-t_k\nabla g(v)\big).
$$

- **Momentum:** first move from $$x^{(k-1)}$$ to $$v$$ along the direction of the last step, $$x^{(k-1)}-x^{(k-2)}$$, then take a proximal gradient step **from $$v$$**. Setting $$v=x^{(k-1)}$$ recovers plain proximal gradient.
- The **momentum weights** $$(k-2)/(k+1)$$ are 0 at the first steps, then increase toward 1. Intuition: near optimality generalized gradients shrink, so steps would stall; growing momentum keeps you moving.
- With $$h=0$$ this is **accelerated gradient descent**: add momentum before the gradient step.

**Example (lasso again):** subgradient method $$O(1/\epsilon^2)$$, ISTA $$O(1/\epsilon)$$, accelerated $$O(1/\sqrt\epsilon)$$, and the accelerated curve is much faster (see the figure in §8.4). But **it is not a descent method**: the criterion shows small bumps, fondly called **"Nesterov ripples."** Details and the convergence theorem continue next lecture.

---

### 8.10 Lecture 8 takeaways

- For $$f=g+h$$ ($$g$$ smooth, $$h$$ simple), linearize $$g$$, keep $$h$$, and add a proximity term: $$x^+=\operatorname{prox}_{h,t}(x-t\nabla g(x))$$.
- $$\operatorname{prox}_{h,t}(x)=\arg\min_z\frac{1}{2t}\Vert x-z\Vert_2^2+h(z)$$ is unique, depends only on $$h$$, and generalizes projection (nonexpansive).
- **Same rate as gradient descent**: $$O(1/k)$$ with $$t\le1/L$$ or backtracking (descent on $$g$$ along the generalized gradient). Only meaningful when the prox is cheap.
- **ISTA:** soft-threshold the gradient step, which visibly produces sparse lasso solutions.
- **Soft-impute:** fill in missing entries, then matrix soft-threshold (shrink singular values), using $$\partial\Vert Z\Vert_{\mathrm{tr}}=\{UV^T+W\}$$.
- Special cases: gradient descent ($$h=0$$), **projected gradient** ($$h=I_C$$), proximal point ($$g=0$$). An inexact prox is fine if the errors decay.
- **Acceleration** (momentum weight $$(k-2)/(k+1)$$) reaches $$O(1/\sqrt\epsilon)$$ but is not monotone.

**Coming next (Lecture 9):** acceleration in detail, then stochastic gradient descent.
