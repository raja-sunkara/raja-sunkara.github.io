---
layout: page
title: "Lecture 22: Alternating Direction Method of Multipliers (ADMM)"
description: "ADMM recap, convergence and rates, connection to proximal operators (Douglas–Rachford), ADMM for the lasso, group lasso, sparse PCA via the Fantope, sparse-plus-low-rank decomposition, practicalities (choice of rho), consensus ADMM, and how the choice of splitting changes convergence (2D fused lasso)."
lecture: 22
video: https://www.youtube.com/watch?v=mA6j0-Dkdp8
slides: https://www.stat.cmu.edu/~ryantibs/convexopt-F18/lectures/admm.pdf
---

[&larr; All lectures]({{ '/convex-optimization/' | relative_url }}) · [Video](https://www.youtube.com/watch?v=mA6j0-Dkdp8) (~73 min) · [Slides](https://www.stat.cmu.edu/~ryantibs/convexopt-F18/lectures/admm.pdf)

### 22.1 Recap: from dual ascent to ADMM (3:10–10:00)

For $$\min f(x)$$ s.t. $$Ax=b$$ (with $$f$$ strictly convex, so $$f^*$$ is differentiable), **dual gradient ascent** computes $$x^{(k)}\in\arg\min_xf(x)+(u^{(k-1)})^TAx$$, then $$u^{(k)}=u^{(k-1)}+t_k(Ax^{(k)}-b)$$.

- **Good:** decomposes when $$f$$ does (parallel).
- **Bad:** primal convergence needs strong conditions, often unmet in practice.

The **augmented Lagrangian** (add $$\frac\rho2\Vert Ax-b\Vert_2^2$$, zero on the feasible set) improves convergence but breaks decomposability.

**ADMM** for $$\min f(x)+g(z)$$ s.t. $$Ax+Bz=c$$ splits the joint minimization in two:

$$
\begin{aligned}
x^{(k)}&=\arg\min_x\ L_\rho(x,z^{(k-1)},u^{(k-1)}),\\
z^{(k)}&=\arg\min_z\ L_\rho(x^{(k)},z,u^{(k-1)}),\quad\text{(most recent }x\text{, as in coordinate descent)}\\
u^{(k)}&=u^{(k-1)}+\rho\big(Ax^{(k)}+Bz^{(k)}-c\big).
\end{aligned}
$$

The step $$\rho$$ makes each iterate satisfy original-problem stationarity, so primal feasibility in the limit gives KKT.

---

### 22.2 Convergence and rates (10:00–16:40)

Under mild conditions (just strong duality for the ADMM-form problem, with $$f$$, $$g$$ closed convex), the residual goes to 0, the criterion converges to $$f^\star$$, and the **dual iterates converge** to a dual solution (see the Boyd et al. monograph for an approachable proof).

**Rates:** still active research; ADMM behaves like a **first-order method**. Details matter in the dependence on conditioning: gradient descent needs $$O(\kappa\log(1/\epsilon))$$ iterations, while CG and accelerated gradient need $$O(\sqrt\kappa\log(1/\epsilon))$$, and coordinate descent seems to behave similarly (not fully established). **Nishihara et al.** compute ADMM's contraction factors **by solving a small SDP**: a creative analysis that suggests well-parameterized ADMM can beat plain first-order methods.

_Q: per-iteration cost?_ Where proximal gradient applies (e.g. the lasso), ADMM iterations cost about the same. In other formulations ADMM iterations are more expensive, the price of its flexibility (solving problems with no simple prox).
_Q: does the $$x$$-then-$$z$$ order matter?_ Swapping gives a different algorithm with the same guarantees and usually similar behavior. What really matters is the **parameterization** (§22.10).

**Scaled form** ($$w=u/\rho$$; a slide typo had $$x$$ for $$z$$):

$$
\begin{aligned}
x^{(k)}&=\arg\min_x\ f(x)+\frac\rho2\Vert Ax+Bz^{(k-1)}-c+w^{(k-1)}\Vert_2^2,\\
z^{(k)}&=\arg\min_z\ g(z)+\frac\rho2\Vert Ax^{(k)}+Bz-c+w^{(k-1)}\Vert_2^2,\\
w^{(k)}&=w^{(k-1)}+Ax^{(k)}+Bz^{(k)}-c.
\end{aligned}
$$

---

### 22.3 Connection to proximal operators: Douglas–Rachford (18:50–23:20)

For $$\min_xf(x)+g(x)$$, rewrite as $$\min f(x)+g(z)$$ s.t. $$x=z$$. Dividing by $$\rho$$, the updates are proxes:

$$
x^{(k)}=\operatorname{prox}_{f,1/\rho}\big(z^{(k-1)}-w^{(k-1)}\big),\qquad z^{(k)}=\operatorname{prox}_{g,1/\rho}\big(x^{(k)}+w^{(k-1)}\big),\qquad w^{(k)}=w^{(k-1)}+x^{(k)}-z^{(k)}.
$$

This is **Douglas–Rachford splitting** (1950s), the natural proximal algorithm when **neither** $$f$$ nor $$g$$ is smooth: alternate their proxes. (If one were smooth, you'd use proximal gradient.) Advanced fact: ADMM on the primal is equivalent to Douglas–Rachford on the dual in general. Rule of thumb: a block whose constraint matrix is the identity gets a **prox** update; a non-identity matrix gives a **scaled prox**.

---

### 22.4 Example: the lasso (23:20–34:40)

Rewrite $$\min_\beta\frac12\Vert y-X\beta\Vert_2^2+\lambda\Vert\beta\Vert_1$$ as

$$
\min_{\beta,\alpha}\ \frac12\Vert y-X\beta\Vert_2^2+\lambda\Vert\alpha\Vert_1\quad\text{s.t.}\quad\beta-\alpha=0.
$$

Augmented Lagrangian (scaled): $$\frac12\Vert y-X\beta\Vert_2^2+\lambda\Vert\alpha\Vert_1+\frac\rho2\Vert\beta-\alpha+w\Vert_2^2$$. Updates:

$$
\begin{aligned}
\beta^{(k)}&=(X^TX+\rho I)^{-1}\big(X^Ty+\rho(\alpha^{(k-1)}-w^{(k-1)})\big),\\
\alpha^{(k)}&=S_{\lambda/\rho}\big(\beta^{(k)}+w^{(k-1)}\big),\\
w^{(k)}&=w^{(k-1)}+\beta^{(k)}-\alpha^{(k)}.
\end{aligned}
$$

- The $$\beta$$ step is a quadratic; $$X^TX+\rho I$$ is **always invertible** for $$\rho>0$$, even when $$p>n$$.
- It is the **same matrix every iteration**, so factor it once (Cholesky/QR, $$O(p^3)$$), then each solve is $$O(p^2)$$, cheaper still if $$X$$ is sparse or structured.
- The $$\alpha$$ step is the prox of $$\ell_1$$: soft-thresholding.
- _Class Q: what does this look like?_ **Ridge regression followed by soft-thresholding** (offset by the dual variables): a natural heuristic for sparsity, here made exact.

**Comparison** (100 random lassos, $$n=200$$, $$p=50$$; all methods $$O(np)$$ per iteration): coordinate descent is best; ADMM is no better than proximal gradient, and strongly depends on $$\rho$$ ($$\rho=50,100,200$$ shown; larger approaches proximal gradient, then degrades again). ADMM's selling points are **breadth** and **parallelism**, not raw lasso speed.

{% include figure.liquid loading="eager" path="assets/img/convex-optimization/lecture-22/admm-lasso.svg" class="img-fluid rounded" zoomable=true %}

<div class="caption">A rerun of the lasso comparison: coordinate descent wins easily, and ADMM's speed swings widely with ρ, from slow (ρ = 10 or 1000) to roughly proximal-gradient speed for a good ρ.</div>

_Q: can $$\rho$$ vary?_ Not provably convergent in general (theory assumes fixed $$\rho$$), but useful in practice (§22.5).

---

### 22.5 Practicalities (34:40–37:55)

- Like first-order methods: **moderately accurate solutions quickly, high accuracy slowly.** For high accuracy, switch to a second-order method.
- **$$\rho$$ matters a lot.** Large $$\rho$$ emphasizes **primal feasibility**; small $$\rho$$ emphasizes **dual feasibility** (stationarity for the original problem). **Boyd's heuristic:** monitor the primal residual $$\Vert Ax+Bz-c\Vert_2$$ and dual residual. If the primal residual is much larger, increase $$\rho$$ (e.g. ×2); if the dual residual is much larger, decrease it. There's no convergence guarantee, so a practical compromise is to vary $$\rho$$ for, say, 1000 iterations, then fix it.
- **Many ways to put a problem in ADMM form**, giving different algorithms with different speeds.

---

### 22.6 Example: group lasso (37:55–42:15)

With a partition of features into groups $$g=1,\dots,G$$:

$$
\min_\beta\ \frac12\Vert y-X\beta\Vert_2^2+\lambda\sum_{g=1}^Gc_g\Vert\beta_g\Vert_2,
$$

which zeros out **whole groups** (singleton groups give the lasso; $$\ell_\infty$$ could replace $$\ell_2$$). ADMM, with $$\alpha$$ replacing $$\beta$$ in the penalty: the $$\beta$$ update is identical to the lasso's, and the $$\alpha$$ update is **group soft-thresholding** (the prox of $$\ell_2$$):

$$
\alpha_g=R_{c_g\lambda/\rho}\big(\beta_g+w_g\big),\qquad R_t(x)=\Big(1-\frac{t}{\Vert x\Vert_2}\Big)_+x,
$$

which sets a group entirely to zero or shrinks it. **Overlapping groups** (e.g. hierarchical structures) are hard for proximal gradient, but **easy for ADMM** with the right parameterization (Boyd et al. monograph). This is where its flexibility pays off.

---

### 22.7 Example: sparse PCA via the Fantope (42:15–49:10)

**PCA** as $$\min_P\Vert X-XP\Vert_F^2$$ over rank-$$k$$ projection matrices (solved by the top-$$k$$ eigenvectors of $$S=X^TX$$) is equivalent to $$\max_P\operatorname{tr}(SP)$$ over the same nonconvex set. Remarkably, it is also equivalent to its **convex relaxation** over the **Fantope**

$$
\mathcal F_k=\{Y\in\mathbb{S}^p:\ 0\preceq Y\preceq I,\ \operatorname{tr}(Y)=k\}
$$

(the convex hull of rank-$$k$$ projections; Fan, 1949). **Sparse PCA** (Vu, Cho, Lei & Rohe; Jing Lei is at CMU):

$$
\max_Y\ \operatorname{tr}(SY)-\lambda\Vert Y\Vert_1\quad\text{s.t.}\quad Y\in\mathcal F_k,
$$

an SDP, very hard for interior-point solvers at scale. ADMM (indicator of $$\mathcal F_k$$; split $$Z=Y$$ in the $$\ell_1$$ term):

$$
Y^{(k)}=P_{\mathcal F_k}\big(Z^{(k-1)}-W^{(k-1)}+S/\rho\big),\qquad Z^{(k)}=S_{\lambda/\rho}\big(Y^{(k)}+W^{(k-1)}\big),\qquad W^{(k)}=W^{(k-1)}+Y^{(k)}-Z^{(k)}.
$$

Projection onto the Fantope: eigendecompose and **clip eigenvalues** to $$[0,1]$$ with total $$k$$ (shift then clip). Only the eigendecomposition is costly; the rest is elementwise. Far simpler and faster than an interior-point method.

---

### 22.8 Example: sparse plus low-rank decomposition (49:10–51:30)

Decompose $$M=L+S$$ with $$L$$ low rank and $$S$$ sparse:

$$
\min_{L,S}\ \Vert L\Vert_{\mathrm{tr}}+\lambda\Vert S\Vert_1\quad\text{s.t.}\quad L+S=M,
$$

another SDP. ADMM alternates **matrix soft-thresholding** (singular values) for $$L$$ and **elementwise soft-thresholding** for $$S$$, plus a dual update. Application (Candès, Li, Ma & Wright, robust PCA): **video surveillance**. Stacking frames, the low-rank part is the static **background** and the sparse part the transient **people** walking through.

---

### 22.9 Consensus ADMM (52:30–1:03:00)

For

$$
\min_x\ \sum_{i=1}^Bf_i(x),
$$

with $$x$$ shared by all terms, there's no obvious parallelism. Introduce local copies and a common variable:

$$
\min_{x_1,\dots,x_B,x}\ \sum_{i=1}^Bf_i(x_i)\quad\text{s.t.}\quad x_i=x,\ i=1,\dots,B.
$$

The augmented penalty $$\frac\rho2\sum_i\Vert x_i-x+w_i\Vert_2^2$$ **separates** across $$i$$, so the updates are:

$$
x_i^{(k)}=\arg\min_{x_i}\ f_i(x_i)+\frac\rho2\Vert x_i-x^{(k-1)}+w_i^{(k-1)}\Vert_2^2\ \ (\text{in parallel}),
$$

$$
x^{(k)}=\frac1B\sum_{i=1}^B\big(x_i^{(k)}+w_i^{(k-1)}\big)\ \ (\text{consensus/averaging}),\qquad w_i^{(k)}=w_i^{(k-1)}+x_i^{(k)}-x^{(k)}\ \ (\text{in parallel}).
$$

- **The constraint form matters:** chaining $$x_1=x_2$$, $$x_2=x_3$$, ... couples neighbors and loses the clean parallel structure. (Graph-based constraint designs are an active topic.)
- **Simplification:** since $$w^{(k)}$$ is a running sum of residuals, induction gives $$\bar w^{(k)}=0$$, so $$x^{(k)}=\bar x^{(k)}$$, the average of the local $$x_i$$:

$$
x_i^{(k)}=\arg\min_{x_i}\ f_i(x_i)+\frac\rho2\Vert x_i-\bar x^{(k-1)}+w_i^{(k-1)}\Vert_2^2,\qquad w_i^{(k)}=w_i^{(k-1)}+x_i^{(k)}-\bar x^{(k)}.
$$

- **Intuition:** each worker minimizes its $$f_i$$ while being pulled toward the average. $$w_i$$ grows when $$x_i$$ is above the average (pulling harder next time) and shrinks when below. $$\rho$$ trades consensus against minimizing the $$f_i$$. A more general form (shared and private variables, e.g. parallel lasso by features) is on the slides.

---

### 22.10 Special decompositions matter: 2D fused lasso (1:03:00–1:13:24)

**Intuition from coordinate descent:** block moves make the most progress when blocks are **weakly correlated** in the criterion. For ADMM, choose splittings whose subproblems address **decorrelated** pieces (Ramdas & Tibshirani; Wytock, Sra & Kolter).

**Problem** (the Lecture 1 example!): image denoising with 2D total variation, $$Y\in\mathbb{R}^{d\times d}$$:

$$
\min_\Theta\ \frac12\sum_{i,j}(Y_{ij}-\Theta_{ij})^2+\lambda\sum_{i,j}\big(\lvert\Theta_{i,j}-\Theta_{i+1,j}\rvert+\lvert\Theta_{i,j}-\Theta_{i,j+1}\rvert\big)=\min_\theta\ \frac12\Vert y-\theta\Vert_2^2+\lambda\Vert D\theta\Vert_1,
$$

with $$D$$ the **edge incidence matrix** of the grid.

**Splitting 1 (standard):** $$z=D\theta$$:

$$
\theta^{(k)}=(I+\rho D^TD)^{-1}\big(y+\rho D^T(z^{(k-1)}-w^{(k-1)})\big),\qquad z^{(k)}=S_{\lambda/\rho}\big(D\theta^{(k)}+w^{(k-1)}\big),\qquad w^{(k)}=w^{(k-1)}+D\theta^{(k)}-z^{(k)}.
$$

The linear system is sparse and structured (nearly a 2D FFT), so each iteration is about $$O(n)$$. Seems great, but **converges slowly**.

**Splitting 2 (specialized):** duplicate pixels into $$H$$ (only in **horizontal** differences) and $$V$$ (only in **vertical** differences), with $$H=V$$:

$$
\min_{H,V}\ \frac12\Vert Y-H\Vert_F^2+\lambda\sum_{i,j}\lvert H_{i,j}-H_{i,j+1}\rvert+\lambda\sum_{i,j}\lvert V_{i,j}-V_{i+1,j}\rvert\quad\text{s.t.}\quad H=V.
$$

The $$H$$ update **decouples into $$d$$ independent 1D fused lassos (rows)** and the $$V$$ update into $$d$$ 1D fused lassos (columns). Each is solved exactly in $$O(d)$$ by **dynamic programming**. Same order of cost per iteration.

**Results** (a $$300\times200$$ image, $$n=60{,}000$$): the specialized splitting converges dramatically faster. After 10 iterations, standard ADMM is far from piecewise constant (dark blobs, smooth boundaries); specialized ADMM is nearly there, and exactly piecewise constant by about 30 iterations, while standard ADMM is still smooth at 50. **Moral:** with some creativity, set up ADMM so its subproblems solve decorrelated parts of the problem.

{% include figure.liquid loading="eager" path="assets/img/convex-optimization/lecture-22/tv-images.svg" class="img-fluid rounded" zoomable=true %}

<div class="caption">A small 60 × 60 rerun of the denoising example: after 10 iterations, standard ADMM (split z = Dθ) still shows smooth blobs, while the row/column splitting is already nearly piecewise constant.</div>

{% include figure.liquid loading="eager" path="assets/img/convex-optimization/lecture-22/tv-convergence.svg" class="img-fluid rounded" zoomable=true %}

<div class="caption">Criterion gap for the two ADMM splittings on the same problem, with the same ρ: the specialized splitting, whose subproblems are independent 1D fused lassos, converges far faster.</div>

---

### 22.11 Lecture 22 takeaways

- ADMM alternates minimization of the augmented Lagrangian over $$x$$ and $$z$$ and takes a dual step. It converges under mild conditions and behaves like a first-order method; rates are active research.
- With identity constraint blocks, the updates are **proxes** (Douglas–Rachford).
- **Lasso:** a ridge-type solve (factor once) plus soft-thresholding. **Group lasso:** group soft-thresholding, and it handles **overlapping groups**. **Sparse PCA:** Fantope projection plus soft-thresholding. **Robust PCA:** singular-value and elementwise thresholding.
- **$$\rho$$ matters**: balance primal and dual residuals (heuristic adaptive $$\rho$$, then freeze).
- **Consensus ADMM** parallelizes $$\sum_if_i(x)$$: local proximal steps, averaging, dual updates.
- **The splitting matters enormously:** decorrelated subproblems (e.g. row/column 1D fused lassos for 2D TV) converge much faster, which explains Lecture 1's denoising example.

**Coming next (Lecture 23):** the Frank–Wolfe (conditional gradient) method.
