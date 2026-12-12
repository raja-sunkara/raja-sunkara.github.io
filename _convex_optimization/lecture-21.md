---
layout: page
title: "Lecture 21: Dual Ascent, Dual Decomposition, and the Augmented Lagrangian"
description: "Conjugate–subgradient correspondences, dual (sub)gradient ascent without knowing the conjugate, strong convexity vs. Lipschitz gradients under conjugation, dual decomposition (broadcast/gather) and its price interpretation, the method of multipliers, and an introduction to ADMM with the set-intersection example."
lecture: 21
video: https://www.youtube.com/watch?v=-AmtV2sdsmk
slides: https://www.stat.cmu.edu/~ryantibs/convexopt-F18/lectures/dual-ascent.pdf
---

[&larr; All lectures]({{ '/convex-optimization/' | relative_url }}) · [Video](https://www.youtube.com/watch?v=-AmtV2sdsmk) (~74 min) · [Slides](https://www.stat.cmu.edu/~ryantibs/convexopt-F18/lectures/dual-ascent.pdf)

### 21.1 Recap: coordinate descent (2:10–5:25)

(The graphical lasso and screening-rule material was skipped by class vote.) For $$f=g+\sum_ih_i(x_i)$$ ($$g$$ smooth, $$h$$ separable; the $$x_i$$ may be blocks of any sizes), cyclic coordinate descent minimizes over each block in turn using the latest values. It is underappreciated in optimization but revived because ML/stats losses are smooth while popular regularizers are separable. With careful implementation it is state of the art: competitive with CG for linear systems, faster than (accelerated) proximal gradient for the lasso at the same cost per cycle.

Today: **dual methods**, specifically dual (sub)gradient ascent, **dual decomposition**, the **augmented Lagrangian**, and a first look at **ADMM** (full lecture next time).

---

### 21.2 Conjugates and subgradients (5:25–12:30)

For any $$f$$, $$f^*(y)=\max_xy^Tx-f(x)$$ is convex, and $$-f^*(y)=\min_xf(x)-y^Tx$$ is exactly the piece of a Lagrangian you minimize when computing duals.

For **closed convex** $$f$$ (so $$f^{**}=f$$), the following are equivalent:

$$
x\in\partial f^*(y)\iff y\in\partial f(x)\iff x\in\arg\min_z\ f(z)-y^Tz.
$$

_Third equivalence:_ $$x$$ minimizes $$f(z)-y^Tz$$ iff $$0\in\partial f(x)-y$$, i.e. $$y\in\partial f(x)$$.

**If $$f$$ is strictly convex**, the minimizer is unique, so $$\partial f^*(y)$$ is a singleton: **$$f^*$$ is differentiable** with

$$
\nabla f^*(y)=\arg\min_z\ f(z)-y^Tz.
$$

---

### 21.3 Dual (sub)gradient ascent (12:30–21:10)

Primal: $$\min_xf(x)$$ s.t. $$Ax=b$$. Dual (an exercise with conjugates):

$$
\max_u\ g(u)=-f^*(-A^Tu)-b^Tu.
$$

Suppose $$f^*$$ isn't known in closed form. **We can still do (sub)gradient ascent on the dual.** By the chain rule, $$\partial g(u)=A\,\partial f^*(-A^Tu)-b$$, and by the equivalence above,

$$
x\in\partial f^*(-A^Tu)\iff x\in\arg\min_z\ f(z)+u^TAz.
$$

So a subgradient of $$g$$ at $$u$$ is $$Ax-b$$, with $$x$$ minimizing the Lagrangian. **Dual subgradient method:** for $$k=1,2,3,\dots$$,

$$
x^{(k)}\in\arg\min_x\ f(x)+(u^{(k-1)})^TAx,\qquad u^{(k)}=u^{(k-1)}+t_k\big(Ax^{(k)}-b\big).
$$

This moves _along_ the subgradient, since the dual is a max. Step sizes follow the usual rules (fixed, or diminishing). **No $$f^*$$ anywhere.** If $$f$$ is strictly convex, $$x^{(k)}$$ is unique and this is **dual gradient ascent**, where backtracking, a fixed step $$1/L$$, acceleration and proximal variants all apply.

---

### 21.4 Strong convexity $$\leftrightarrow$$ Lipschitz gradient under conjugation (21:10–36:50)

> **Fact.** For closed convex $$f$$: $$f$$ is **$$m$$-strongly convex** $$\iff$$ $$\nabla f^*$$ is **Lipschitz with constant $$1/m$$**.

Curvature from below for $$f$$ means curvature from above for $$f^*$$.

_Proof ($$\Rightarrow$$)._ For an $$m$$-strongly convex $$g$$ minimized at $$x$$: $$g(y)\ge g(x)+\frac m2\Vert y-x\Vert_2^2$$ for all $$y$$. Apply this to $$g_u(x)=f(x)-u^Tx$$, minimized at $$x_u=\nabla f^*(u)$$, and to $$g_v$$, minimized at $$x_v=\nabla f^*(v)$$:

$$
f(y)-u^Ty\ge f(x_u)-u^Tx_u+\frac m2\Vert y-x_u\Vert_2^2,\qquad f(y)-v^Ty\ge f(x_v)-v^Tx_v+\frac m2\Vert y-x_v\Vert_2^2.
$$

Plug $$y=x_v$$ into the first and $$y=x_u$$ into the second, add, and cancel the $$f$$ terms:

$$
(u-v)^T(x_u-x_v)\ge m\Vert x_u-x_v\Vert_2^2.
$$

Cauchy–Schwarz on the left, then divide: $$\Vert\nabla f^*(u)-\nabla f^*(v)\Vert_2\le\frac1m\Vert u-v\Vert_2$$. ∎ (The converse, on the slides, is slightly more involved.)

_Q: do the curvature directions correspond too?_ E.g. for $$f=\frac12x^TQx$$, $$f^*=\frac12y^TQ^{-1}y$$: same eigenvectors, reciprocal eigenvalues. More generally plausible near-quadratic. The fact itself is only about extreme eigenvalues.

**Implications for dual gradient ascent:**

- $$f$$ $$m$$-strongly convex: $$\nabla g$$ is Lipschitz (constant $$\Vert A\Vert_{\mathrm{op}}^2/m$$), so dual gradient ascent with step about $$m$$ converges at $$O(1/\epsilon)$$. That looks bad ("strong convexity but a sublinear rate?"), but recall the linear rate always needed **both** strong convexity and a Lipschitz gradient.
- $$f$$ $$m$$-strongly convex **and** $$\nabla f$$ $$L$$-Lipschitz: then $$f^*$$ is $$1/L$$-strongly convex with a $$1/m$$-Lipschitz gradient, so dual gradient ascent (step $$2/(1/m+1/L)$$, adjusted for $$A$$) converges **linearly**. Nothing is lost by moving to the dual.

**Caveat** (revisited in §21.7): these are statements about the **dual** objective and dual iterates, not about primal iterates.

---

### 21.5 Dual decomposition (36:50–42:40)

Now let the criterion be **separable** across blocks, $$x=(x_1,\dots,x_B)$$, coupled only through the constraint:

$$
\min_x\ \sum_{i=1}^Bf_i(x_i)\quad\text{s.t.}\quad Ax=b.
$$

Without the constraint you'd solve each block separately and in parallel; the equality ruins that in the primal. **But the dual decomposes.** Partition $$A=[A_1,\dots,A_B]$$ accordingly. The Lagrangian minimization separates:

$$
\min_x\ \sum_if_i(x_i)+u^TAx=\sum_{i=1}^B\min_{x_i}\big\{f_i(x_i)+u^TA_ix_i\big\}.
$$

**Dual decomposition:**

$$
x_i^{(k)}\in\arg\min_{x_i}\ f_i(x_i)+(u^{(k-1)})^TA_ix_i,\ \ i=1,\dots,B\ \text{(in parallel)};\qquad u^{(k)}=u^{(k-1)}+t_k\Big(\sum_{i=1}^BA_ix_i^{(k)}-b\Big).
$$

**Broadcast and gather:** a central node holds $$u$$ and **broadcasts** it to $$B$$ processors. Each solves its small problem and returns $$A_ix_i$$. The center **gathers** them, takes a dual gradient step, and repeats.

{% include figure.liquid loading="eager" path="assets/img/convex-optimization/lecture-21/dual-decomposition.svg" class="img-fluid rounded" zoomable=true %}

<div class="caption">Dual decomposition as a distributed algorithm: the central node broadcasts the current price vector u, each unit solves its own small problem in parallel, and the center gathers the results to take a dual (sub)gradient step.</div>

---

### 21.6 Inequality constraints and the price interpretation (42:40–47:00)

With $$\sum_iA_ix_i\le b$$, the dual gets the constraint $$u\ge0$$, so use **projected** dual (sub)gradient ascent. The projection onto the nonnegative orthant is the positive part:

$$
u^{(k)}=\Big(u^{(k-1)}+t_k\Big(\sum_iA_ix_i^{(k)}-b\Big)\Big)_+.
$$

The method is still fully decomposable, and now covers arbitrary polyhedral coupling constraints.

**Economic interpretation** (from Vandenberghe's notes, popular with economists):

- $$B$$ units each choose an allocation $$x_i$$.
- Each row of $$A$$ is a **shared resource**, with $$\sum_iA_ix_i\le b$$ limiting total usage.
- $$u_j\ge0$$ is the **price** of resource $$j$$.
- The update is $$u_j\leftarrow(u_j-t\,s_j)_+$$ with **slack** $$s=b-Ax$$:
  - resource **over-utilized** ($$s_j<0$$): **raise** its price;
  - resource **under-utilized** ($$s_j>0$$): **lower** its price (never below zero).

---

### 21.7 The method of multipliers (augmented Lagrangian) (47:00–55:35)

**Major disadvantage of dual methods:** the guarantees concern the dual. Translating them to the **primal** needs strong conditions; even then the primal iterates can be **infeasible in the limit**.

**Fix: augment the objective.** Solve the equivalent problem

$$
\min_x\ f(x)+\frac\rho2\Vert Ax-b\Vert_2^2\quad\text{s.t.}\quad Ax=b.
$$

The added term is zero on the feasible set, so the problem is unchanged, but the dual algorithm changes. With the **augmented Lagrangian** $$L_\rho(x,u)=f(x)+u^T(Ax-b)+\frac\rho2\Vert Ax-b\Vert_2^2$$, the **method of multipliers** is:

$$
x^{(k)}=\arg\min_x\ L_\rho(x,u^{(k-1)}),\qquad u^{(k)}=u^{(k-1)}+\rho\big(Ax^{(k)}-b\big).
$$

**Why step size $$\rho$$?** Optimality of $$x^{(k)}$$ gives

$$
0\in\partial f(x^{(k)})+A^T\big(u^{(k-1)}+\rho(Ax^{(k)}-b)\big)=\partial f(x^{(k)})+A^Tu^{(k)},
$$

which is **stationarity for the original problem** at every iteration. So convergence amounts to achieving primal feasibility $$Ax=b$$ in the limit, giving KKT and primal–dual solutions.

**Trade-off:** much better convergence (primal guarantees under weaker conditions) **but decomposability is lost**: $$\Vert Ax-b\Vert_2^2$$ couples all blocks even if $$f$$ is separable.

{% include figure.liquid loading="eager" path="assets/img/convex-optimization/lecture-21/dual-vs-mom.svg" class="img-fluid rounded" zoomable=true %}

<div class="caption">A box-constrained LP with a linear (not strictly convex) objective: dual subgradient ascent produces bang-bang primal iterates that never become feasible, while the method of multipliers drives the primal residual toward zero.</div>

---

### 21.8 ADMM: the best of both worlds (55:35–1:02:00)

**Alternating direction method of multipliers** (from the 1970s, popular only in the last decade or so) aims for the method of multipliers' convergence **and** dual decomposition's decomposability. Problem form:

$$
\min_{x,z}\ f(x)+g(z)\quad\text{s.t.}\quad Ax+Bz=c.
$$

Many problems can be massaged into this form with auxiliary variables. The augmented Lagrangian is

$$
L_\rho(x,z,u)=f(x)+g(z)+u^T(Ax+Bz-c)+\frac\rho2\Vert Ax+Bz-c\Vert_2^2.
$$

The method of multipliers would minimize **jointly** over $$(x,z)$$. **ADMM alternates:**

$$
\begin{aligned}
x^{(k)}&=\arg\min_x\ L_\rho(x,z^{(k-1)},u^{(k-1)}),\\
z^{(k)}&=\arg\min_z\ L_\rho(x^{(k)},z,u^{(k-1)}),\\
u^{(k)}&=u^{(k-1)}+\rho\big(Ax^{(k)}+Bz^{(k)}-c\big).
\end{aligned}
$$

This is a Gauss–Seidel pass over $$(x,z)$$ followed by a dual step.

**Guarantees** (under mild assumptions: $$f$$, $$g$$ closed convex; $$A$$, $$B$$ need not be full rank):

- the residual $$Ax^{(k)}+Bz^{(k)}-c\to0$$ (primal feasibility in the limit);
- $$f(x^{(k)})+g(z^{(k)})\to f^\star$$;
- $$u^{(k)}\to$$ a dual solution.

Proofs use standard techniques. The **Boyd et al. monograph** popularized ADMM. Rates are still an active research area; think of it as roughly on par with first-order methods, but much more **flexible**.

---

### 21.9 Scaled form and the set-intersection example (1:02:00–1:10:00)

**Scaled form:** with $$w=u/\rho$$,

$$
L_\rho=f(x)+g(z)+\frac\rho2\Vert Ax+Bz-c+w\Vert_2^2-\frac\rho2\Vert w\Vert_2^2,
$$

(expanding the square recovers the cross term), so the updates become

$$
\begin{aligned}
x^{(k)}&=\arg\min_x\ f(x)+\frac\rho2\Vert Ax+Bz^{(k-1)}-c+w^{(k-1)}\Vert_2^2,\\
z^{(k)}&=\arg\min_z\ g(z)+\frac\rho2\Vert Ax^{(k)}+Bz-c+w^{(k-1)}\Vert_2^2,\\
w^{(k)}&=w^{(k-1)}+Ax^{(k)}+Bz^{(k)}-c.
\end{aligned}
$$

Here $$w^{(k)}=w^{(0)}+\sum_{i\le k}(\text{residuals})$$: a running sum of residuals (useful for consensus ADMM).

**Example: a point in $$C\cap D$$** ($$C,D$$ closed convex). Earlier: the subgradient method with Polyak steps gave **alternating projections** (von Neumann). With ADMM, introduce a copy $$z$$:

$$
\min_{x,z}\ I_C(x)+I_D(z)\quad\text{s.t.}\quad x-z=0.
$$

The updates are projections with an **offset** (dual) variable:

$$
x^{(k)}=P_C\big(z^{(k-1)}-w^{(k-1)}\big),\qquad z^{(k)}=P_D\big(x^{(k)}+w^{(k-1)}\big),\qquad w^{(k)}=w^{(k-1)}+x^{(k)}-z^{(k)}.
$$

It is like alternating projections plus a dual "offset" and tends to converge faster. When $$C$$ is a **linear subspace**, the $$w$$ can be dropped from the first projection, and this is exactly **Dykstra's algorithm** for projecting onto $$C\cap D$$, designed to improve on von Neumann's.

---

### 21.10 Where these methods fit (1:10:00–1:14:39)

- **Interior-point / second-order methods:** apply to almost anything after reformulation (think CVX), so great for **prototyping**. They are competitive for production when the Hessian has structure (banded, sparse, circulant).
- **First-order (proximal gradient)** applies broadly to smooth + "proxable" problems.
- **Coordinate descent** applies to quadratic (or smooth) + separable problems. Use it when a coordinate update can be done at about $$1/p$$ the cost of a prox-gradient step, in which case it usually wins even against acceleration.
- **ADMM:** roughly first-order speed, but **very flexible**. Different splittings (choices of auxiliary variables) give very different convergence. If one is slow, try another. Its biggest selling point: **parallelization** via consensus ADMM (next lecture).

---

### 21.11 Lecture 21 takeaways

- For closed convex $$f$$: $$x\in\partial f^*(y)\iff y\in\partial f(x)\iff x\in\arg\min_z f(z)-y^Tz$$. Strict convexity of $$f$$ makes $$f^*$$ differentiable, and **$$m$$-strong convexity of $$f$$ is equivalent to a $$1/m$$-Lipschitz $$\nabla f^*$$**.
- **Dual (sub)gradient ascent** needs no $$f^*$$: minimize the Lagrangian in $$x$$, then step $$u$$ along $$Ax-b$$.
- **Dual decomposition:** separable $$f$$ gives parallel subproblems (broadcast and gather); inequalities give projected steps, which act as **price updates**.
- Dual guarantees don't transfer well to the primal. The **method of multipliers** (augment by $$\frac\rho2\Vert Ax-b\Vert^2$$, dual step $$\rho$$) fixes convergence but breaks decomposability.
- **ADMM** alternates $$x$$ and $$z$$ minimization of the augmented Lagrangian, then a dual update. It converges under mild conditions; the scaled form is cleaner. For set intersection it gives offset alternating projections (Dykstra's algorithm).

**Coming next (Lecture 22):** ADMM in depth.
