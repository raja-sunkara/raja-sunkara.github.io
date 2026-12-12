---
layout: page
title: "Lecture 11: Duality in General Programs"
description: "Lagrangian duality for arbitrary problems: the Lagrangian, dual function, dual problem, weak duality, concavity of the dual, QP duals, a nonconvex quartic example, Slater's condition and strong duality, LP strong duality, the SVM dual, and the duality gap."
lecture: 11
video: https://www.youtube.com/watch?v=uJVky9v6kgk
slides: https://www.stat.cmu.edu/~ryantibs/convexopt-F18/lectures/dual-gen.pdf
---

[&larr; All lectures]({{ '/convex-optimization/' | relative_url }}) · [Video](https://www.youtube.com/watch?v=uJVky9v6kgk) (~75 min) · [Slides](https://www.stat.cmu.edu/~ryantibs/convexopt-F18/lectures/dual-gen.pdf)

### 11.1 Recap and why we need Lagrangian duality (0:00–10:00)

For the LP $$\min c^Tx$$ s.t. $$Ax=b$$, $$Gx\le h$$, the dual is $$\max -b^Tu-h^Tv$$ s.t. $$-A^Tu-G^Tv=c$$, $$v\ge0$$: one dual variable per primal constraint, max for min, and dual value $$\le$$ primal value by construction.

**Why the first (constructive) explanation doesn't generalize.** For feasible $$x$$ and $$v\ge0$$, $$u^T(Ax-b)+v^T(Gx-h)\le0$$ always holds. But we then needed to rearrange this into "criterion $$\ge$$ something," which works only because the criterion is **linear**. With a quadratic criterion there's no way to match it with a linear combination of constraints.

**The second (Lagrangian) explanation is completely general.** Since $$c^Tx\ge c^Tx+u^T(Ax-b)+v^T(Gx-h)=L(x,u,v)$$ for feasible $$x$$:

$$
f^\star=\min_{x\in C}c^Tx\ \ge\ \min_{x\in C}L(x,u,v)\ \ge\ \min_xL(x,u,v)=g(u,v).
$$

**The key step is the last inequality**: dropping the constraints. Unconstrained minimization of $$L$$ is often computable in closed form, while the constrained version is as hard as the original problem.

_Q: are there other kinds of duality?_ E.g. Fenchel duality (via conjugates, in two lectures), but these are special cases of Lagrangian duality, the most general.

Plan: this lecture is Lagrangian duality, then KKT conditions, then uses of duality.

---

### 11.2 The Lagrangian (11:10–17:50)

A general problem, with no assumptions on the functions:

$$
\min_x\ f(x)\quad\text{s.t.}\quad h_i(x)\le0,\ i=1,\dots,m,\qquad\ell_j(x)=0,\ j=1,\dots,r.
$$

(Convex case: $$f$$ and the $$h_i$$ convex, the $$\ell_j$$ affine.) The **Lagrangian** is

$$
L(x,u,v)=f(x)+\sum_{i=1}^mu_ih_i(x)+\sum_{j=1}^rv_j\ell_j(x),
$$

with **dual variables** (Lagrange multipliers) $$u\in\mathbb{R}^m$$, $$v\in\mathbb{R}^r$$, and $$u\ge0$$ (formally $$L=-\infty$$ if any $$u_i<0$$).

**Important property.** For any **feasible** $$x$$, any $$u\ge0$$ and any $$v$$:

$$
f(x)\ge L(x,u,v),
$$

since each $$u_ih_i(x)\le0$$ and each $$\ell_j(x)=0$$. "Almost all of duality and KKT is simple observations strung together into deep conclusions."

**Picture** (a nonconvex 1D example from B&V): a solid $$f$$, a dashed constraint $$h(x)\le0$$ whose feasible set is an interval, and the optimum at the interval's boundary. For each $$u\ge0$$, the curve $$x\mapsto L(x,u)$$ lies **below $$f$$ on the feasible set**.

- Outside the feasible set, in this one-constraint example, the inequality **flips** ($$uh(x)>0$$). _Q: is that true in general?_ **No.** With several constraints you may violate just one, slightly, and the sum need not change sign. The only claim is for feasible $$x$$.
- _Student remark:_ $$f(x)\ge L(x,u,v)$$ can also hold at some infeasible points. True, we don't claim otherwise.

---

### 11.3 The Lagrange dual function (17:50–24:30)

Let $$C$$ be the feasible set. Minimizing the important property over $$x\in C$$, then dropping the constraint,

$$
f^\star\ \ge\ \min_{x\in C}L(x,u,v)\ \ge\ \min_xL(x,u,v)=:g(u,v).
$$

$$g$$ is the **Lagrange dual function**: for every $$u\ge0$$ and $$v$$, $$g(u,v)\le f^\star$$.

In the B&V picture, $$g(u)$$ is plotted against $$u$$. It lies below $$f^\star$$, but its **maximum is strictly below $$f^\star$$**: there's a gap. _Why?_ The primal is **nonconvex**: empirical proof that the dual bound needn't be tight for nonconvex problems.

---

### 11.4 Example: the dual of a quadratic program (24:30–38:30)

Standard-form QP:

$$
\min_x\ \frac12x^TQx+c^Tx\quad\text{s.t.}\quad Ax=b,\ x\ge0.
$$

Write $$x\ge0$$ as $$-x\le0$$ with multiplier $$u\ge0$$, and use $$v$$ for $$Ax=b$$:

$$
L(x,u,v)=\frac12x^TQx+c^Tx-u^Tx+v^T(Ax-b)=\frac12x^TQx+(c-u+A^Tv)^Tx-b^Tv.
$$

Even the statement "$$L\le$$ criterion at feasibility" is non-trivial here.

**Case $$Q\succ0$$.** Set $$\nabla_xL=Qx+(c-u+A^Tv)=0$$, so $$x=-Q^{-1}(c-u+A^Tv)$$. Plugging back in (carefully: the signs combine to a net $$-\frac12$$):

$$
g(u,v)=-\frac12(c-u+A^Tv)^TQ^{-1}(c-u+A^Tv)-b^Tv.
$$

For every $$u\ge0$$ and $$v$$ this lower bounds the QP's optimal value, which is not obvious at all. Maximizing $$g$$ is again a **QP**: the dual of a QP is a QP, just as for LPs (and SDPs, conic programs, ...). This primal–dual symmetry is common.

**Case $$Q\succeq0$$ (possibly singular).** Still convex, but $$Qx=-(c-u+A^Tv)$$ may have no solution:

- If $$c-u+A^Tv\notin\operatorname{col}(Q)$$, then $$L$$ is unbounded below and $$g=-\infty$$.
- Otherwise $$x=-Q^+(c-u+A^Tv)$$ ($$Q^+$$ is the pseudoinverse: the minimum-norm solution), and

$$
g(u,v)=-\frac12(c-u+A^Tv)^TQ^+(c-u+A^Tv)-b^Tv.
$$

"$$\in\operatorname{col}(Q)$$" is the same as "$$\perp\operatorname{null}(Q)$$" ($$Q$$ is symmetric), a **linear constraint**: if $$M$$'s columns span $$\operatorname{null}(Q)$$, it reads $$M^T(c-u+A^Tv)=0$$. So the dual is still a QP, with extra equality constraints.

**Pictorial example.** $$f$$ is a convex quadratic in 2 variables with constraint $$x\ge0$$ (no equalities), so the dual is also a quadratic in 2 variables with $$u\ge0$$. Plotted together:

- The dual surface lies everywhere below the primal minimum (weak duality), and **its maximum equals the primal minimum** (tight, thanks to convexity).
- The primal minimizer is **interior** ($$x^\star>0$$) while the dual maximizer is at **$$u=0$$**: not a coincidence but **complementary slackness** (next lecture).

---

### 11.5 The dual problem and weak duality (38:30–44:00)

The **Lagrange dual problem** is

$$
\max_{u,v}\ g(u,v)\quad\text{s.t.}\quad u\ge0.
$$

It may hide implicit constraints in the domain of $$g$$ (where $$g>-\infty$$), as we saw for LPs and QPs.

> **Weak duality.** With $$g^\star$$ the dual optimal value, $$f^\star\ge g^\star$$, **always**, even for nonconvex primals.

---

### 11.6 The dual problem is always convex (44:00–54:20)

"Let me wait a moment for dramatic effect": **$$g$$ is always concave**, so the dual is always a convex problem (concave maximization), no matter how pathological the primal is.

_Proof._

$$
g(u,v)=\min_x\Big\{f(x)+\sum_iu_ih_i(x)+\sum_jv_j\ell_j(x)\Big\}=-\max_x\Big\{\underbrace{-f(x)-\sum_iu_ih_i(x)-\sum_jv_j\ell_j(x)}_{\text{affine in }(u,v)\text{ for fixed }x}\Big\}.
$$

A pointwise max of affine functions is convex, so $$g$$ is the negative of a convex function. ∎

**Example: a nonconvex quartic.**

$$
\min_x\ f(x)=x^4-50x^2+100x\quad\text{s.t.}\quad x\ge-4.5.
$$

The Lagrangian is $$L(x,u)=x^4-50x^2+100x-u(x+4.5)$$. Setting $$\partial_xL=4x^3-100x+100-u=0$$ gives a **cubic**, whose roots have closed forms (the quartic was chosen for this), so one can evaluate $$L$$ at each root and take the smallest. The resulting $$g(u)$$ is a messy closed-form expression that is nonetheless **concave**, which would be nearly impossible to prove directly with convexity-preserving operations. Maximizing it gives a value **strictly below** $$f^\star$$: weak duality with a gap.

{% include figure.liquid loading="eager" path="assets/img/convex-optimization/lecture-11/nonconvex-dual.svg" class="img-fluid rounded" zoomable=true %}

<div class="caption">The quartic example computed numerically. Left: on the feasible set x ≥ −4.5, every Lagrangian L(x, u) with u ≥ 0 lies below f. Right: the dual function g(u) is concave even though the primal is not, and its maximum stays strictly below f*, leaving a duality gap.</div>

_Q: is "being a dual function" a practical way to prove concavity?_ Rarely; but when you recognize it, it's powerful. Editorial: many nonconvex problems have duals computable in closed form, and some interesting nonconvex classes even enjoy strong duality, but those are exceptions.

---

### 11.7 Strong duality and Slater's condition (54:20–1:03:20)

**Strong duality:** $$f^\star=g^\star$$. It holds for LPs essentially always, and for most convex problems.

> **Slater's condition** (sufficient, not necessary). If the primal is **convex** and there is at least one **strictly feasible** $$x$$, i.e.
>
> $$h_1(x)<0,\dots,h_m(x)<0\quad\text{and}\quad\ell_1(x)=0,\dots,\ell_r(x)=0,$$
>
> then strong duality holds.

This is a very weak condition: it just asks that the (relative) interior of the inequality-constrained region be nonempty. You need fairly contrived constraints to violate it. **Refinement:** strict inequality is only needed for the **non-affine** $$h_i$$; affine inequalities need only hold. (Proof: e.g. B&V, not difficult.)

**Application to LPs.** All LP inequalities are affine, so the refined Slater's condition reduces to: **if the primal is feasible, then $$f^\star=g^\star$$.** Also, **the dual of the dual is the primal** (for LPs, and for a large class of convex problems, e.g. with closed functions). Apply Slater to the dual: if the dual is feasible, then $$g^\star$$ equals the optimal value of _its_ dual, which is $$f^\star$$. Together:

- LP strong duality holds **unless both primal and dual are infeasible**.

Such LPs exist but are hard to construct; most obviously infeasible LPs have feasible duals.

---

### 11.8 Example: the SVM dual (1:03:20–1:13:30)

Duality and KKT are "the best way to understand SVMs mechanically" (the lasso too). Primal, with rows $$x_i$$ of $$X$$ and labels $$y_i\in\{\pm1\}$$:

$$
\min_{\beta,\beta_0,\xi}\ \frac12\Vert\beta\Vert_2^2+C\sum_{i=1}^n\xi_i\quad\text{s.t.}\quad\xi_i\ge0,\ \ y_i(x_i^T\beta+\beta_0)\ge1-\xi_i.
$$

Multipliers $$v\ge0$$ for $$-\xi_i\le0$$ and $$w\ge0$$ for $$1-\xi_i-y_i(x_i^T\beta+\beta_0)\le0$$:

$$
L=\frac12\Vert\beta\Vert_2^2+C\sum_i\xi_i-\sum_iv_i\xi_i+\sum_iw_i\big(1-\xi_i-y_i(x_i^T\beta+\beta_0)\big).
$$

With $$\tilde X=\operatorname{diag}(y)X$$ (rows $$y_ix_i$$), in vector form:

$$
L=\frac12\beta^T\beta-(\tilde X^Tw)^T\beta+(C\mathbf1-v-w)^T\xi-(y^Tw)\beta_0+\mathbf1^Tw.
$$

Minimizing over $$(\beta,\beta_0,\xi)$$:

- $$\beta_0$$ appears linearly, so we need $$w^Ty=0$$ (otherwise $$-\infty$$);
- $$\xi$$ appears linearly, so we need $$w=C\mathbf1-v$$;
- $$\beta$$: $$\beta=\tilde X^Tw$$, contributing $$-\frac12w^T\tilde X\tilde X^Tw$$.

So

$$
g(v,w)=\begin{cases}-\frac12w^T\tilde X\tilde X^Tw+\mathbf1^Tw & w=C\mathbf1-v,\ w^Ty=0\\ -\infty & \text{otherwise.}\end{cases}
$$

Eliminating $$v\ge0$$ (it appears only in $$w=C\mathbf1-v$$) gives the **SVM dual**:

$$
\max_w\ -\frac12w^T\tilde X\tilde X^Tw+\mathbf1^Tw\quad\text{s.t.}\quad0\le w\le C\mathbf1,\ \ w^Ty=0.
$$

$$\tilde X\tilde X^T$$ is the (linear) **kernel matrix**, familiar from ML courses. All constraints are affine and the primal is feasible, so **Slater** gives strong duality. Even better, the primal solution is recovered from the dual: **$$\beta=\tilde X^Tw$$**, a general phenomenon explained by the KKT conditions next time.

---

### 11.9 The duality gap (1:13:30–1:14:47)

For primal feasible $$x$$ and dual feasible $$(u,v)$$, the **duality gap** is

$$
f(x)-g(u,v)\ \ge\ 0.
$$

Since $$g(u,v)\le f^\star$$,

$$
f(x)-f^\star\ \le\ f(x)-g(u,v).
$$

So the gap **certifies suboptimality**. Practically: if an algorithm maintains feasible primal and dual iterates, stop when the gap is below $$\epsilon$$, and then $$x$$ is guaranteed $$\epsilon$$-suboptimal. This is the first rigorous stopping criterion in the course; it reappears in interior-point methods.

---

### 11.10 Lecture 11 takeaways

- **Lagrangian:** $$L=f+\sum u_ih_i+\sum v_j\ell_j$$ with $$u\ge0$$. For feasible $$x$$, $$f(x)\ge L(x,u,v)$$.
- **Dual function** $$g(u,v)=\min_xL(x,u,v)$$ (unconstrained, often closed form) satisfies $$g\le f^\star$$. The dual problem is $$\max g$$ s.t. $$u\ge0$$.
- **Weak duality** $$f^\star\ge g^\star$$ always holds. **$$g$$ is always concave** (a min of affine functions), even for nonconvex primals; there may be a gap (quartic example).
- QP duals are QPs (with pseudoinverse and extra linear constraints if $$Q$$ is singular).
- **Slater:** convex + strictly feasible (only non-affine inequalities need strictness) implies **strong duality**. For LPs, strong duality fails only if primal and dual are both infeasible.
- **SVM dual:** $$\max -\frac12w^T\tilde X\tilde X^Tw+\mathbf1^Tw$$ s.t. $$0\le w\le C$$, $$w^Ty=0$$, with $$\beta=\tilde X^Tw$$.
- The **duality gap** upper-bounds suboptimality, giving a principled stopping criterion.

**Coming next (Lecture 12):** the KKT conditions.
