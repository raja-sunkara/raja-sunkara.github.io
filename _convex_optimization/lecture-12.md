---
layout: page
title: "Lecture 12: Karush-Kuhn-Tucker Conditions"
description: "The KKT conditions (stationarity, complementary slackness, primal and dual feasibility), proof of sufficiency and necessity under strong duality, equality-constrained quadratics, water-filling, support points of SVMs, constrained vs. Lagrange forms, and uniqueness of l1-penalized solutions."
lecture: 12
video: https://www.youtube.com/watch?v=jF1odUB85X8
slides: https://www.stat.cmu.edu/~ryantibs/convexopt-F18/lectures/kkt.pdf
---

[&larr; All lectures]({{ '/convex-optimization/' | relative_url }}) · [Video](https://www.youtube.com/watch?v=jF1odUB85X8) (~79 min) · [Slides](https://www.stat.cmu.edu/~ryantibs/convexopt-F18/lectures/kkt.pdf)

### 12.1 Recap of duality (0:00–6:30)

For $$\min f(x)$$ s.t. $$h_i(x)\le0$$, $$\ell_j(x)=0$$:

- the Lagrangian is $$L(x,u,v)=f(x)+\sum_iu_ih_i(x)+\sum_jv_j\ell_j(x)$$, and the dual function is $$g(u,v)=\min_xL(x,u,v)$$;
- the dual problem is $$\max_{u\ge0,v}g(u,v)$$; $$g$$ often has implicit domain constraints, so the dual can have rich constraints;
- **weak duality** $$g^\star\le f^\star$$ always, and the dual is always a convex (concave-max) problem;
- **Slater's condition** (convex + strictly feasible, strictness only for non-affine inequalities) gives **strong duality** $$f^\star=g^\star$$. With only affine constraints, a convex problem just needs feasibility.

Today: why strong duality matters, via the **KKT conditions**, plus two applications: constrained vs. penalized forms, and uniqueness for $$\ell_1$$ problems without strict convexity.

---

### 12.2 The KKT conditions (6:30–9:50)

For the general problem (no convexity assumed), the **Karush–Kuhn–Tucker conditions** on $$(x,u,v)$$ are:

1. **Stationarity:** $$0\in\partial_x\Big(f(x)+\sum_{i=1}^mu_ih_i(x)+\sum_{j=1}^rv_j\ell_j(x)\Big)$$.
2. **Complementary slackness:** $$u_i\,h_i(x)=0$$ for all $$i$$.
3. **Primal feasibility:** $$h_i(x)\le0$$ and $$\ell_j(x)=0$$ for all $$i,j$$.
4. **Dual feasibility:** $$u_i\ge0$$ for all $$i$$.

Since $$u_i\ge0$$ and $$h_i(x)\le0$$, complementary slackness says **at least one of $$u_i$$ and $$h_i(x)$$ is zero**.

---

### 12.3 Necessity under strong duality (9:50–15:30)

Let $$x^\star$$ and $$(u^\star,v^\star)$$ be primal and dual solutions with **zero duality gap**, $$f(x^\star)=g(u^\star,v^\star)$$. Then

$$
\begin{aligned}
f(x^\star)&=g(u^\star,v^\star)=\min_x\Big\{f(x)+\sum_iu_i^\star h_i(x)+\sum_jv_j^\star\ell_j(x)\Big\}\\
&\le f(x^\star)+\sum_iu_i^\star h_i(x^\star)+\sum_jv_j^\star\ell_j(x^\star)\\
&\le f(x^\star).
\end{aligned}
$$

(Line 1: definition of $$g$$. Line 2: the min is at most the value at $$x^\star$$. Line 3: feasibility makes the added terms $$\le0$$ and $$=0$$.) The two ends are equal, so **both inequalities are equalities**:

- **First equality:** $$x^\star$$ minimizes $$L(x,u^\star,v^\star)$$ over $$x$$. By subgradient optimality this is exactly **stationarity**.
- **Second equality:** $$\sum_iu_i^\star h_i(x^\star)=0$$. Every term has the same sign ($$\le0$$), so each is zero: **complementary slackness**.

Feasibility holds since these are solutions. So **the KKT conditions are necessary** for primal–dual solutions under zero duality gap, with no convexity assumed.

---

### 12.4 Sufficiency (always) (15:30–18:50)

Suppose $$(x^\star,u^\star,v^\star)$$ satisfies KKT. Stationarity plus subgradient optimality means $$x^\star$$ minimizes $$L(\cdot,u^\star,v^\star)$$, so

$$
g(u^\star,v^\star)=f(x^\star)+\sum_iu_i^\star h_i(x^\star)+\sum_jv_j^\star\ell_j(x^\star)=f(x^\star),
$$

using complementary slackness (first sum zero) and feasibility (second sum zero). **Zero duality gap with feasible points implies optimality**: $$g$$ lower-bounds $$f$$ over feasible points and vice versa. So $$x^\star$$ and $$(u^\star,v^\star)$$ are primal and dual solutions.

> **Summary.** KKT conditions are **always sufficient**, and **necessary under strong duality**. For a convex problem satisfying Slater's condition: $$x^\star$$ and $$(u^\star,v^\star)$$ are primal and dual solutions **iff** they satisfy the KKT conditions.

---

### 12.5 Remarks (18:50–26:10)

- **Warning about stationarity:** some texts (e.g. B&V, which avoids subgradients) write $$\nabla_xL=0$$. For **nonconvex** smooth functions the gradient condition is **not** equivalent to the subgradient one (e.g. $$x^3$$ has derivative 0 at 0 but no subgradient). Definitions of KKT vary slightly in the nonconvex case.
- **History:** these were long known as the **Kuhn–Tucker conditions** (1951). Kuhn and Tucker were giants of convex analysis, and one of them was Rockafellar's advisor. Much later it emerged that **William Karush** had them in an unpublished **1939 master's thesis**; hence KKT, with his name first.
- **Unconstrained problems:** KKT reduces to **subgradient optimality** $$0\in\partial f(x)$$. KKT generalizes it to constrained problems. People sometimes say "KKT" for unconstrained problems out of habit.
- **Normal-cone view:** writing the problem as $$\min f(x)+\sum_iI_{\{h_i\le0\}}(x)+\sum_jI_{\{\ell_j=0\}}(x)$$, optimality is

$$
0\in\partial f(x^\star)+\sum_i\mathcal N_{\{h_i\le0\}}(x^\star)+\sum_j\mathcal N_{\{\ell_j=0\}}(x^\star),
$$

which is equivalent to KKT for convex problems, but harder to work with.

---

### 12.6 Example: quadratic with equality constraints (26:10–32:00)

This will appear inside Newton's method with equality constraints:

$$
\min_x\ \frac12x^TQx+c^Tx\quad\text{s.t.}\quad Ax=0,\qquad Q\succ0.
$$

_Unconstrained warm-up_ (class Q&A): set the gradient to zero, $$Qx=-c$$.

_With constraints:_ $$L(x,u)=\frac12x^TQx+c^Tx+u^TAx$$. KKT:

- stationarity (convex and smooth, so a gradient): $$Qx+c+A^Tu=0$$;
- complementary slackness and dual feasibility: vacuous (no inequalities);
- primal feasibility: $$Ax=0$$.

Stacked into one linear system:

$$
\begin{bmatrix}Q&A^T\\A&0\end{bmatrix}\begin{bmatrix}x\\u\end{bmatrix}=\begin{bmatrix}-c\\0\end{bmatrix},
$$

the **KKT matrix**. It is an augmented system that solves for primal and dual variables together.

---

### 12.7 Example: water-filling (32:00–38:00)

From B&V (p. 245). Allocate a unit budget across $$n$$ communication channels:

$$
\min_x\ -\sum_{i=1}^n\log(\alpha_i+x_i)\quad\text{s.t.}\quad x\ge0,\ \mathbf1^Tx=1,
$$

where $$\log(\alpha_i+x_i)$$ is the rate of channel $$i$$ ($$\alpha_i>0$$ given). With $$u\ge0$$ for $$-x\le0$$ and $$v$$ for the equality, the KKT conditions are:

$$
-\frac{1}{\alpha_i+x_i}-u_i+v=0,\qquad u_ix_i=0,\qquad x\ge0,\ \mathbf1^Tx=1,\ u\ge0.
$$

Eliminating $$u$$ and solving for $$x$$ as a function of $$v$$ gives $$x_i=\max\{0,\,1/v-\alpha_i\}$$, then a **univariate** equation $$\sum_i\max\{0,1/v-\alpha_i\}=1$$ for $$v$$, solved by a simple search. This is **water-filling**: pour one unit of water over ground levels $$\alpha_i$$; the water depth is $$x_i$$.

{% include figure.liquid loading="eager" path="assets/img/convex-optimization/lecture-12/water-filling.svg" class="img-fluid rounded" zoomable=true %}

<div class="caption">Water-filling for six channels: the KKT conditions give x_i* = max(0, 1/v* − α_i), so channels with low α_i get filled up to a common water level, and channels above the level get nothing.</div>

---

### 12.8 Example: KKT for SVMs and support points (38:00–53:00)

Primal: $$\min\frac12\Vert\beta\Vert_2^2+C\sum_i\xi_i$$ s.t. $$\xi_i\ge0$$, $$y_i(x_i^T\beta+\beta_0)\ge1-\xi_i$$. With multipliers $$v_i\ge0$$ (for $$-\xi_i\le0$$) and $$w_i\ge0$$ (for the margin constraints),

$$
L=\frac12\Vert\beta\Vert_2^2+C\sum_i\xi_i-\sum_iv_i\xi_i+\sum_iw_i\big(1-\xi_i-y_i(x_i^T\beta+\beta_0)\big).
$$

**Stationarity**, block by block:

$$
\beta=\sum_{i=1}^nw_iy_ix_i,\qquad\sum_{i=1}^nw_iy_i=0,\qquad w=C\mathbf1-v.
$$

**Complementary slackness:**

$$
v_i\xi_i=0,\qquad w_i\big(1-\xi_i-y_i(x_i^T\beta+\beta_0)\big)=0\quad\text{for all } i.
$$

(Plus primal feasibility and $$v,w\ge0$$.)

**What we learn:**

- **Primal from dual:** $$\beta=\sum_iw_iy_ix_i$$, a linear combination of the signed data points weighted by dual variables. Points with $$w_i=0$$ don't matter at all: the solution doesn't depend on them.
- **Support points** are those with $$w_i>0$$. By complementary slackness these satisfy $$y_i(x_i^T\beta+\beta_0)=1-\xi_i$$ exactly. Two kinds:
  - **$$\xi_i=0$$:** $$y_i(x_i^T\beta+\beta_0)=1$$, so the point lies **exactly on the edge of the margin** (the hyperplanes $$x^T\beta+\beta_0=\pm1$$). Then $$v_i$$ is free, and $$0\le w_i\le C$$.
  - **$$\xi_i>0$$:** the point is **inside the margin** or even **misclassified**. Then $$v_i=0$$, so $$w_i=C$$: maximal dual weight.

{% include figure.liquid loading="eager" path="assets/img/convex-optimization/lecture-12/svm-support-points.svg" class="img-fluid rounded" zoomable=true %}

<div class="caption">A soft-margin SVM fit by solving its dual (C = 1): β is recovered from the dual as Σ w_i y_i x_i, green circles mark support points exactly on the margin (0 < w_i < C), red circles mark those inside the margin or misclassified (w_i = C), and all other points have w_i = 0.</div>

**Use: screening rules.** If you can certify ahead of time that some samples will have $$w_i=0$$, you can discard them without changing the solution, which is a huge saving with millions of samples.

---

### 12.9 Constrained and Lagrange (penalized) forms (53:00–1:03:00)

With $$f$$ (a loss) and $$h$$ (a regularizer) convex, compare

$$
\text{(C)}\ \ \min_x f(x)\ \text{s.t.}\ h(x)\le t\qquad\qquad\text{(L)}\ \ \min_x f(x)+\lambda h(x).
$$

Are these equivalent, as papers often assume?

**C to L.** If (C) is **strictly feasible** ($$h(x)<t$$ for some $$x$$), Slater gives strong duality, so KKT is necessary. With multiplier $$\lambda\ge0$$, stationarity says the solution $$x^\star$$ of (C) minimizes

$$
f(x)+\lambda\big(h(x)-t\big),
$$

equivalently minimizes $$f(x)+\lambda h(x)$$ (the constant $$-\lambda t$$ is irrelevant). So $$x^\star$$ solves (L) for some $$\lambda\ge0$$.

**L to C.** Let $$x^\star$$ solve (L) at some $$\lambda\ge0$$. Check KKT for (C) with dual variable $$\lambda$$ and **$$t=h(x^\star)$$**:

- stationarity: $$x^\star$$ minimizes $$f+\lambda(h-t)$$, by definition;
- complementary slackness: $$\lambda(h(x^\star)-t)=0$$, by the choice of $$t$$;
- primal feasibility: $$h(x^\star)\le t$$ holds with equality; dual feasibility: $$\lambda\ge0$$.

KKT is sufficient, so $$x^\star$$ solves (C).

**Conclusion:**

$$
\bigcup_{\lambda\ge0}\{\text{solutions of (L)}\}\ \subseteq\ \bigcup_t\{\text{solutions of (C)}\},\qquad
\bigcup_{t:\ \text{(C) strictly feasible}}\{\text{solutions of (C)}\}\ \subseteq\ \bigcup_{\lambda\ge0}\{\text{solutions of (L)}\}.
$$

A nearly perfect equivalence. When $$h\ge0$$ (e.g. a norm), the only non-strictly-feasible case is $$t=0$$, which corresponds to $$\lambda=\infty$$. Allowing that gives a **perfect** equivalence.

---

### 12.10 Uniqueness in $$\ell_1$$-penalized problems (1:03:00–1:18:50)

> **Theorem.** Let $$f$$ be differentiable and **strictly convex in the fit** (e.g. $$f(u)=\frac12\Vert y-u\Vert_2^2$$, logistic or Poisson loss), $$X\in\mathbb{R}^{n\times p}$$ with **any** $$n,p$$, and $$\lambda>0$$. If the entries of $$X$$ are drawn from a **continuous** distribution, then with probability 1 the problem
>
> $$\min_\beta\ f(X\beta)+\lambda\Vert\beta\Vert_1$$
>
> has a **unique** solution, and it has at most $$\min\{n,p\}$$ nonzero entries.

With $$p=10^6$$ and $$n=10$$ there are at most 10 nonzeros (**saturation** of $$\ell_1$$ regularization). This is uniqueness **without** strict convexity in $$\beta$$ (when $$p>n$$, $$X$$ has a null space).

**Proof.**

**Step 1: KKT (= subgradient optimality, since unconstrained).**

$$
-X^T\nabla f(X\beta)=\lambda s,\qquad s_i\in\begin{cases}\{\operatorname{sign}(\beta_i)\}&\beta_i\ne0\\ [-1,1]&\beta_i=0\end{cases}
$$

**Step 2: The fit $$X\beta$$ is unique.** If two solutions had different fits, their average would have strictly smaller criterion by strict convexity of $$f$$ (in the fit) and convexity of $$\Vert\cdot\Vert_1$$. Hence $$\nabla f(X\beta)$$ and therefore **$$s$$ are unique**.

**Step 3: Equicorrelation set.**

$$
\mathcal E=\{i:\ \lvert X_i^T\nabla f(X\beta)\rvert=\lambda\},
$$

unique, and it contains the support of **every** solution: if $$i\notin\mathcal E$$ then $$\lvert s_i\rvert<1$$, forcing $$\beta_i=0$$.

**Step 4: $$X_{\mathcal E}$$ has linearly independent columns (w.p. 1).** Suppose not: some $$X_i=\sum_{j\in\mathcal E\setminus\{i\}}c_jX_j$$. Since $$s_j^2=1$$ on $$\mathcal E$$,

$$
s_iX_i=\sum_{j\in\mathcal E\setminus\{i\}}a_j\,s_jX_j,\qquad a_j=s_is_jc_j.
$$

Take inner products with $$-\nabla f(X\beta)$$. By KKT every $$s_kX_k^T(-\nabla f)=\lambda$$, so $$\lambda=\lambda\sum_ja_j$$, i.e. $$\sum_ja_j=1$$. So $$s_iX_i$$ lies in the **affine span** of the other signed columns. If $$X$$ has a density, this happens with probability 0: e.g. a generic point lies on the 2D affine span of three other generic points with probability zero. Formal details are in the reference (Tibshirani, 2013).

**Step 5: Uniqueness.** All solutions are zero off $$\mathcal E$$, so restrict to $$\min_{\beta_{\mathcal E}}f(X_{\mathcal E}\beta_{\mathcal E})+\lambda\Vert\beta_{\mathcal E}\Vert_1$$. Since $$X_{\mathcal E}$$ has trivial null space and $$f$$ is strictly convex in the fit, this is **strictly convex** in $$\beta_{\mathcal E}$$, so its solution is unique. Linear independence also gives $$\lvert\mathcal E\rvert\le\min\{n,p\}$$. ∎

Interpretation: $$\ell_1$$-penalized estimators **never select redundant (linearly dependent) features**.

---

### 12.11 Lecture 12 takeaways

- **KKT:** stationarity ($$0\in\partial_xL$$), complementary slackness ($$u_ih_i=0$$), primal and dual feasibility.
- **Always sufficient; necessary under strong duality.** For convex problems with Slater: KKT $$\iff$$ primal–dual optimality. Proofs are one-line chains of (in)equalities.
- KKT generalizes subgradient optimality. Use subgradients, not gradients, in nonconvex stationarity.
- Equality-constrained QP gives the **KKT linear system** $$\begin{bmatrix}Q&A^T\\A&0\end{bmatrix}$$.
- **Water-filling:** KKT reduces the problem to a 1D search for the "water level."
- **SVM:** $$\beta=\sum w_iy_ix_i$$. Support points have $$w_i>0$$; margin points have $$0\le w_i\le C$$; violators have $$w_i=C$$. Non-support points can be screened away.
- **Constrained $$\leftrightarrow$$ penalized forms** are (nearly) equivalent via KKT, with $$t=h(x^\star)$$.
- **$$\ell_1$$ uniqueness:** with continuous features, $$\ell_1$$-penalized GLM-type problems have unique solutions with at most $$\min\{n,p\}$$ nonzeros.

**Coming next (Lecture 13):** uses of duality, conjugate functions, dual norms, and the correspondence between primal and dual solutions.
