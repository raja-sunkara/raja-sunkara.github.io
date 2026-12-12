---
layout: page
title: "Lecture 13: Duality Uses and Correspondences"
description: "Uses of duality (duality gap, recovering primal from dual solutions), dual norms and generalized Hölder, conjugate functions and their properties, the lasso dual, conjugates in dual derivations, shifting linear maps, and practical subtleties."
lecture: 13
video: https://www.youtube.com/watch?v=wzoXSnI7TjI
slides: https://www.stat.cmu.edu/~ryantibs/convexopt-F18/lectures/dual-corres.pdf
---

[&larr; All lectures]({{ '/convex-optimization/' | relative_url }}) · [Video](https://www.youtube.com/watch?v=wzoXSnI7TjI) (~77 min) · [Slides](https://www.stat.cmu.edu/~ryantibs/convexopt-F18/lectures/dual-corres.pdf)

### 13.1 Recap: KKT (3:50–7:40)

This is the last lecture of the duality-theory unit. Duality returns later with **dual methods** (dual decomposition, ADMM) and interior-point methods. For $$\min f$$ s.t. $$h_i\le0$$, $$\ell_j=0$$, the KKT conditions are:

- **stationarity:** $$x$$ minimizes $$L(\cdot,u,v)$$, i.e. $$0\in\partial_x\big(f+\sum u_ih_i+\sum v_j\ell_j\big)$$;
- **complementary slackness:** $$u_ih_i(x)=0$$;
- **primal and dual feasibility.**

They are always sufficient and are necessary under strong duality. For convex problems with Slater's condition, they **completely characterize** solutions.

---

### 13.2 Use 1: the duality gap (7:40–10:00)

For primal feasible $$x$$ and dual feasible $$(u,v)$$, the **duality gap** $$f(x)-g(u,v)$$ bounds both suboptimalities:

$$
f(x)-f^\star\le f(x)-g(u,v),\qquad g^\star-g(u,v)\le f(x)-g(u,v).
$$

This is the only rigorous stopping rule we have so far: if an algorithm keeps feasible primal and dual iterates, stop when the gap is below $$\epsilon$$. It reappears in interior-point methods.

---

### 13.3 Use 2: solving the primal via the dual (10:00–21:00)

Given a dual solution $$(u^\star,v^\star)$$, **stationarity** says any primal solution $$x^\star$$ solves

$$
\min_x\ f(x)+\sum_iu_i^\star h_i(x)+\sum_jv_j^\star\ell_j(x).
$$

This is **unconstrained**, so it's often tractable (for the same reason computing the dual is). If it has a **unique** solution, that **is** the primal solution. With multiple minimizers, not all need be primal solutions (complementary slackness must also hold), but this still often yields a useful characterization. Practical upshot: sometimes the dual is easier, so solve it and read off the primal.

**Example (B&V; a preview of dual decomposition).** With each $$f_i$$ smooth and strictly convex and $$x_i\in\mathbb{R}$$:

$$
\min_x\ \sum_{i=1}^nf_i(x_i)\quad\text{s.t.}\quad a^Tx=b.
$$

The criterion **separates** across coordinates; only the single equality constraint couples them. With dual variable $$v$$:

$$
g(v)=\min_x\ \sum_if_i(x_i)+v(b-a^Tx)=bv+\sum_i\min_{x_i}\big\{f_i(x_i)-a_ivx_i\big\}=bv-\sum_if_i^*(a_iv),
$$

where $$f_i^*$$ is the **conjugate** (defined below): the minimization separates over $$i$$. The dual $$\max_v\ bv-\sum_if_i^*(a_iv)$$ is a **univariate** convex problem, easy to solve by bisection, golden-section search, even a grid. Given $$v^\star$$, each $$x_i^\star$$ solves the univariate problem $$\min_{x_i}f_i(x_i)-a_iv^\star x_i$$, i.e. $$f_i'(x_i^\star)=a_iv^\star$$. The minimizer is unique by strict convexity, so it is the primal solution.

---

### 13.4 Dual norms (21:00–29:50)

For a norm $$\Vert\cdot\Vert$$, the **dual norm** is

$$
\Vert x\Vert_*=\max_{\Vert z\Vert\le1}z^Tx,
$$

the support function of the unit ball.

**Generalized Hölder inequality:** $$\lvert z^Tx\rvert\le\Vert z\Vert\,\Vert x\Vert_*$$. _Proof:_ with $$y=z/\Vert z\Vert$$, $$\lvert y^Tx\rvert\le\max_{\Vert w\Vert\le1}w^Tx=\Vert x\Vert_*$$ (the unit ball is symmetric, so the absolute value doesn't matter); multiply through by $$\Vert z\Vert$$.

**Examples:**

- $$\ell_p$$ norm: dual is $$\ell_q$$ with $$1/p+1/q=1$$. **$$\ell_2$$ is self-dual** (Hölder becomes Cauchy–Schwarz), and **$$\ell_1$$ and $$\ell_\infty$$ are dual to each other**.
- Matrices: the dual of the **trace norm** $$\sum_i\sigma_i(X)$$ is the **operator norm** $$\sigma_1(X)$$, the matrix analogue of the $$\ell_1$$/$$\ell_\infty$$ pair.
- **The dual of the dual norm is the original norm**: e.g. the dual of $$\ell_\infty$$ is $$\ell_1$$, and the dual of the operator norm is the trace norm. (The proof is on the slides; skipped.)

{% include figure.liquid loading="eager" path="assets/img/convex-optimization/lecture-13/dual-norms.svg" class="img-fluid rounded" zoomable=true %}

<div class="caption">Unit balls of the ℓ1 norm (red) and its dual, the ℓ∞ norm (blue), plus the self-dual ℓ2 ball. The ℓ1 norm of x is the largest inner product of x with a point in the ℓ∞ ball, attained here at a corner.</div>

---

### 13.5 Conjugate functions (29:50–40:40)

For any $$f:\mathbb{R}^n\to\mathbb{R}$$, its **conjugate** (convex conjugate, or **Legendre transform** when $$f$$ is differentiable) is

$$
f^*(y)=\max_x\ y^Tx-f(x).
$$

(Notation: an asterisk for conjugates, a star for optimal values.) Geometrically, $$f^*(y)$$ is the **largest gap** between the linear function $$y^Tx$$ and $$f$$. The line with slope $$y$$ and intercept $$-f^*(y)$$ supports $$f$$ from below.

**$$f^*$$ is always convex**, even if $$f$$ isn't: for each $$x$$, $$y\mapsto y^Tx-f(x)$$ is affine in $$y$$, and a pointwise max of affine functions is convex. (This is the same reason the dual function is concave.)

**Properties:**

- **Fenchel's inequality:** $$f(x)+f^*(y)\ge x^Ty$$ for all $$x,y$$, since $$f^*(y)\ge y^Tx-f(x)$$ for any particular $$x$$.
- **Biconjugate:** $$f^{**}\le f$$ always. If $$f$$ is **closed** (all sublevel sets closed, true of almost every convex function you'll meet) and convex, then $$f^{**}=f$$.
- **Subgradients:** for closed convex $$f$$,

$$
x\in\partial f^*(y)\iff y\in\partial f(x)\iff f(x)+f^*(y)=x^Ty.
$$

One direction follows from the definition (the maximizing $$x$$ in $$f^*(y)$$ satisfies $$0\in\partial f(x)-y$$); the other then follows by symmetry using $$f^{**}=f$$.

- **Differentiable case:** if $$f$$ and $$f^*$$ are differentiable, then $$x=\nabla f^*(y)\iff y=\nabla f(x)$$, so **$$\nabla f$$ and $$\nabla f^*$$ are inverse maps**.
- **Separable sums:** if $$f(u,v)=f_1(u)+f_2(v)$$, then $$f^*(w,z)=f_1^*(w)+f_2^*(z)$$.

{% include figure.liquid loading="eager" path="assets/img/convex-optimization/lecture-13/conjugate.svg" class="img-fluid rounded" zoomable=true %}

<div class="caption">Left: the conjugate at slope y is the largest vertical gap between the line yx and f, so the shifted line yx − f*(y) supports f from below. Right: computing the conjugate twice numerically turns a nonconvex f into its convex envelope f**, which lies below f.</div>

---

### 13.6 Examples of conjugates (40:40–49:10)

**Convex quadratic**, $$f(x)=\frac12x^TQx$$ with $$Q\succ0$$. The objective $$y^Tx-\frac12x^TQx$$ is strictly concave. Setting the gradient $$y-Qx=0$$ gives $$x=Q^{-1}y$$, and

$$
f^*(y)=y^TQ^{-1}y-\frac12y^TQ^{-1}y=\frac12y^TQ^{-1}y.
$$

So the conjugate replaces $$Q$$ with $$Q^{-1}$$. Fenchel gives a non-trivial inequality: $$\frac12x^TQx+\frac12y^TQ^{-1}y\ge x^Ty$$. Conjugating again returns $$Q$$, consistent with $$f^{**}=f$$.

**Indicator function**, $$f=I_C$$:

$$
I_C^*(y)=\max_{x\in C}y^Tx,
$$

the **support function** of $$C$$ (hence the earlier notation $$I_C^*$$). For $$C$$ closed and convex, the conjugate of the support function is $$I_C$$ again ("no calculation necessary").

**Norm**, $$f(x)=\Vert x\Vert$$:

$$
f^*(y)=I_{\{z:\ \Vert z\Vert_*\le1\}}(y),
$$

the indicator of the **dual-norm unit ball**. Slick proof: $$\Vert x\Vert=\max_{\Vert z\Vert_*\le1}z^Tx$$ (dual of the dual), so the norm is a support function, and the conjugate of a support function is the indicator. Likewise the conjugate of the dual norm is the indicator of the primal unit ball.

---

### 13.7 Example: the lasso dual (49:10–1:06:30)

The penalized lasso

$$
\min_\beta\ \frac12\Vert y-X\beta\Vert_2^2+\lambda\Vert\beta\Vert_1
$$

has **no constraints**, so its dual function is the constant $$\min_\beta L=f^\star$$: useless. This is true of any unconstrained problem.

**Trick: reparametrize with auxiliary variables.** Introduce $$z=X\beta$$:

$$
\min_{\beta,z}\ \frac12\Vert y-z\Vert_2^2+\lambda\Vert\beta\Vert_1\quad\text{s.t.}\quad z=X\beta.
$$

The problem is unchanged, but now there's a constraint and a non-trivial dual. With multiplier $$u$$:

$$
g(u)=\min_{\beta,z}\ \frac12\Vert y-z\Vert_2^2+\lambda\Vert\beta\Vert_1+u^T(z-X\beta).
$$

The $$z$$ and $$\beta$$ terms separate.

- **$$z$$-part** (a quadratic): $$z-y+u=0$$, so $$z=y-u$$, with value

$$
\frac12\Vert u\Vert_2^2+u^T(y-u)=\frac12\Vert y\Vert_2^2-\frac12\Vert y-u\Vert_2^2.
$$

- **$$\beta$$-part** via conjugates:

$$
\min_\beta\ \lambda\Vert\beta\Vert_1-u^TX\beta=-\lambda\max_\beta\Big\{\Big(\frac{X^Tu}{\lambda}\Big)^T\beta-\Vert\beta\Vert_1\Big\}=-\lambda\,I_{\{\Vert v\Vert_\infty\le1\}}\Big(\frac{X^Tu}{\lambda}\Big),
$$

the conjugate of the $$\ell_1$$ norm is the indicator of the $$\ell_\infty$$ ball. (No subgradient calculations needed.)

So $$g(u)=\frac12\Vert y\Vert_2^2-\frac12\Vert y-u\Vert_2^2$$ if $$\Vert X^Tu\Vert_\infty\le\lambda$$, and $$-\infty$$ otherwise. The implicit constraint becomes explicit. Dropping the constant and flipping max to min gives the **lasso dual**:

$$
\min_u\ \Vert y-u\Vert_2^2\quad\text{s.t.}\quad\Vert X^Tu\Vert_\infty\le\lambda.
$$

- **Strong duality** holds (convex primal with no inequality constraints, so Slater holds trivially). **But** the transformed dual's optimal value is **not** $$f^\star$$: it has the same solutions, not the same value. Be careful computing duality gaps.
- **Primal–dual relationship** (stationarity in $$z$$): $$z=y-u$$ and $$z=X\beta$$, so

$$
X\hat\beta=y-\hat u.
$$

**The dual solution is the lasso residual.**

- **Geometry:** the dual is the **projection of $$y$$ onto the polyhedron** $$\{u:\Vert X^Tu\Vert_\infty\le\lambda\}$$. Projections onto convex sets are **nonexpansive**, so $$\Vert\hat u(y)-\hat u(y')\Vert_2\le\Vert y-y'\Vert_2$$, and hence the lasso fit $$X\hat\beta=y-\hat u$$ is also a Lipschitz function of $$y$$ (it equals the residual of a projection). That is a non-trivial perturbation result "for free" from the dual.

{% include figure.liquid loading="eager" path="assets/img/convex-optimization/lecture-13/lasso-dual.svg" class="img-fluid rounded" zoomable=true %}

<div class="caption">The lasso dual for a 2 × 3 design: the shaded polyhedron {u : |X_jᵀu| ≤ λ for all j} is cut out by pairs of parallel lines, the dual solution û is the Euclidean projection of y onto it, and the dashed segment from û to y is the lasso fit Xβ̂ = y − û.</div>

---

### 13.8 Why conjugates appear in duals (1:06:30–1:11:55)

Negating the conjugate's definition,

$$
-f^*(u)=\min_x\ f(x)-u^Tx,
$$

exactly the kind of piece that appears when minimizing a Lagrangian.

**General recipe.** For $$\min_x f(x)+g(x)$$, rewrite it as $$\min_{x,z}f(x)+g(z)$$ s.t. $$x=z$$. With multiplier $$u$$, $$L=f(x)+g(z)+u^T(z-x)$$, and minimizing gives

$$
\text{dual:}\quad\max_u\ -f^*(u)-g^*(-u).
$$

Special cases:

- **Constraints** ($$g=I_C$$): the dual is $$\max_u -f^*(u)-I_C^*(-u)$$ (the support function of $$C$$).
- **Norm penalty** ($$g=\Vert\cdot\Vert$$): the dual is $$\max_u -f^*(u)$$ s.t. $$\Vert u\Vert_*\le1$$. The lasso is an instance.

**Shifting linear maps.** For $$\min_x f(x)+g(Ax)$$, if $$g\circ A$$ is awkward (e.g. $$g$$ nonsmooth and $$A$$ unstructured), substitute $$z=Ax$$. The dual becomes

$$
\max_u\ -f^*(A^Tu)-g^*(-u),
$$

so $$A$$ now composes with $$f^*$$ instead of $$g$$. If that's smooth, more algorithms apply.

(Dual cones, relevant to conic programming, were skipped.)

---

### 13.9 Subtleties and the dual of the dual (1:11:55–1:17:19)

1. **Transforming the dual changes its optimal value.** Partially solving, turning a max into a min, or dropping constants keeps the _solutions_ but changes the _value_. If you compute a duality gap with the transformed dual you get no guarantee. This is a common source of bugs.
2. **Reparametrizations are not unique.** For the lasso you could instead substitute inside the penalty, giving a different-looking (but equivalent, by strong duality) dual involving $$(X^TX)^{-1}$$: less appealing. There's an art here; try several and keep the nicest.
3. **Dual of the dual is the primal.** For $$\min f(x)$$ s.t. $$Ax=b$$, $$Gx\le h$$ with $$f$$ closed and convex, a direct calculation using only $$f^{**}=f$$ shows the dual of the dual is the primal. More generally this holds when the criterion and inequality constraint functions are closed and convex, but the proof is non-trivial (see Rockafellar's bifunctions). So there's no infinite chain of new insights: the second dual brings you back.

---

### 13.10 Lecture 13 takeaways

- **Duality gap** $$f(x)-g(u,v)$$ bounds primal and dual suboptimality: a rigorous stopping rule.
- **Primal from dual:** minimize the Lagrangian at $$(u^\star,v^\star)$$; if the minimizer is unique, it is $$x^\star$$. Separable problems with one coupling constraint get a univariate dual.
- **Dual norm** $$\Vert x\Vert_*=\max_{\Vert z\Vert\le1}z^Tx$$, with Hölder $$\lvert z^Tx\rvert\le\Vert z\Vert\Vert x\Vert_*$$. Pairs: $$\ell_p$$/$$\ell_q$$, $$\ell_1$$/$$\ell_\infty$$, $$\ell_2$$ self-dual, trace/operator. The dual of the dual is the original.
- **Conjugate** $$f^*(y)=\max_xy^Tx-f(x)$$ is always convex; Fenchel's inequality; $$f^{**}=f$$ for closed convex $$f$$; $$x\in\partial f^*(y)\iff y\in\partial f(x)$$, so gradients are inverse maps.
- Conjugates: quadratic gives $$Q^{-1}$$; indicator gives support function; norm gives the indicator of the dual-norm ball.
- **Lasso dual:** $$\min_u\Vert y-u\Vert_2^2$$ s.t. $$\Vert X^Tu\Vert_\infty\le\lambda$$. The dual solution is the residual, the problem is a projection, and the lasso fit is nonexpansive in $$y$$.
- Duals of $$f+g$$ are $$\max -f^*(u)-g^*(-u)$$; duality can **move a linear map** from one function to the other. Beware transformed duals when checking gaps.

**Coming next (Lecture 14):** the second-order methods unit, starting with Newton's method.
