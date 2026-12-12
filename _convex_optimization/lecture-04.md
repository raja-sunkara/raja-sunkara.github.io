---
layout: page
title: "Lecture 4: Tight Relaxations and Canonical Problem Forms"
description: "Guest lecture (Sivaraman Balakrishnan): tight convex relaxations (investment problem, PCA via the Fantope), then the LP/QP/SDP/conic hierarchy with diet, basis pursuit, Dantzig selector, lasso, SVM, portfolio and matrix completion examples."
lecture: 4
video: https://www.youtube.com/watch?v=t-sTZsLgQIA
slides: https://www.stat.cmu.edu/~ryantibs/convexopt-F18/lectures/canonical-probs.pdf
---

[&larr; All lectures]({{ '/convex-optimization/' | relative_url }}) · [Video](https://www.youtube.com/watch?v=t-sTZsLgQIA) (~70 min) · [Slides](https://www.stat.cmu.edu/~ryantibs/convexopt-F18/lectures/canonical-probs.pdf)

_Guest lecturer: Sivaraman Balakrishnan (CMU Statistics), teaching from Ryan's slides, with derivations on the board._

### 4.1 Recap (0:00–4:20)

- A convex problem minimizes a convex function subject to convex inequality and affine equality constraints.
- Local minima are global, and the solution set is convex (convex combinations of minimizers are minimizers).
- **First-order optimality** (the most important point from last time): for $$\min f(x)$$ subject to $$x\in C$$ with $$f$$ differentiable, $$x^\star$$ is optimal iff

$$
\nabla f(x^\star)^T(y-x^\star)\ge 0\quad\text{for all } y\in C.
$$

Pictorially, the negative gradient at $$x^\star$$ points out of the set: the angle between $$\nabla f(x^\star)$$ and every $$y-x^\star$$ is acute or right. If $$x^\star$$ is interior (or there are no constraints), this reduces to $$\nabla f(x^\star)=0$$.

- _Student Q:_ "the gradient of what?" Of the **objective** $$f$$ at the point $$x^\star$$, a vector in the same space as $$x$$; nothing is differentiated with respect to the set.
- Problems can be rewritten: eliminate equalities, eliminate inequalities, partially optimize out variables, and so on, obtaining equivalent convex problems.

---

### 4.2 Relaxations (4:20–8:10)

To solve $$\min_{x\in C}f(x)$$ where $$C$$ is nonconvex or complicated, solve instead

$$
\min_{x\in\tilde C}f(x),\qquad \tilde C\supseteq C,\ \tilde C \text{ convex}.
$$

Since the feasible set got bigger, the relaxed optimal value is a **lower bound** on the original one. Sometimes the relaxation is **tight**: the relaxed solution is feasible (hence optimal) for the original problem.

**Relaxing nonaffine equalities.** Consider

$$
\min_x f(x)\ \ \text{s.t.}\ \ g_i(x)\le0,\ \ Ax=b,\ \ h_j(x)=0,\ j=1,\dots,p,
$$

with $$h_j$$ **convex but not affine**. This is nonconvex: the zero set of a convex function need not be convex. The natural relaxation replaces $$h_j(x)=0$$ by $$h_j(x)\le 0$$. In general it is not tight, but sometimes it is.

---

### 4.3 Example: maximum utility (investment) problem (8:10–14:10)

From Boyd & Vandenberghe. An initial budget $$b_0$$. At each period $$t=0,\dots,T$$ we choose to spend $$x_t\ge0$$:

$$
\max_{x,b}\ \sum_{t=0}^T\alpha_t\,u(x_t)\quad\text{s.t.}\quad b_{t+1}=b_t+f(b_t)-x_t,\ \ 0\le x_t\le b_t,\ \ t=0,\dots,T.
$$

- $$u$$ is the **utility** of spending (increasing, concave), $$\alpha_t>0$$ weights each period, and $$f$$ is the **return on investment** (increasing, concave).
- Each period: hold $$b_t$$, earn $$f(b_t)$$, spend $$x_t$$, carry over the rest.

**Problem:** maximizing a concave function is fine, but the equality $$b_{t+1}=b_t+f(b_t)-x_t$$ involves the nonlinear $$f$$, so the constraint set is **not convex**.

**Relaxation:**

$$
b_{t+1}\le b_t+f(b_t)-x_t,
$$

now a convex constraint since $$b_t+f(b_t)-x_t$$ is concave. Interpretation: you are allowed to **throw away money**.

**Why it's tight:** $$u$$ and $$f$$ are increasing, so more money is always better. At the optimum you never throw money away, so every relaxed constraint holds with equality. The relaxed solution is feasible for the original problem, hence optimal.

_Q&A:_ "How do we know in general?" If you solve the relaxation and the solution happens to be feasible for the original problem, the relaxation is tight; nothing fancier.

---

### 4.4 Example: principal component analysis via the Fantope (14:10–28:30)

**Low-rank approximation.** Given $$X\in\mathbb{R}^{n\times d}$$ and $$k<\min(n,d)$$:

$$
\min_R\ \Vert X-R\Vert_F^2\quad\text{s.t.}\quad \operatorname{rank}(R)=k.
$$

($$\Vert\cdot\Vert_F$$ is the Frobenius norm, the entrywise $$\ell_2$$ norm.) When applied to a covariance this is PCA.

**Why nonconvex:** the objective is convex but the rank constraint isn't. Convex combinations of two rank-1 matrices can have rank 2, and convex combinations can also lower the rank (e.g. $$\frac12A+\frac12(-A)=0$$).

**Yet it is solved exactly** by the truncated SVD: if $$X=UDV^T$$, then $$R^\star=U_kD_kV_k^T$$ (top $$k$$ singular values and vectors). It is "one of the most important nonconvex problems we know how to solve." Goal: show it can also be obtained from a convex relaxation.

**Step 1: reformulate with a projection.** PCA is equivalent to

$$
\min_Z\ \Vert X-XZ\Vert_F^2\quad\text{s.t.}\quad Z \text{ is a projection matrix},\ \operatorname{rank}(Z)=k,
$$

with optimum $$Z^\star=V_kV_k^T$$: find the best rank-$$k$$ subspace onto which to project the rows of $$X$$. Still nonconvex.

**Step 2: rewrite the objective.** Expand the square using $$Z=Z^T$$ and $$Z^2=Z$$ (idempotent):

$$
\Vert X-XZ\Vert_F^2=\operatorname{tr}(X^TX)-\operatorname{tr}(X^TXZ),
$$

so minimizing it is equivalent to

$$
\max_Z\ \operatorname{tr}(X^TXZ).
$$

**Step 3: rewrite the constraints.** A projection matrix is symmetric with eigenvalues $$\lambda_i(Z)\in\{0,1\}$$. With eigenvalues in $$\{0,1\}$$, $$\operatorname{rank}(Z)=k\iff\operatorname{tr}(Z)=k$$ (the sum of eigenvalues counts the ones). So the constraint set is

$$
C=\{Z\in\mathbb{S}^d:\ \lambda_i(Z)\in\{0,1\},\ i=1,\dots,d,\ \operatorname{tr}(Z)=k\}.
$$

**Step 4: relax.** The only nonconvex part is $$\lambda_i\in\{0,1\}$$. Relax it to $$\lambda_i\in[0,1]$$, i.e. $$0\preceq Z\preceq I$$. The convex hull is the **Fantope** of order $$k$$:

$$
\mathcal{F}_k=\{Z\in\mathbb{S}^d:\ 0\preceq Z\preceq I,\ \operatorname{tr}(Z)=k\}.
$$

The relaxed problem $$\max_{Z\in\mathcal{F}_k}\operatorname{tr}(X^TXZ)$$ has a **linear** objective and convex (semidefinite) constraints.

_Q&A:_ Symmetry $$Z=Z^T$$ is just a set of linear constraints. "Isn't a projection orthonormal?" We want a **rank-deficient** projection, not a full-rank orthonormal matrix. $$0\preceq Z$$ and $$\lambda_{\max}(Z)\le1$$ together encode all eigenvalues in $$[0,1]$$.

**Tightness:** if the original problem has a unique solution (the top-$$k$$ subspace is unique, i.e. a gap between the $$k$$th and $$(k+1)$$st singular values), the relaxation is tight: $$Z^\star=V_kV_k^T$$. Same reason as the budget example: the optimum never uses an eigen-direction "partially" (strictly between 0 and 1). It uses each direction fully or not at all.

**Why bother?** The convex form makes **regularization** easy to design. E.g. **sparse PCA** (want the leading directions to have many zeros):

$$
\max_{Z\in\mathcal{F}_k}\ \operatorname{tr}(X^TXZ)-\lambda\Vert Z\Vert_1,
$$

which is much easier to reason about than adding a penalty to the nonconvex SVD problem.

---

### 4.5 The hierarchy of canonical problems (28:30–32:20)

$$
\text{LP}\ \subseteq\ \text{QP}\ \subseteq\ \text{SDP}\ \subseteq\ \text{Conic programs}\ \subseteq\ \text{Convex programs}\ \subseteq\ \text{Nonconvex programs}
$$

- **LP:** linear objective, linear constraints. **QP:** convex quadratic objective, linear constraints. **SDP** and **conic** programs: defined below.
- Rough difficulty: off-the-shelf solvers handle **large LPs and QPs** easily. A generic **SDP** without special structure becomes hard beyond a few hundred variables (e.g. ~500), and general conic programs are harder still.
- Most ML problems (SVMs, lasso, basis pursuit, ...) live in the easy LP/QP bubbles. The Fantope problem is an SDP and won't scale to very large instances.
- The nesting (e.g. QPs are SDPs) is proved in the next lecture.

---

### 4.6 Linear programs (32:20–36:40)

**General form:**

$$
\min_x\ c^Tx\quad\text{s.t.}\quad Dx\le d,\ \ Ax=b.
$$

- **Geometry:** the inequalities cut out a **polyhedron** (an intersection of halfspaces). We move as far as possible in the direction $$-c$$ without leaving it. An optimum is often attained at a **vertex**.
- **Standard form:**

$$
\min_x\ c^Tx\quad\text{s.t.}\quad Ax=b,\ \ x\ge 0,
$$

where the only inequalities are componentwise nonnegativity. Convert general to standard by adding **slack variables** $$s\ge0$$ with $$Dx+s=d$$ (and splitting free variables).

- **History:** LPs are central to planning and operations research. Kantorovich, who introduced linear programming, won the Nobel Prize in economics.

{% include figure.liquid loading="eager" path="assets/img/convex-optimization/lecture-04/lp-geometry.svg" class="img-fluid rounded" zoomable=true %}

<div class="caption">An LP in two variables: the feasible polyhedron is an intersection of halfplanes, the dashed lines are level sets of the objective, and the optimum is the vertex farthest along −c.</div>

---

### 4.7 LP example: the diet problem (36:40–39:10)

("Especially important for graduate students.") Food $$j$$ costs $$c_j$$ per unit, $$D_{ij}$$ is the amount of nutrient $$i$$ in food $$j$$, and $$d_i$$ is the minimum required intake of nutrient $$i$$. Choosing amounts $$x_j$$:

$$
\min_x\ c^Tx\quad\text{s.t.}\quad Dx\ge d,\ \ x\ge 0.
$$

Minimize cost subject to meeting all nutrient requirements with nonnegative amounts.

---

### 4.8 LP example: basis pursuit (39:10–45:10)

Given $$X\in\mathbb{R}^{n\times p}$$ with $$p\gg n$$ and $$y\in\mathbb{R}^n$$, the system $$y=X\beta$$ is **underdetermined**, with infinitely many solutions. To make it well posed, look for the **sparsest** one:

$$
\min_\beta\ \Vert\beta\Vert_0\quad\text{s.t.}\quad X\beta=y,\qquad \Vert\beta\Vert_0=\sum_{j=1}^p 1\{\beta_j\ne0\}.
$$

Nonconvex, for the same reason rank is: two 1-sparse vectors can combine into a 2-sparse one.

**Convex relaxation** ($$\ell_0\to\ell_1$$; the $$\ell_1$$ norm is the convex envelope of $$\ell_0$$ on the unit box):

$$
\min_\beta\ \Vert\beta\Vert_1\quad\text{s.t.}\quad X\beta=y.
$$

This is **basis pursuit**: either a convex relaxation of the sparsest-solution problem, or simply "the solution with smallest $$\ell_1$$ norm." It is convex (triangle inequality).

{% include figure.liquid loading="eager" path="assets/img/convex-optimization/lecture-04/basis-pursuit.svg" class="img-fluid rounded" zoomable=true %}

<div class="caption">In two dimensions, the smallest ℓ1 ball meeting the solution line {β: Xβ = y} touches it at a corner, giving a sparse solution, while the smallest ℓ2 ball touches at a dense point.</div>

**It is an LP.** Introduce $$z\in\mathbb{R}^p$$ as proxies for $$\lvert\beta_j\rvert$$:

$$
\min_{\beta,z}\ \mathbf{1}^Tz\quad\text{s.t.}\quad z\ge\beta,\ \ z\ge-\beta,\ \ X\beta=y.
$$

Any feasible $$z$$ satisfies $$z_j\ge\lvert\beta_j\rvert$$. Since we minimize $$\sum_jz_j$$, the optimum sets $$z_j=\lvert\beta_j\rvert$$ exactly, so the two problems are equivalent. Linear objective and linear constraints: an LP.

---

### 4.9 LP example: the Dantzig selector (45:10–50:30)

For noisy regression, $$y\approx X\beta$$, we shouldn't force $$X\beta=y$$ exactly. The lasso is one option; another is the **Dantzig selector**:

$$
\min_\beta\ \Vert\beta\Vert_1\quad\text{s.t.}\quad \Vert X^T(y-X\beta)\Vert_\infty\le\lambda.
$$

**It's an LP:** $$\Vert v\Vert_\infty\le\lambda$$ means $$-\lambda\le v_j\le\lambda$$ for every $$j$$, which is linear in $$\beta$$, and the $$\ell_1$$ objective is handled with the same $$z$$ trick.

**Motivation.** Unconstrained least squares $$\min_\beta\Vert y-X\beta\Vert_2^2$$ sets the gradient to zero: $$X^T(y-X\beta)=0$$, giving $$\hat\beta=(X^TX)^{-1}X^Ty$$ in low dimensions. The Dantzig selector allows that gradient to be nonzero but $$\ell_\infty$$-small, while making $$\Vert\beta\Vert_1$$ small. Statistically, $$X^T(y-X\beta)$$ holds the correlations of each predictor with the residual: stop adding variables once **no predictor is strongly correlated with the residual**.

_Q: How does it compare with the lasso?_ Optimization-wise, the lasso is a QP and the Dantzig selector an LP. Statistically they are nearly identical, with the same kinds of guarantees. Historically, Candès and Tao's Dantzig selector paper kicked off much of high-dimensional theory: people learned how to prove things about the (older) lasso after seeing proofs for the Dantzig selector.

---

### 4.10 Quadratic programs (50:30–57:10)

**Convex QP:**

$$
\min_x\ c^Tx+\frac12x^TQx\quad\text{s.t.}\quad Dx\le d,\ \ Ax=b,
$$

convex iff $$Q\succeq0$$ (the Hessian of the objective). $$Q=0$$ recovers an LP. Also fast to solve in practice.

**Examples:**

- **Least squares:** $$\Vert y-X\beta\Vert_2^2$$ has Hessian $$2X^TX\succeq0$$.
- **Lasso** (constrained form) $$\min_\beta\Vert y-X\beta\Vert_2^2$$ s.t. $$\Vert\beta\Vert_1\le s$$: the $$\ell_1$$ constraint becomes linear constraints by the $$z$$ trick, giving a convex QP.
- **SVM (hinge form)** $$\min_\beta\frac12\Vert\beta\Vert_2^2+C\sum_i[1-y_ix_i^T\beta]_+$$: rewrite with slack variables to get linear inequalities; the quadratic term has Hessian $$I\succeq0$$.

**Portfolio optimization (Markowitz).** Stocks have random returns with mean $$\mu$$ and covariance $$\Sigma$$ (stocks co-move). Choose a nonnegative allocation $$x$$ (no short selling) with budget $$B$$ that trades off high mean return against low volatility:

$$
\max_x\ \mu^Tx-\frac{\gamma}{2}x^T\Sigma x\quad\text{s.t.}\quad \mathbf{1}^Tx=B,\ \ x\ge0.
$$

A convex QP after negating, since $$\Sigma\succeq0$$ (covariances are always PSD). This mean-versus-variance tradeoff produces QPs in many settings.

---

### 4.11 Semidefinite programs (57:10–1:08:00)

**Standard form:**

$$
\min_{X\in\mathbb{S}^n}\ C\bullet X\quad\text{s.t.}\quad A_i\bullet X=b_i,\ i=1,\dots,m,\qquad X\succeq0.
$$

Like an LP in standard form, but over a symmetric **matrix** variable, with "$$x\ge0$$ entrywise" replaced by "$$X\succeq0$$." The inner product is the **trace inner product**:

$$
C\bullet X=\sum_{i,j}C_{ij}X_{ij}=\operatorname{tr}(C^TX),
$$

i.e. string both matrices into long vectors and take their dot product. Objective and equality constraints are linear in $$X$$; the only new ingredient is the semidefinite constraint. (Equivalence with the general/inequality form of SDPs is less obvious.)

_Q&A:_ Why does $$\operatorname{tr}(C^TX)$$ equal the entrywise sum? Each diagonal entry of $$C^TX$$ is a column of $$C$$ dotted with the corresponding column of $$X$$; summing the diagonal sums all entrywise products. Different notations ($$\bullet$$, $$\langle\cdot,\cdot\rangle$$, trace) denote the same linear functional.

**Example already seen:** the Fantope problem has semidefinite constraints $$0\preceq Z\preceq I$$.

**Example: matrix completion / trace-norm minimization.** An unknown matrix $$X$$ is observed through linear measurements

$$
y_i=A_i\bullet X=\operatorname{tr}(A_i^TX),\quad i=1,\dots,m.
$$

In **matrix completion**, each $$A_i$$ has a single one at an observed entry and zeros elsewhere: you see some entries ("this one is 7, that one is 17") and must fill in the rest. There are many completions, so ask for the **lowest-rank** one:

$$
\min_X\ \operatorname{rank}(X)\quad\text{s.t.}\quad A_i\bullet X=y_i,\ i=1,\dots,m.
$$

Nonconvex. The rank is the number of nonzero singular values (an "$$\ell_0$$ norm" of $$\sigma(X)$$), so apply the same $$\ell_0\to\ell_1$$ trick:

$$
\min_X\ \Vert X\Vert_{\mathrm{tr}}=\sum_i\sigma_i(X)\quad\text{s.t.}\quad A_i\bullet X=y_i,\ i=1,\dots,m.
$$

The trace norm equals $$\operatorname{tr}(X)$$ when $$X\succeq0$$. This trace-norm problem **can be written as an SDP**, a non-obvious fact whose proof uses duality (later in the course). It is the matrix analogue of basis pursuit.

---

### 4.12 Conic programs (1:08:00–1:10:25)

$$
\min_x\ c^Tx\quad\text{s.t.}\quad Ax=b,\ \ D(x)+d\in K,
$$

with a linear objective, linear equalities, and a constraint that an affine function of $$x$$ lies in a **closed convex cone** $$K$$.

- $$K=\mathbb{R}^n_+$$ (nonnegative orthant) recovers **LPs**.
- $$K=\mathbb{S}^n_+$$ (PSD cone) recovers **SDPs**.

So conic programs generalize both by phrasing inequality constraints as cone membership. ("I thought hard and couldn't think of a good example of a conic program that's not an SDP," though they exist, e.g. via other cones.) The remaining nesting arguments are left to Ryan's next lecture.

---

### 4.13 Lecture 4 takeaways

- **Relaxations** enlarge the feasible set and give lower bounds. They are **tight** when the relaxed optimum is feasible for the original problem (e.g. "never throw away money," "never use an eigen-direction partially").
- **PCA** is a famous solvable nonconvex problem, and it equals a convex program over the **Fantope** when the top-$$k$$ subspace is unique. The convex form makes regularization (sparse PCA) natural.
- **Hierarchy:** LP $$\subseteq$$ QP $$\subseteq$$ SDP $$\subseteq$$ conic $$\subseteq$$ convex. LPs and QPs are easy at scale; SDPs are much harder.
- LP examples: diet, **basis pursuit** ($$\ell_1$$ relaxation of sparsest solution, made linear with $$z\ge\pm\beta$$), **Dantzig selector**.
- QP examples: least squares, lasso, SVM, **Markowitz portfolio**.
- SDPs replace $$x\ge0$$ by $$X\succeq0$$ with the trace inner product. **Matrix completion** relaxes rank to the trace norm.
- **Conic programs** unify LPs ($$K=\mathbb{R}^n_+$$) and SDPs ($$K=\mathbb{S}^n_+$$).

**Coming next (Lecture 5):** finishing the hierarchy (second-order cone programs, why QP $$\subseteq$$ SDP), then gradient descent.
