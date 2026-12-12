---
layout: page
title: "Lecture 3: Convexity II: Optimization Basics"
description: "Composition rules, convex optimization terminology, convex solution sets and uniqueness, lasso and SVM examples, first-order optimality, and equivalent problem transformations."
lecture: 3
video: https://www.youtube.com/watch?v=FVTz53nPVxA
slides: https://www.stat.cmu.edu/~ryantibs/convexopt-F18/lectures/convex-opt.pdf
---

[&larr; All lectures]({{ '/convex-optimization/' | relative_url }}) · [Video](https://www.youtube.com/watch?v=FVTz53nPVxA) (~80 min) · [Slides](https://www.stat.cmu.edu/~ryantibs/convexopt-F18/lectures/convex-opt.pdf)

### 3.1 Correction: converses of the hyperplane theorems (5:00–8:00)

Last time Ryan misspoke about converses. Two sets with a separating hyperplane can obviously be nonconvex, so "separable + open/closed $$\Rightarrow$$ convex" is false. The correct statements:

- **Separating hyperplane converse (less interesting):** if $$C,D$$ are convex, one open and one closed, and a separating hyperplane exists, then they are **disjoint**.
- **Supporting hyperplane converse (more interesting):** if $$C$$ is **closed**, has **nonempty interior**, and has a supporting hyperplane at **every** boundary point, then $$C$$ is **convex**.

See B&V §2.5.

---

### 3.2 Composition rules (8:00–18:00)

**Affine composition.** If $$f$$ is convex, then $$g(x)=f(Ax+b)$$ is convex. Very useful: it spares you the chain rule entirely.

**General scalar composition.** For $$f=h\circ g$$ with $$g:\mathbb{R}^n\to\mathbb{R}$$ and $$h:\mathbb{R}\to\mathbb{R}$$:

- $$f$$ is convex if $$h$$ is convex and **nondecreasing** and $$g$$ is convex;
- $$f$$ is convex if $$h$$ is convex and **nonincreasing** and $$g$$ is concave;
- $$f$$ is concave if $$h$$ is concave and nondecreasing and $$g$$ is concave;
- $$f$$ is concave if $$h$$ is concave and nonincreasing and $$g$$ is convex.

(Monotonicity is essential: composing two convex functions is not convex in general. Monotonicity is understood for the extended-value extension of $$h$$.)

**How to remember them: the 1D chain rule.** With $$n=1$$ and everything twice differentiable,

$$
f'(x)=h'(g(x))\,g'(x),\qquad f''(x)=h''(g(x))\,g'(x)^2 + h'(g(x))\,g''(x).
$$

- Rule 1: $$h''\ge0$$ and $$g'^2\ge0$$, so the first term is $$\ge 0$$. $$g$$ convex gives $$g''\ge 0$$, and $$h$$ nondecreasing gives $$h'\ge0$$, so the second term is $$\ge0$$. Hence $$f''\ge0$$.
- Rule 2: the first term is again $$\ge 0$$; now $$g''\le 0$$ and $$h'\le 0$$, so their product is $$\ge0$$.
- The concave rules follow the same way with signs flipped.

The rules hold without differentiability and for $$g$$ on $$\mathbb{R}^n$$; this calculation is just a mnemonic.

**Vector composition.** For $$f(x)=h(g_1(x),\dots,g_k(x))$$ with $$h:\mathbb{R}^k\to\mathbb{R}$$, the same four rules hold with monotonicity of $$h$$ required **in each argument**. E.g. $$f$$ is convex if $$h$$ is convex and nondecreasing in each argument and each $$g_i$$ is convex.

**Example: log-sum-exp.** $$g(x)=\log\big(\sum_{i=1}^k e^{a_i^Tx+b_i}\big)$$ is a smooth approximation of $$\max_i(a_i^Tx+b_i)$$ (bounded above and below by it up to constants). Proof of convexity:

**Step 1.** By the affine rule it suffices to show $$f(x)=\log\big(\sum_{i=1}^n e^{x_i}\big)$$ is convex; no matrices to carry through the chain rule.

**Step 2.** Compute the Hessian: with $$p_i=e^{x_i}/\sum_j e^{x_j}$$,

$$
\nabla^2 f(x)=\operatorname{diag}(p)-pp^T.
$$

**Step 3.** This matrix is **diagonally dominant**: the diagonal entry $$p_i-p_i^2=p_i(1-p_i)=p_i\sum_{j\ne i}p_j$$ equals the sum of absolute off-diagonal entries in its row. A symmetric diagonally dominant matrix with nonnegative diagonal is PSD, so $$f$$ is convex by the second-order characterization. (Strict diagonal dominance would give positive definiteness.)

**Challenge example.** Is

$$
f(x)=\max\Big\{\log\Big(\frac{1}{(a^Tx+b)^7}\Big),\ \Vert Ax+b\Vert_1^5\Big\}
$$

convex? Ryan leaves it as a challenge ("hint: it is"). Sketch: the first term is $$-7\log(a^Tx+b)$$, the negative of a concave function of an affine map, so convex. In the second, $$\Vert Ax+b\Vert_1$$ is convex and nonnegative and $$t\mapsto t^5$$ is convex and nondecreasing on $$t\ge 0$$, so the composition is convex. The pointwise max of convex functions is convex.

---

### 3.3 Optimization terminology (18:00–28:00)

The convex problem:

$$
\min_{x\in D}\ f(x)\quad\text{subject to}\quad g_i(x)\le 0,\ i=1,\dots,m,\qquad Ax=b,
$$

with $$f$$ (criterion/objective) and $$g_i$$ (inequality constraint functions) convex.

- **Feasible:** $$x\in D$$, $$g_i(x)\le0$$ for all $$i$$, $$Ax=b$$.
- **Optimal value** $$f^\star$$: the minimum (infimum) of $$f$$ over feasible points.
- **Solution / optimal / minimizer:** feasible $$x$$ with $$f(x)=f^\star$$.
- **$$\epsilon$$-suboptimal:** feasible $$x$$ with $$f(x)\le f^\star+\epsilon$$.
- **Active constraint:** $$g_i$$ is active at a feasible $$x$$ if $$g_i(x)=0$$ (rather than $$<0$$).
- A **concave maximization** problem $$\max f(x)$$ with $$f$$ concave and the same constraint types is also called a convex problem; it is equivalent to minimizing $$-f$$ (same solutions, negated optimal value).

> **Q: Why must equality constraints be affine?** A student's answer: an equality $$h(x)=0$$ is the same as the pair of inequalities $$h(x)\le 0$$ and $$-h(x)\le 0$$. For these to be convex inequality constraints we need both $$h$$ and $$-h$$ convex, i.e. $$h$$ both convex and concave, so $$h$$ must be **affine**.

**Footnote: solutions need not exist.** $$f(x)=e^{-x}$$ is convex on $$\mathbb{R}$$ with $$f^\star=0$$, but no $$x$$ attains it. Existence theory (see Rockafellar) is mostly ignored in this course; the problems we study will have solutions.

---

### 3.4 Solution sets and uniqueness (28:00–32:20)

> **Property 1.** For a convex problem, the solution set $$X_{\mathrm{opt}}$$ is a **convex set** (possibly empty).

_Proof._ Let $$x,y$$ be solutions and $$0\le t\le1$$.

- $$tx+(1-t)y\in D$$ since $$D$$ is an intersection of convex sets.
- $$g_i(tx+(1-t)y)\le tg_i(x)+(1-t)g_i(y)\le 0$$ by convexity of each $$g_i$$.
- $$A(tx+(1-t)y)=tb+(1-t)b=b$$ by linearity.
- $$f(tx+(1-t)y)\le tf(x)+(1-t)f(y)=tf^\star+(1-t)f^\star=f^\star$$.

Nothing feasible can be below $$f^\star$$, so the value equals $$f^\star$$ and $$tx+(1-t)y$$ is a solution. ∎

For a nonconvex function with two separated minimizers, the solution set (two points) is not convex.

> **Property 2.** If $$f$$ is **strictly convex**, the solution is **unique** (if it exists; $$e^{-x}$$ is strictly convex with no minimizer).

_Proof._ If $$x\ne y$$ were both solutions, then for $$0<t<1$$ strict convexity gives $$f(tx+(1-t)y)<tf(x)+(1-t)f(y)=f^\star$$ at a feasible point, which is impossible. ∎

---

### 3.5 Example: the lasso (32:20–42:15)

Constrained form:

$$
\min_{\beta\in\mathbb{R}^p}\ \Vert y-X\beta\Vert_2^2\quad\text{subject to}\quad \Vert\beta\Vert_1\le s.
$$

(The penalized form $$\Vert y-X\beta\Vert_2^2+\lambda\Vert\beta\Vert_1$$ from Lecture 1 is equivalent, as duality/KKT will show later.)

- **Convex?** Yes. The criterion is a convex quadratic ($$Q=X^TX\succeq 0$$), or equally a sum of squares composed with an affine map. The constraint $$g(\beta)=\Vert\beta\Vert_1-s\le 0$$ is a norm minus a constant. There are no equality constraints.
- **Feasible set:** the $$\ell_1$$ ball of radius $$s$$ (domains are all of $$\mathbb{R}^p$$).
- **Unique when $$n\ge p$$ and $$X$$ has full column rank?** (Surprisingly few hands went up.) Expand

$$
\Vert y-X\beta\Vert_2^2=\beta^TX^TX\beta-2y^TX\beta+y^Ty,\qquad \nabla^2=2X^TX.
$$

$$X^TX\succ 0$$ iff $$X^TX$$ is invertible iff $$X$$ has linearly independent columns. Then the criterion is strictly convex and the solution is **unique**. This holds even without the constraint (ordinary regression is well-defined).

- **What if $$p>n$$?** Then $$X^TX$$ cannot be invertible ($$X$$ has a nontrivial null space), so there is no strict convexity, and nothing we know yet guarantees uniqueness. _Preview:_ using the KKT conditions plus basic probability, if $$X$$ has entries drawn from any continuous distribution, the lasso solution is unique **with probability one**, even with $$p=10^6$$ and $$n=10$$.
- **Exercise:** how do the answers change if the squared loss is replaced by the **Huber loss**, quadratic on $$[-\delta,\delta]$$ and linear outside (more robust to outliers)? It is still convex.

---

### 3.6 Example: support vector machines (42:15–51:10)

Data $$(x_i,y_i)$$ with $$y_i\in\{-1,+1\}$$, possibly not linearly separable. The SVM fits the hyperplane $$x^T\beta+\beta_0=0$$:

$$
\min_{\beta,\beta_0,\xi}\ \frac{1}{2}\Vert\beta\Vert_2^2+C\sum_{i=1}^n\xi_i
\quad\text{subject to}\quad \xi_i\ge 0,\ \ y_i(x_i^T\beta+\beta_0)\ge 1-\xi_i,\ \ i=1,\dots,n.
$$

The **slack variables** $$\xi_i$$ ("Ryan can never remember which Greek letter this is") are nonzero when point $$i$$ violates the margin, allowing overlap. The $$\frac12\Vert\beta\Vert_2^2$$ term corresponds to maximizing the margin.

- **Convex?** Yes. The criterion is a quadratic plus a linear term. All constraints are linear: $$-\xi_i\le0$$ and $$1-\xi_i-y_i(x_i^T\beta+\beta_0)\le 0$$. Linear functions are both convex and concave, so they can always be rearranged into "convex $$\le 0$$."
- **Is $$(\beta,\beta_0,\xi)$$ unique?** We can't conclude it: the criterion is **linear** in $$\xi$$ (and doesn't involve $$\beta_0$$), so it is not strictly convex.
- **Is $$\beta$$ alone unique? Yes.** (A student proposed a geometric counterexample; Ryan proves uniqueness instead.) Suppose $$(\beta,\beta_0,\xi)$$ and $$(\tilde\beta,\tilde\beta_0,\tilde\xi)$$ are both solutions with $$\beta\ne\tilde\beta$$. Their midpoint is feasible (convexity). The term $$C\sum_i\xi_i$$ is linear, so it averages exactly, while $$\frac12\Vert\cdot\Vert_2^2$$ is **strictly convex in $$\beta$$**, so it is strictly below the average. Then the midpoint has criterion strictly less than $$f^\star$$, a contradiction.

---

### 3.7 Local = global, and general forms (51:10–54:25)

Recall from Lecture 1: for convex problems, **locally optimal implies globally optimal**.

**Abstract form.** Any problem can be written as

$$
\min_x f(x)\quad\text{subject to}\quad x\in C,
$$

where $$C$$ is the feasible set. For a convex problem, $$C=\bigcap_i\{x:g_i(x)\le 0\}\cap\{x:Ax=b\}$$ is an intersection of sublevel sets of convex functions and an affine space, so it is **convex**.

**Unconstrained form.** Allowing infinite values, the problem is equivalent to

$$
\min_x\ f(x)+I_C(x),
$$

with $$I_C$$ the indicator of $$C$$. So "unconstrained" is also fully general, though not always useful.

---

### 3.8 First-order optimality condition (54:25–1:03:15)

> **Theorem.** For $$\min_x f(x)$$ subject to $$x\in C$$, with $$f$$ convex and **differentiable**, a feasible point $$x$$ is optimal if and only if
>
> $$\nabla f(x)^T(y-x)\ \ge\ 0\quad\text{for all } y\in C.$$

**Intuition.** $$y-x$$ points from $$x$$ toward any other feasible point. The condition says the gradient makes a nonnegative inner product with every such direction, so moving toward any feasible point can only increase $$f$$ to first order. Equivalently, $$-\nabla f(x)$$ points "out of" the set.

{% include figure.liquid loading="eager" path="assets/img/convex-optimization/lecture-03/first-order-optimality.svg" class="img-fluid rounded" zoomable=true %}

<div class="caption">Minimizing a distance-type objective over an ellipse: at the constrained optimum the negative gradient points out of the set, so every feasible direction y − x* makes a nonnegative inner product with the gradient.</div>

**Unconstrained case ($$C=\mathbb{R}^n$$): reduces to $$\nabla f(x)=0$$.** Since $$y-x$$ ranges over all of $$\mathbb{R}^n$$, we have $$\nabla f(x)^Ta\ge0$$ for all $$a$$. Applying it to $$a$$ and $$-a$$ gives $$\nabla f(x)^Ta=0$$ for all $$a$$, and taking $$a=e_1,\dots,e_n$$ shows $$\nabla f(x)=0$$. In 1D this is the high-school $$f'(x)=0$$.

**Example: quadratic minimization** (mentioned briefly). $$\min_x \frac12x^TQx+b^Tx+c$$ with $$Q\succeq 0$$: the condition is $$Qx+b=0$$.

- $$Q\succ 0$$: unique solution $$x=-Q^{-1}b$$.
- $$Q$$ singular and $$b\notin\operatorname{col}(Q)$$: no solution.
- $$Q$$ singular and $$b\in\operatorname{col}(Q)$$: infinitely many solutions.

**Example: equality-constrained minimization (Lagrange multipliers).** For $$\min f(x)$$ subject to $$Ax=b$$, the condition says $$\nabla f(x)^T(y-x)\ge0$$ for all $$y$$ with $$Ay=b$$. Feasible directions $$v=y-x$$ fill the null space of $$A$$, which is closed under negation, so

$$
\nabla f(x)^Tv=0\ \ \text{for all } v\in\operatorname{null}(A)\iff \nabla f(x)\in\operatorname{null}(A)^\perp=\operatorname{row}(A).
$$

So $$\nabla f(x)=-A^Tu$$ for some $$u$$, i.e.

$$
\nabla f(x)+A^Tu=0\quad\text{for some } u,
$$

the **Lagrange multiplier condition**. It will be vastly generalized by the KKT conditions.

**Example: projection onto a convex set** (skipped; on slides). Applying the condition to $$\min_x\Vert a-x\Vert_2^2$$ subject to $$x\in C$$ gives the variational characterization $$(a-x)^T(y-x)\le 0$$ for all $$y\in C$$.

---

### 3.9 Partial optimization (1:03:15–1:07:35)

If $$f(x,y)$$ is jointly convex and $$C$$ is convex, then $$g(x)=\min_{y\in C}f(x,y)$$ is convex (Lecture 2). Consequently you can **minimize out some variables** of a convex problem and keep a convex problem. For example,

$$
\min_{x_1,x_2} f(x_1,x_2)\ \ \text{s.t.}\ \ g_1(x_1)\le0,\ g_2(x_2)\le0
\quad\Longleftrightarrow\quad
\min_{x_1}\tilde f(x_1)\ \ \text{s.t.}\ \ g_1(x_1)\le 0,
$$

with $$\tilde f(x_1)=\min\{f(x_1,x_2): g_2(x_2)\le0\}$$ convex.

**Example: hinge form of the SVM.** The two constraints on $$\xi_i$$ say $$\xi_i\ge\max\{0,\ 1-y_i(x_i^T\beta+\beta_0)\}$$. At a solution this must hold with **equality**: otherwise we could lower $$\xi_i$$, stay feasible, and decrease the criterion. Substituting the exact minimizer gives

$$
\min_{\beta,\beta_0}\ \frac12\Vert\beta\Vert_2^2+C\sum_{i=1}^n\big[1-y_i(x_i^T\beta+\beta_0)\big]_+,
$$

where $$[a]_+=\max\{a,0\}$$ is the **hinge loss**. Ryan prefers this form: it looks like ridge regression with the hinge loss in place of squared error, and there are no Greek slack letters. It is convex by the partial-minimization rule. (Statisticians tend to write this form; the slack form is more common in ML.)

{% include figure.liquid loading="eager" path="assets/img/convex-optimization/lecture-03/hinge-loss.svg" class="img-fluid rounded" zoomable=true %}

<div class="caption">The hinge loss obtained by minimizing out the slack variables is a convex upper bound on the 0–1 classification loss.</div>

---

### 3.10 Transformations and change of variables (1:07:35–1:10:30)

**Monotone transformation of the criterion.** If $$h$$ is monotone increasing, then $$\min f(x)$$ and $$\min h(f(x))$$ over the same set have the same solutions. This can reveal **hidden convexity**. Key example: **maximum likelihood**. Maximizing the likelihood $$L(\theta)$$ is equivalent to maximizing $$\log L(\theta)$$. For Gaussian or other exponential-family data (Bernoulli, Poisson), $$L$$ is not concave in the parameters but $$\log L$$ is.

**Change of variables.** If $$\phi:\mathbb{R}^n\to\mathbb{R}^m$$ is one-to-one and its image covers the feasible set $$C$$, then

$$
\min_x f(x)\ \text{s.t.}\ x\in C\quad\Longleftrightarrow\quad \min_y f(\phi(y))\ \text{s.t.}\ \phi(y)\in C.
$$

The main examples in the course are linear maps. (**Geometric programming**, a nonconvex problem made convex by a log change of variables, was skipped.)

---

### 3.11 Eliminating equality constraints (1:10:30–1:15:30)

Pick any $$x_0$$ with $$Ax_0=b$$ and a matrix $$M$$ whose columns span $$\operatorname{null}(A)$$. Then

$$
\{x: Ax=b\}=\{My+x_0:\ y\in\mathbb{R}^k\},
$$

so the problem becomes

$$
\min_y\ f(My+x_0)\quad\text{subject to}\quad g_i(My+x_0)\le 0,\ i=1,\dots,m,
$$

with no equality constraints, and still convex (affine composition).

> **Q: If this is always possible, why keep equality constraints?** (1) Computing $$M$$ (a null-space basis, e.g. via an SVD) can be expensive when $$A$$ is large. (2) More importantly, **$$M$$ is generically dense even if $$A$$ is sparse**. A sparse $$A$$ can be hugely beneficial to the algorithms later in the course, and this reformulation destroys that structure.

---

### 3.12 Slack variables and relaxations (1:15:30–1:20:20)

**Introducing slack variables.** Inequality constraints can be traded for equalities plus simple sign constraints:

$$
g_i(x)\le 0\iff g_i(x)+s_i=0 \text{ for some } s_i\ge 0.
$$

Useful for linear programs (e.g. standard form). But this **destroys convexity unless $$g_i$$ is affine**: a nonlinear convex $$g_i$$ now appears in an equality constraint. Use it only when you really want to.

**Relaxation.** For $$\min f(x)$$ subject to $$x\in C$$ with $$C$$ possibly nonconvex, pick $$\tilde C\supseteq C$$ and solve $$\min f(x)$$ subject to $$x\in\tilde C$$. Its optimal value is $$\le$$ the original (a bigger feasible set can only lower the minimum). If $$\tilde C$$ is convex (e.g. $$\operatorname{conv}(C)$$), it is a **convex relaxation**.

**Relaxing nonaffine equalities.** If the $$h_j$$ are convex but not affine, replacing $$h_j(x)=0$$ by $$h_j(x)\le 0$$ gives a convex relaxation. Sometimes one can argue the relaxation is **tight** (same optimal value), so nothing changed. The guest lecture next time works through such an example.

---

### 3.13 Lecture 3 takeaways

- **Composition rules:** affine composition always preserves convexity. For $$h\circ g$$, recall the rules from $$f''=h''(g)\,g'^2+h'(g)\,g''$$. Log-sum-exp is convex (diagonal dominance of its Hessian).
- Convex problems: convex criterion, convex inequality constraints, **affine equalities** (because $$h$$ and $$-h$$ must both be convex).
- The **solution set is convex**; **strict convexity implies uniqueness**. Lasso: unique if $$X$$ has full column rank. SVM: $$\beta$$ is unique even though $$(\beta,\beta_0,\xi)$$ may not be.
- **First-order optimality:** $$\nabla f(x)^T(y-x)\ge0$$ for all feasible $$y$$. Unconstrained: $$\nabla f(x)=0$$. Equality constraints: $$\nabla f(x)+A^Tu=0$$.
- Equivalent transformations: indicator (unconstrained) form, partial minimization (hinge SVM), monotone transforms (log-likelihood), change of variables, eliminating equalities (but it kills sparsity), slack variables (only convex for affine $$g_i$$), relaxations.

**Coming next (Lecture 4, guest lecture):** tight relaxations and canonical problem forms (LP, QP, SDP, conic programs).
