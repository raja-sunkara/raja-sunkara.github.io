---
layout: page
title: "Lecture 2: Convexity I: Sets and Functions"
description: "Convex sets and cones, separating and supporting hyperplanes, operations that preserve convexity, convex functions, their characterizations, and the first convexity-preserving operations for functions."
lecture: 2
video: https://www.youtube.com/watch?v=O2g4NUdC9NA
slides: https://www.stat.cmu.edu/~ryantibs/convexopt-F18/lectures/convex-fns.pdf
---

[&larr; All lectures]({{ '/convex-optimization/' | relative_url }}) · [Video](https://www.youtube.com/watch?v=O2g4NUdC9NA) (~76 min) · [Slides](https://www.stat.cmu.edu/~ryantibs/convexopt-F18/lectures/convex-fns.pdf)

### 2.1 Clarifications on the TV-denoising example (0:00–4:15)

Ryan returns to the image-denoising example from Lecture 1 to clear up two points raised after class.

- **The 2D fused lasso problem has a unique solution.** In general a convex problem need not have a unique solution: its solution set is convex, but it can contain more than one point. Here the squared loss $$\frac{1}{2}\Vert y-\theta\Vert_2^2$$ is **strictly convex**, and a strictly convex criterion has at most one minimizer (defined today, proved later). The three pictures differed only because the algorithms had **not converged**.
- **Is criterion value the right metric?** In ML/stats the final goal is usually prediction error or MSE, not the criterion value. For this course, though, optimality of the criterion is the standard. Later (stochastic methods) we'll see that approximate solutions are sometimes good enough statistically, but that's an advanced point.

Editorial: today's material is "a bit dry", but it is what lets you **recognize convexity** quickly for the rest of the course. It assumes familiarity with basic real analysis (open/closed sets, interior, boundary) and linear algebra.

---

### 2.2 Recap and plan (5:24–8:39)

We can broadly understand and solve convex problems, while nonconvex problems are mostly handled case by case. The convex problem in standard form is

$$
\min_x\ f(x) \quad\text{subject to}\quad g_i(x)\le 0,\ i=1,\dots,m,\qquad h_j(x)=0,\ j=1,\dots,r,
$$

with $$f$$ and the $$g_i$$ convex and the $$h_j$$ affine. Any local minimizer is a global one. The domain $$D$$ (intersection of all domains) is dropped from now on.

**Workflow for proving convexity.** You can (1) check the definition directly, or, usually easier, (2) recognize the object as built from **known convex examples** using **operations that preserve convexity**. The lecture is organized around this: examples, key properties and operations, first for sets and then for functions.

---

### 2.3 Convex sets, convex combinations and hulls (8:39–11:00)

- **Convex set:** $$x,y\in C \Rightarrow tx+(1-t)y\in C$$ for all $$t\in[0,1]$$.
- **Convex combination** of $$x_1,\dots,x_k$$: $$\theta_1x_1+\dots+\theta_kx_k$$ with $$\theta_i\ge 0$$ and $$\sum_i\theta_i=1$$.
- **Convex hull** $$\operatorname{conv}(C)$$: the set of all convex combinations of points of $$C$$,

$$
\operatorname{conv}(C)=\Big\{\textstyle\sum_{i=1}^k\theta_ix_i:\ k\ge1,\ x_i\in C,\ \theta_i\ge 0,\ \sum_i\theta_i=1\Big\}.
$$

{% include figure.liquid loading="eager" path="assets/img/convex-optimization/lecture-02/convex-sets.svg" class="img-fluid rounded" zoomable=true %}

<div class="caption">Left: in a convex set every segment between two points stays inside. Right: a kidney-shaped set is not convex (the red segment leaves it), and its convex hull (dashed) fills in the dent.</div>

It is always convex, and equivalently it is the **smallest convex set containing $$C$$**. For a kidney-shaped set, the hull "fills in" the dent.

---

### 2.4 Examples of convex sets (11:00–16:35)

**Trivial:** the empty set, a point, a line, all of $$\mathbb{R}^n$$.

**Basic:**

- **Norm ball** $$\{x:\Vert x\Vert\le r\}$$ for any norm and any radius $$r$$ (e.g. the Euclidean ball).
- **Hyperplane** $$\{x: a^Tx=b\}$$, an $$(n-1)$$-dimensional affine set.
- **Halfspace** $$\{x: a^Tx\le b\}$$.
- **Affine space** $$\{x: Ax=b\}$$.

All of these follow directly from the definition.

**Polyhedron** $$\{x: Ax\le b\}$$, with $$\le$$ interpreted **componentwise** (a convention used for the whole course).

- Adding equality constraints $$Cx=d$$ keeps it a polyhedron: write $$Cx=d$$ as $$Cx\le d$$ and $$-Cx\le -d$$ and stack everything into one big system "matrix times $$x$$ $$\le$$ vector." (A student first answered "intersections preserve convexity," which is true but answers a different question: the point is that it still has the _polyhedral form_.) So equality constraints are never needed in principle, a point revisited for linear programs.
- Row by row, $$Ax\le b$$ is the **intersection of $$m$$ halfspaces** $$a_i^Tx\le b_i$$.

**Simplex:** the convex hull of $$k+1$$ **affinely independent** points (no lower-dimensional affine space contains them). It is a special polyhedron. The key example is the **probability simplex**, the hull of the standard basis vectors $$e_1,\dots,e_n$$:

$$
\operatorname{conv}\{e_1,\dots,e_n\}=\{w:\ w\ge 0,\ \mathbf{1}^Tw=1\},
$$

whose elements can be read as probability distributions.

---

### 2.5 Cones (16:35–29:00)

**Cone:** $$C$$ such that $$x\in C\Rightarrow tx\in C$$ for all $$t\ge 0$$ (it contains the ray through every point, hence contains $$0$$). **Convex cone:** a cone that is also convex; equivalently,

$$
x_1,x_2\in C\ \Rightarrow\ t_1x_1+t_2x_2\in C\quad\text{for all } t_1,t_2\ge 0.
$$

A **conic combination** is $$\sum_i\theta_ix_i$$ with $$\theta_i\ge 0$$ (no sum-to-one constraint), and the **conic hull** collects all conic combinations.

> **Q: Is every cone convex?** No. Take two rays from the origin, through $$x_1$$ and through $$x_2$$. Their union is a cone, but the segment between $$x_1$$ and $$x_2$$ leaves it. Note the conic hull of $$\{0,x_1,x_2\}$$ is the whole wedge between the two rays, not just the rays.

**Examples of convex cones:**

- **Norm cone** $$\{(x,t):\Vert x\Vert\le t\}\subseteq\mathbb{R}^{n+1}$$, a convex cone for any norm. With the $$\ell_2$$ norm it is the **second-order cone** (the "ice-cream cone").
- **Normal cone.** For any set $$C$$ (not necessarily convex) and $$x\in C$$,

$$
\mathcal{N}_C(x)=\{g:\ g^Tx\ge g^Ty\ \text{for all } y\in C\},
$$

the directions $$g$$ whose inner product over $$C$$ is maximized at $$x$$. Geometrically these vectors "protrude out" of the set at $$x$$. It is **always a convex cone**, whatever $$C$$ is. It reappears with subgradients.

- **PSD cone** $$\mathbb{S}^n_+=\{X\in\mathbb{S}^n: X\succeq 0\}$$, where $$\mathbb{S}^n$$ is the set of symmetric $$n\times n$$ matrices. $$X\succeq 0$$ means $$\lambda_{\min}(X)\ge 0$$, equivalently $$a^TXa\ge 0$$ for all $$a$$. Notation: $$A\succeq B$$ means $$A-B\succeq 0$$.

**Worked check: $$\mathbb{S}^n_+$$ is a convex cone.** Take $$X,Y\succeq 0$$ and $$t_1,t_2\ge 0$$. The matrix $$t_1X+t_2Y$$ is clearly symmetric. For any $$a$$,

$$
a^T(t_1X+t_2Y)a = t_1\,a^TXa + t_2\,a^TYa \ \ge\ 0,
$$

since each quadratic form is nonnegative and $$t_1,t_2\ge 0$$. Using the quadratic-form characterization rather than eigenvalues makes this a two-line proof. Every other "check the definition" claim in the lecture is at this level.

---

### 2.6 Separating and supporting hyperplanes (29:00–35:40)

> **Separating hyperplane theorem.** If $$C,D$$ are nonempty, disjoint convex sets, there exist $$a\ne 0$$ and $$b$$ with
> $$C\subseteq\{x: a^Tx\le b\}$$ and $$D\subseteq\{x: a^Tx\ge b\}$$.

Proof idea (Boyd & Vandenberghe): find the two closest points of $$C$$ and $$D$$, take the segment joining them, and use the hyperplane orthogonal to it through its midpoint.

**Is strict separation always possible?** No.

- _Example 1:_ $$\{(x,y): y>0\}$$ (open halfspace) and $$\{(x,y): y\le 0\}$$. Only the $$x$$-axis separates them, and not strictly.
- _Example 2 (both sets closed):_ $$\{(x,y): y\le 0\}$$ and the epigraph of $$1/x$$ on $$x>0$$, $$\{(x,y): x>0,\ y\ge 1/x\}$$. Both are closed and convex, but the second gets arbitrarily close to the $$x$$-axis, so nothing separates them strictly.
- Strict separation holds if, in addition, one set is **bounded** (closed and bounded).

{% include figure.liquid loading="eager" path="assets/img/convex-optimization/lecture-02/no-strict-separation.svg" class="img-fluid rounded" zoomable=true %}

<div class="caption">The closed half-plane below the axis and the closed epigraph of 1/x are disjoint and convex, but the only separating line is the x-axis, which touches neither set strictly.</div>

> **Supporting hyperplane theorem.** If $$C$$ is convex and $$x_0\in\operatorname{bd}(C)$$, there exists $$a\ne 0$$ with $$a^Tx\le a^Tx_0$$ for all $$x\in C$$.

Its proof is a short application of the separating hyperplane theorem. It is what we will use to prove the **existence of subgradients** of convex functions. Both theorems have partial converses (B&V §2.5), which is why they are considered central to convexity.

---

### 2.7 Operations preserving convexity of sets (35:40–47:00)

- **Intersection** of convex sets (any number) is convex.
- **Scaling and translation:** $$aC+b=\{ax+b: x\in C\}$$ is convex if $$C$$ is.
- **Affine images and preimages.** For $$f(x)=Ax+b$$:

  - image $$f(C)=\{f(x): x\in C\}$$ is convex if $$C$$ is;
  - preimage $$f^{-1}(D)=\{x: f(x)\in D\}$$ is convex if $$D$$ is. (Here $$f^{-1}$$ means inverse image; $$f$$ need not be invertible.)

  Remembering these saves you from chain-rule style computations.

**Example: linear matrix inequality (LMI).** For symmetric $$A_1,\dots,A_k,B\in\mathbb{S}^n$$, the set

$$
\{x\in\mathbb{R}^k:\ x_1A_1+\dots+x_kA_k\preceq B\}
$$

is convex (it means $$B-\sum_i x_iA_i\succeq 0$$). Two proofs:

1. Directly from the definition (left as an exercise).
2. Smarter: define the affine map $$f(x)=B-\sum_{i=1}^k x_iA_i$$. Then the set is exactly $$f^{-1}(\mathbb{S}^n_+)$$, an affine preimage of the PSD cone, hence convex. Such sets show up as constraints in semidefinite programs.

**Perspective images and preimages.** The perspective function $$P:\mathbb{R}^n\times\mathbb{R}_{++}\to\mathbb{R}^n$$, $$P(x,z)=x/z$$ (with $$z>0$$; for $$z\le 0$$ the property fails). If $$C\subseteq\operatorname{dom}(P)$$ is convex then $$P(C)$$ is convex, and if $$D$$ is convex so is $$P^{-1}(D)$$. (Interpretation: a pinhole camera, see B&V.)

**Linear-fractional images and preimages.** The perspective composed with an affine map,

$$
f(x)=\frac{Ax+b}{c^Tx+d},\qquad \operatorname{dom}(f)=\{x: c^Tx+d>0\},
$$

somewhat remarkably also preserves convexity in both directions. Recognizing that a set is such an image can spare a lot of work. (The slide's worked example, conditional probability sets, was skipped for time.)

---

### 2.8 Convex functions and modifiers (47:00–51:15)

**Convex function:** $$\operatorname{dom}(f)$$ is convex (an easily forgotten precondition) and

$$
f(tx+(1-t)y)\le t f(x)+(1-t)f(y),\quad t\in[0,1],\ x,y\in\operatorname{dom}(f).
$$

The chord lies above the graph. $$f$$ is **concave** if the inequality is reversed, i.e. if $$-f$$ is convex; everything about concave functions follows by applying convex results to $$-f$$.

**Modifiers:**

- **Strictly convex:** the inequality is strict for $$x\ne y$$ and $$0<t<1$$. Intuition: $$f$$ is _more curved than a linear function_. Linear functions are convex but not strictly convex.
- **Strongly convex with parameter $$m>0$$:** $$f(x)-\frac{m}{2}\Vert x\Vert_2^2$$ is convex. Intuition: $$f$$ is _at least as curved as a quadratic_.

Strong convexity $$\Rightarrow$$ strict convexity $$\Rightarrow$$ convexity. Some functions are more curved than linear but less than quadratic: strictly but not strongly convex. The same modifiers apply to concave functions.

---

### 2.9 Examples of convex functions (52:15–1:03:20)

**Univariate:**

- $$e^{ax}$$ is convex.
- $$x^a$$ on $$x\ge 0$$ is convex for $$a\ge 1$$ or $$a\le 0$$, and concave for $$0\le a\le 1$$ (e.g. $$\sqrt{x}$$ is concave).
- $$\log x$$ is concave on $$\mathbb{R}_{++}$$.

**Affine** $$a^Tx+b$$: both convex and concave, and the _only_ functions that are both (satisfying the inequality in both directions forces equality).

**Quadratic** $$\frac{1}{2}x^TQx+b^Tx+c$$: convex if and only if $$Q\succeq 0$$. If $$Q$$ has a negative eigenvalue it is not convex.

**Least-squares loss** $$\Vert y-Ax\Vert_2^2$$: always convex. Expanding gives a quadratic with $$Q=A^TA$$, and $$A^TA\succeq 0$$ for any $$A$$ because

$$
b^TA^TAb=(Ab)^T(Ab)=\Vert Ab\Vert_2^2\ \ge 0.
$$

**Norms:** any norm is convex; this follows from the three norm axioms (definiteness, positive homogeneity $$\Vert ax\Vert=a\Vert x\Vert$$ for $$a\ge 0$$, triangle inequality).

- $$\ell_p$$ norms: $$\Vert x\Vert_p=\big(\sum_i\lvert x_i\rvert^p\big)^{1/p}$$ for $$p\ge1$$, with $$\Vert x\Vert_\infty=\max_i\lvert x_i\rvert$$. The most common are $$p=1$$ (sparsity-inducing, as in the lasso), $$p=2$$ (Euclidean distance) and $$p=\infty$$ (max absolute entry).
- _Student question about $$p=0$$:_ the "$$\ell_0$$ norm" $$\Vert x\Vert_0=\sum_i 1\{x_i\ne0\}$$ (number of nonzeros) is **not a norm**: it fails positive homogeneity ($$\Vert ax\Vert_0=\Vert x\Vert_0$$). It is **not convex**: "elusive, not our friend for now."
- Matrix norms, via the singular values $$\sigma_1(X)\ge\dots\ge\sigma_r(X)$$ of $$X$$ (any shape):

  - **operator (spectral) norm** $$\Vert X\Vert_{\mathrm{op}}=\sigma_1(X)$$, the largest singular value;
  - **trace (nuclear) norm** $$\Vert X\Vert_{\mathrm{tr}}=\sum_{i=1}^r\sigma_i(X)$$.

  Both are norms, hence convex.

**Indicator function** of a set $$C$$:

$$
I_C(x)=\begin{cases}0 & x\in C\\ \infty & x\notin C\end{cases}
$$

_Worked check:_ $$I_C$$ is convex when $$C$$ is convex. Its domain is $$C$$, convex by assumption. For $$x,y\in C$$, $$tx+(1-t)y\in C$$, so the left side $$I_C(tx+(1-t)y)=0$$ and the right side $$tI_C(x)+(1-t)I_C(y)=0$$. Nothing to check outside the domain. If $$C$$ is nonconvex, the domain is nonconvex and the left side can be $$\infty$$.

**Support function** $$I_C^*(x)=\max_{y\in C}x^Ty$$: convex for **any** set $$C$$ (the notation hints at a later connection to the indicator through conjugates).

**Max function** $$f(x)=\max\{x_1,\dots,x_n\}$$: convex.

---

### 2.10 Key properties of convex functions (1:03:20–1:10:40)

**Epigraph characterization.** $$\operatorname{epi}(f)=\{(x,t)\in\operatorname{dom}(f)\times\mathbb{R}: f(x)\le t\}$$ is everything above the graph, and

$$
f \text{ is convex} \iff \operatorname{epi}(f) \text{ is a convex set.}
$$

This is why convex sets are "more fundamental": everything about convex functions can be derived from sets (plus geometry).

**Restriction to lines.** $$f$$ is convex iff $$g(t)=f(x+tv)$$ is convex in $$t$$ for every $$x\in\operatorname{dom}(f)$$ and direction $$v$$ (on its domain). This reduces checks to one dimension; e.g. it is how one shows $$\log\det X$$ is concave.

**Sublevel sets.** If $$f$$ is convex, each $$\{x: f(x)\le t\}$$ is convex. The **converse is false**: a "wavy" function that is increasing on each side (e.g. non-convex but unimodal) has convex sublevel sets. Functions with convex sublevel sets are called **quasiconvex**, a weaker property.

**First-order characterization.** If $$f$$ is differentiable, then $$f$$ is convex iff $$\operatorname{dom}(f)$$ is convex and

$$
f(y)\ \ge\ f(x)+\nabla f(x)^T(y-x)\quad\text{for all } x,y\in\operatorname{dom}(f),
$$

i.e. $$f$$ lies above every tangent line.

**Second-order characterization.** If $$f$$ is twice differentiable, then $$f$$ is convex iff $$\operatorname{dom}(f)$$ is convex and $$\nabla^2f(x)\succeq 0$$ for all $$x\in\operatorname{dom}(f)$$.

> **Common trap: is $$f$$ strictly convex iff $$\nabla^2 f(x)\succ 0$$?** **No.** $$\nabla^2f\succ0$$ everywhere implies strict convexity, but not conversely. Counterexample: $$f(x)=x^4$$ is strictly convex (even more curved than a quadratic away from 0), but $$f''(x)=12x^2$$ equals $$0$$ at $$x=0$$.

{% include figure.liquid loading="eager" path="assets/img/convex-optimization/lecture-02/first-order-and-x4.svg" class="img-fluid rounded" zoomable=true %}

<div class="caption">Left: a convex function lies above its tangent line and below its chords. Right: f(x) = x⁴ is strictly convex even though its second derivative vanishes at 0.</div>

**Jensen's inequality** ($$f(\mathbb{E}X)\le\mathbb{E}f(X)$$ for convex $$f$$) was skipped for time.

**Log-sum-exp.** $$f(x)=\log\big(\sum_{i=1}^n e^{a_i^Tx+b_i}\big)$$ (the "soft max") is convex; the proof on the slide uses the operations below and was skipped.

---

### 2.11 Operations preserving convexity of functions (1:10:40–1:16:20)

- **Nonnegative linear combination:** $$a_1f_1+\dots+a_mf_m$$ with $$a_i\ge 0$$ is convex if each $$f_i$$ is. Nonnegativity matters: flipping one sign can make a term concave.
- **Pointwise maximization:** if $$f_s$$ is convex for each $$s\in S$$, then

$$
f(x)=\max_{s\in S}f_s(x)
$$

is convex, for an **arbitrary** index set $$S$$ (finite, countable, uncountable, even a Euclidean space).

- **Partial minimization:** if $$g(x,y)$$ is **jointly** convex in $$(x,y)$$ and $$C$$ is a convex set, then

$$
f(x)=\min_{y\in C}g(x,y)
$$

is convex. This needs much more than the max rule: joint convexity (not merely convexity in $$x$$ for each fixed $$y$$) and a convex set $$C$$.

**Example: distances to a set.** Let $$C$$ be any set and $$\Vert\cdot\Vert$$ any norm.

- **Max distance** $$f(x)=\max_{y\in C}\Vert x-y\Vert$$ is convex **for any $$C$$**, even a pathological nonconvex one: for each fixed $$y$$, $$x\mapsto\Vert x-y\Vert$$ is convex, and the pointwise max rule applies.
- **Min distance** $$f(x)=\min_{y\in C}\Vert x-y\Vert$$ is convex **when $$C$$ is convex**: $$g(x,y)=\Vert x-y\Vert$$ is jointly convex in $$(x,y)$$, so the partial-minimization rule applies, but it requires $$C$$ convex.

Composition rules were deferred to the next lecture.

---

### 2.12 Lecture 2 takeaways

- To prove convexity, prefer **known examples + convexity-preserving operations** over the raw definition.
- Key sets: norm balls, hyperplanes, halfspaces, affine spaces, **polyhedra** (intersections of halfspaces), simplices, and the cones (norm/second-order cone, normal cone, **PSD cone**).
- **Separating / supporting hyperplane theorems** are the central facts about convex sets. Strict separation can fail even for closed sets, unless one is bounded.
- Set operations: intersection, affine images and preimages (e.g. LMIs as preimages of the PSD cone), perspective and linear-fractional maps.
- Convex function modifiers: **strong $$\Rightarrow$$ strict $$\Rightarrow$$ convex**.
- Characterizations: epigraph, restriction to lines, first-order (above tangents), second-order (PSD Hessian). Convex sublevel sets do **not** imply convexity (quasiconvexity), and strict convexity does **not** require a positive-definite Hessian ($$x^4$$).
- Function operations: nonnegative sums, **pointwise max (always)**, **partial min (needs joint convexity and a convex set)**.

**Coming next (Lecture 3):** composition rules, then convex optimization problems: basics, optimality conditions and problem transformations.
