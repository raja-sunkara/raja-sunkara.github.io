---
layout: page
title: "Lecture 20: Coordinate Descent"
description: "When coordinatewise minima are global minima (smooth yes, nonsmooth no, smooth + separable yes, with proof), the coordinate descent algorithm and Tseng's theory, Gauss–Seidel for least squares, efficient residual updates, coordinate descent for the lasso and box-constrained QPs / SVMs, history, pathwise coordinate descent with active sets, coordinate (proximal) gradient variants, and convergence theory."
lecture: 20
video: https://www.youtube.com/watch?v=_9xorX44lhw
slides: https://www.stat.cmu.edu/~ryantibs/convexopt-F18/lectures/coord-desc.pdf
---

[&larr; All lectures]({{ '/convex-optimization/' | relative_url }}) · [Video](https://www.youtube.com/watch?v=_9xorX44lhw) (~75 min) · [Slides](https://www.stat.cmu.edu/~ryantibs/convexopt-F18/lectures/coord-desc.pdf)

### 20.1 Recap: numerical linear algebra (4:20–8:45)

Cost hierarchy: vector ops $$O(n)$$, matrix–vector $$O(n^2)$$, matrix–matrix and dense solves $$O(n^3)$$. Banded solves are $$O(nk^2)$$; sparse solves are empirically near linear, without clean worst-case bounds. Direct methods: **QR** (more memory and time, more stable) vs. **Cholesky** (faster, more sensitive to conditioning). Indirect methods (iterative) suit huge sparse systems. Rule of thumb: if it fits in memory, go direct. This informs Newton vs. first-order: a banded or sparse Hessian makes Newton attractive; a large dense one does not.

---

### 20.2 When is a coordinatewise minimum a global minimum? (8:45–24:25)

Coordinate descent is surprisingly simple, and for certain problems surprisingly scalable. A more honest name is **coordinatewise minimization**. Motivating question: suppose $$f$$ is convex and $$x$$ satisfies

$$
f(x+\delta e_i)\ge f(x)\quad\text{for all }\delta\in\mathbb{R},\ i=1,\dots,n.
$$

Is $$x$$ a global minimizer?

**(1) $$f$$ convex and differentiable: yes.** (Most of the class voted yes.) Minimality along axis $$i$$ means $$\partial f/\partial x_i(x)=0$$ (1D optimality), for every $$i$$. So $$\nabla f(x)=0$$, which means $$x$$ is a global minimizer.

**(2) $$f$$ convex, not differentiable: no.** Counterexample: a "boat-shaped" function, nondifferentiable along the line $$x_1=x_2$$ (the hull). From a point on the hull, moving along either axis only increases $$f$$, yet the global minimum is elsewhere; reaching it needs a joint move in $$x_1$$ and $$x_2$$. Differentiability, not convexity, makes the difference.

**(3) $$f(x)=g(x)+\sum_{i=1}^nh_i(x_i)$$ with $$g$$ convex and differentiable and each $$h_i$$ convex: yes.** The separable nonsmooth part puts all nondifferentiabilities **along the coordinate axes**, so they never block coordinate moves.

{% include figure.liquid loading="eager" path="assets/img/convex-optimization/lecture-20/coordinatewise-min.svg" class="img-fluid rounded" zoomable=true %}

<div class="caption">Left: for a nonseparable nonsmooth function, the point (1, 1) is a minimum along both coordinate directions but not the global minimum (star). Right: when the nonsmooth part is separable, here an ℓ1 penalty with kinks along the axes, exact coordinate descent reaches the global minimizer.</div>

**Proof of (3).** Let $$x$$ be a coordinatewise minimum. For any $$y$$, using the first-order condition for $$g$$ and separability of $$h$$:

$$
f(y)-f(x)\ge\nabla g(x)^T(y-x)+\sum_i\big[h_i(y_i)-h_i(x_i)\big]=\sum_{i=1}^n\Big[\nabla_ig(x)(y_i-x_i)+h_i(y_i)-h_i(x_i)\Big].
$$

Each bracket is $$\ge0$$. Along coordinate $$i$$, $$\delta\mapsto f(x+\delta e_i)$$ is minimized at $$\delta=0$$. Only $$g$$ and $$h_i$$ vary, so subgradient optimality gives

$$
0\in\nabla_ig(x)+\partial h_i(x_i)\iff-\nabla_ig(x)\in\partial h_i(x_i).
$$

By the definition of a subgradient, $$h_i(y_i)\ge h_i(x_i)-\nabla_ig(x)(y_i-x_i)$$, which is exactly "bracket $$\ge0$$". Hence $$f(y)\ge f(x)$$. ∎

---

### 20.3 The coordinate descent algorithm (24:25–30:10)

For $$f=g+\sum_ih_i$$: start at $$x^{(0)}$$ and, for $$k=1,2,3,\dots$$, set

$$
x_i^{(k)}\in\arg\min_{x_i}\ f\big(x_1^{(k)},\dots,x_{i-1}^{(k)},\ x_i,\ x_{i+1}^{(k-1)},\dots,x_n^{(k-1)}\big),\quad i=1,\dots,n.
$$

One pass over all coordinates is a **cycle** (one iteration). **Always use the most recent information**: coordinates $$1,\dots,i-1$$ already updated in this cycle. Using all values from the previous cycle ("all at once") does **not** converge in general.

**Theory (Tseng, 2001):** for such $$f$$ (with $$f$$ continuous on a compact sublevel set), any **limit point** of coordinate descent is a minimizer of $$f$$. The paper covers much more, including **nonconvex smooth $$g$$**, where it converges to stationary points.

**Remarks:**

- The coordinate order is arbitrary: any permutation, a fresh random permutation each cycle, or even random sampling, as long as every coordinate is visited often enough.
- Coordinates can be **blocks** of arbitrary size (exact minimization over each block).
- **One-at-a-time vs. all-at-once** is exactly **Gauss–Seidel vs. Jacobi** for linear systems.
- _Q: a single block of all coordinates?_ That's exact minimization of the whole problem in one step: valid but not computable.

---

### 20.4 Example: linear regression = Gauss–Seidel (30:10–46:30)

$$\min_\beta\frac12\Vert y-X\beta\Vert_2^2$$. Minimizing over $$\beta_i$$ (others fixed) means setting the partial derivative to zero:

$$
0=X_i^T(y-X\beta)=X_i^T\big(y-X_i\beta_i-X_{-i}\beta_{-i}\big)\ \Longrightarrow\ \beta_i=\frac{X_i^T(y-X_{-i}\beta_{-i})}{X_i^TX_i},
$$

the univariate regression of the **partial residual** on $$X_i$$. This is exactly Gauss–Seidel for $$X^TX\beta=X^Ty$$.

**Comparison** (100 random least-squares instances, $$n=100$$, $$p=20$$): coordinate descent and conjugate gradient converge fastest and at similar rates (CG a bit better at high accuracy). Gradient descent and accelerated gradient with the **standard step $$1/L$$** are much slower; exact line search helps them, but it's only available for quadratics. The relevant comparison going forward is **coordinate descent vs. (accelerated) gradient descent with standard steps**, since CG and exact line search don't extend beyond quadratics. Even on this well-conditioned problem, acceleration is somewhat better than plain gradient descent on most instances.

**Is a cycle more expensive than a gradient step? No: both are $$O(np)$$.** Gradient descent's cost is dominated by $$X^Ty$$ and $$X\beta$$. For coordinate descent, rewrite the update with the **full residual** $$r=y-X\beta$$:

$$
\beta_i\leftarrow\frac{X_i^Tr}{\Vert X_i\Vert_2^2}+\beta_i^{\mathrm{old}}.
$$

Maintain $$r$$: after updating $$\beta_i$$, set $$r\leftarrow r+X_i(\beta_i^{\mathrm{old}}-\beta_i)$$, which is $$O(n)$$. Each coordinate update is $$O(n)$$ (an inner product plus a residual update), so a cycle of $$p$$ updates is $$O(np)$$. Most problems where coordinate descent shines admit such quick updates.

---

### 20.5 Example: the lasso (46:30–51:30)

$$\min_\beta\frac12\Vert y-X\beta\Vert_2^2+\lambda\Vert\beta\Vert_1$$. Subgradient optimality in $$\beta_i$$:

$$
0=X_i^TX_i\beta_i+X_i^T(X_{-i}\beta_{-i}-y)+\lambda s_i,\qquad s_i\in\partial\lvert\beta_i\rvert.
$$

As in Lecture 6 (divide through by $$X_i^TX_i$$), the solution is **soft-thresholding**:

$$
\beta_i=S_{\lambda/\Vert X_i\Vert_2^2}\Big(\frac{X_i^T(y-X_{-i}\beta_{-i})}{X_i^TX_i}\Big).
$$

That is the least-squares coordinate update (univariate regression of the partial residual on $$X_i$$), then shrinking toward zero or setting it to zero, which shows why the lasso is sparse. Soft-thresholding adds only $$O(1)$$, so a cycle is still $$O(np)$$.

**Comparison** (same cost per iteration): coordinate descent converges **much faster** than proximal gradient and accelerated proximal gradient, the best lasso methods so far in the course.

{% include figure.liquid loading="eager" path="assets/img/convex-optimization/lecture-20/cd-lasso.svg" class="img-fluid rounded" zoomable=true %}

<div class="caption">A rerun of the lasso comparison (n = 100, p = 500): at equal O(np) cost per iteration, cyclic coordinate descent with residual updates converges far faster than proximal gradient and its accelerated version.</div>

_Q (during the break): when does Jacobi converge?_ Gauss–Seidel and Jacobi are **splitting methods**: they converge if the spectral radius of the iteration matrix is $$<1$$, which rarely holds for random systems. Damped Jacobi (moving each coordinate only part of the way, in parallel) can converge.

---

### 20.6 Box-constrained QPs and the SVM dual (53:50–59:40)

**Box-constrained QP:**

$$
\min_x\ \frac12x^TQx+b^Tx\quad\text{s.t.}\quad\ell\le x\le u.
$$

Write the box as $$\sum_iI_{[\ell_i,u_i]}(x_i)$$, which is separable, so coordinate descent applies. Each update is a **truncation** (clip to $$[\ell_i,u_i]$$) instead of soft-thresholding, still linear time with residual-style bookkeeping.

**SVM dual:**

$$
\min_\alpha\ \frac12\alpha^T\tilde X\tilde X^T\alpha-\mathbf1^T\alpha\quad\text{s.t.}\quad0\le\alpha\le C\mathbf1,\ \ \alpha^Ty=0.
$$

The box is separable, but the **equality** $$\alpha^Ty=0$$ couples all variables, so it falls outside the framework, and a different analysis is required. **SMO (sequential minimal optimization)**, an early and long-dominant SVM solver, is coordinate descent with **blocks of size two**, chosen **greedily**. Each subproblem minimizes a quadratic over a line segment inside a $$[0,C]^2$$ box. (Greedy choice for linear systems is **Gauss–Southwell**.) More efficient modern variants exist (e.g. Hsieh et al.).

---

### 20.7 History and why it's used today (59:40–1:04:50)

- Old (papers in the 1960s–70s), but optimization long viewed it as a **toy method**: "teach it, but tell students never to use it," while interior-point methods for generic problems dominated.
- In stats/ML it surfaced and was ignored: **Wenjiang Fu (1998)** (shooting algorithm for the lasso, a master's thesis), **Daubechies et al. (2004)**.
- **2007:** three papers at about the same time, including **Friedman, Hastie, Höfling & Tibshirani**, "Pathwise coordinate optimization," sparked the resurgence in stats/ML and then optimization.
- Inside story: Tibshirani (Ryan's father) was Fu's advisor. The earlier failures were because people implemented the **Jacobi (all-at-once)** version, which didn't converge. The one-at-a-time distinction wasn't appreciated.

**Why it's used:** very simple (a lasso implementation is about ten lines), portable, and, with careful implementation and tricks, **state of the art** where applicable. The pattern: **quadratic + separable**, where subproblems are exact and cheap. For smooth non-quadratic losses plus separable penalties, use **proximal Newton** outside and coordinate descent inside. Applications: lasso, $$\ell_1$$-penalized GLMs (via proximal Newton), SVMs, group lasso, **graphical lasso** (the most efficient algorithm), additive models, matrix completion, and nonconvex problems.

---

### 20.8 Implementation tricks: pathwise coordinate descent (1:04:50–1:09:30)

**Outer loop (warm starts):** solve over a grid $$\lambda_1>\lambda_2>\dots>\lambda_r$$ from **large to small** (sparsest first), initializing each at the previous solution.

**Inner loop (active-set strategy):** at a given $$\lambda$$:

**Step 1.** Do one full cycle ($$O(np)$$) and record the **active set** $$A$$ of nonzero coefficients. Most get set to zero.

**Step 2.** Run coordinate descent **only over $$A$$** to convergence (cheap when the solution is sparse).

**Step 3.** Check the **KKT conditions** on all coordinates:

$$
X_i^T(y-X\beta)=\lambda\operatorname{sign}(\beta_i)\ (\beta_i\ne0),\qquad\lvert X_i^T(y-X\beta)\rvert\le\lambda\ (\beta_i=0).
$$

If any are violated, add those coordinates to $$A$$ and repeat. Stop when all hold.

With **screening rules**, this is what makes coordinate descent so fast in practice. Even if you only want **one** small $$\lambda$$, it is typically faster to traverse the path from large $$\lambda$$ down to it. The standard software is **glmnet** (Fortran, with R/Python/MATLAB interfaces).

---

### 20.9 Coordinate gradient variants (1:09:30–1:11:30)

Exact coordinatewise minimization needs closed-form subproblems. More widely applicable variants:

- **Coordinate gradient descent** ($$f$$ smooth): $$x_i^{(k)}=x_i^{(k-1)}-t_{k,i}\nabla_if(\dots)$$, cycling over $$i$$.
- **Coordinate proximal gradient descent** ($$f=g+\sum_ih_i$$): $$x_i^{(k)}=\operatorname{prox}_{h_i,t_{k,i}}\big(x_i^{(k-1)}-t_{k,i}\nabla_ig(\dots)\big)$$.

These are gradient or proximal gradient restricted to one coordinate at a time. For **quadratic $$g$$** with appropriate step sizes they coincide with exact coordinate descent.

---

### 20.10 Convergence theory (1:11:30–1:15:11)

Results exist for every combination of {exact CD, coordinate (proximal) gradient} × {cyclic, permuted cyclic, greedy, random}. **Cyclic** is the most popular and the **hardest** to analyze; **random** is the easiest (like SGD vs. deterministic orderings). Roughly, the rates match proximal gradient: sublinear with a Lipschitz gradient, linear with strong convexity. But Ryan finds the literature **disappointing**: the bounds often have _worse constants_ than proximal gradient, while in practice coordinate descent is much better where it applies. The theory is considerably harder than for gradient methods. Reference: Stephen Wright's survey/monograph on coordinate descent. (The graphical lasso and screening-rules material was skipped by class vote.)

---

### 20.11 Lecture 20 takeaways

- A coordinatewise minimum is global for **smooth convex** $$f$$ and for **smooth + separable** $$f=g+\sum_ih_i$$, but **not** for general nonsmooth convex $$f$$.
- **Coordinate descent:** cycle through coordinates (or blocks) exactly minimizing each, **always using the latest values** (Gauss–Seidel, not Jacobi). Limit points are minimizers (Tseng).
- With **residual updates**, a full cycle costs $$O(np)$$, the same as one gradient step for least squares and the lasso.
- Lasso update: **soft-threshold the univariate regression of the partial residual**. Box-constrained QPs use truncation. The SVM dual uses SMO (2-coordinate blocks, greedy).
- Sweet spot: **quadratic + separable** (or proximal Newton + coordinate descent inside).
- Practical speed comes from **pathwise warm starts + active sets + KKT checks + screening** (glmnet).
- Coordinate (proximal) gradient variants broaden applicability. The theory lags practice.

**Coming next (Lecture 21):** dual methods: dual (sub)gradient ascent, dual decomposition, augmented Lagrangians.
