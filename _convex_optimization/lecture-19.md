---
layout: page
title: "Lecture 19: Numerical Linear Algebra Primer"
description: "Flop counts for basic operations, solving linear systems with special structure, matrix factorizations (QR, Cholesky, banded), least squares via Cholesky vs. QR, sensitivity and conditioning, and iterative methods (Jacobi, Gauss–Seidel, gradient descent, conjugate gradient)."
lecture: 19
video: https://www.youtube.com/watch?v=tJYTLEg1t54
slides: https://www.stat.cmu.edu/~ryantibs/convexopt-F18/lectures/num-lin-alg.pdf
---

[&larr; All lectures]({{ '/convex-optimization/' | relative_url }}) · [Video](https://www.youtube.com/watch?v=tJYTLEg1t54) (~77 min) · [Slides](https://www.stat.cmu.edu/~ryantibs/convexopt-F18/lectures/num-lin-alg.pdf)

### 19.1 Where we are (1:30–6:40)

The "basics" of the course are done. Ryan compiled a one-page **algorithms table** (gradient, subgradient, proximal gradient, stochastic gradient, Newton, barrier, primal–dual, quasi-Newton, proximal Newton), with rows for the criterion each method handles, how it handles constraints, tuning parameters, iteration cost and rate. Next come coordinate descent, ADMM and Frank–Wolfe.

**Proximal Newton recap:** a quadratic expansion of $$g$$ with the full Hessian, keeping $$h$$. Iterations are expensive (an inner optimization, typically **coordinate descent**), but few are needed (local quadratic convergence).

Why this lecture: the core step of Newton's method is **solving a linear system** $$\nabla^2f(x)v=-\nabla f(x)$$. We usually treat `A\b` as magic; its cost depends heavily on structure, which tells you when Newton-type methods are affordable.

---

### 19.2 Flops (6:40–16:30)

A **flop** is one floating-point $$+,-,\times,\div$$. We care about **rough** (asymptotic) counts. It's imperfect: e.g. zeroing out a vector costs 0 flops though it takes $$O(n)$$ memory operations.

**Vector–vector** ($$a,b\in\mathbb{R}^n$$): addition $$n$$, scalar multiplication $$n$$, inner product about $$2n$$. All $$O(n)$$.

**Matrix–vector** ($$A\in\mathbb{R}^{m\times n}$$, $$b\in\mathbb{R}^n$$):

| Structure of $$A$$                               | Cost of $$Ab$$                                 |
| ------------------------------------------------ | ---------------------------------------------- |
| dense                                            | $$2mn$$ ($$m$$ inner products of length $$n$$) |
| $$s$$-sparse ($$s$$ nonzeros)                    | $$2s$$                                         |
| $$k$$-banded ($$n\times n$$)                     | $$2nk$$                                        |
| rank $$r$$, factored as $$\sum_{i=1}^ru_iv_i^T$$ | about $$2r(m+n)$$                              |
| permutation                                      | 0 (just reorder)                               |

**Matrix–matrix** ($$A\in\mathbb{R}^{m\times n}$$, $$B\in\mathbb{R}^{n\times p}$$): dense $$2mnp$$, i.e. $$O(n^3)$$ for square. With $$A$$ $$s$$-sparse, $$2sp$$; cheaper still if both are sparse (depending on overlap).

**Matrix–matrix–vector** $$ABc$$: compute $$A(Bc)$$, $$O(n^2)$$, not $$(AB)c$$, $$O(n^3)$$. Good languages associate correctly for you.

**Summary:** vector ops $$O(n)$$; dense matrix–vector $$O(n^2)$$; dense matrix–matrix $$O(n^3)$$; much cheaper with sparsity.

---

### 19.3 Solving linear systems with special structure (16:30–23:50)

Solving a **dense** $$n\times n$$ system $$Ax=b$$ costs $$O(n^3)$$, the same order as a dense matrix–matrix product. Special cases:

- **Diagonal:** $$n$$ flops ($$x_i=b_i/a_{ii}$$).
- **Lower triangular:** $$O(n^2)$$ by **forward substitution**: $$x_1=b_1/a_{11}$$, then $$x_2=(b_2-a_{21}x_1)/a_{22}$$, and so on. Row $$i$$ costs about $$i$$ flops, and $$\sum_ii=O(n^2)$$.
- **Upper triangular:** $$O(n^2)$$ by **back substitution**.
- **$$s$$-sparse:** often far cheaper than $$n^3$$, but exact worst-case counts are usually **not known**: sparse factorizations use combinatorial **pivoting** (reordering) strategies whose cost is hard to characterize.
- **$$k$$-banded:** $$O(nk^2)$$.
- **Orthogonal:** $$x=A^Tb$$, $$O(n^2)$$.
- **Permutation:** 0 flops.

These easy cases are the building blocks of every factorization.

---

### 19.4 Matrix factorizations (23:50–28:30)

Gaussian elimination is intuitive but numerically unstable and no cheaper, so it's essentially never used. Instead, **factor**

$$
A=A_1A_2\cdots A_k\qquad(k\text{ usually }2\text{ or }3),
$$

with each $$A_i$$ diagonal, triangular, orthogonal or a permutation, then solve $$A_1z_1=b$$, $$A_2z_2=z_1$$, and so on. Computing the factorization costs about $$O(n^3)$$ (no savings); **applying** it costs $$O(n^2)$$. The big win is **many right-hand sides**: factor once, then each solve is $$O(n^2)$$. MATLAB's `A\B` with $$p$$ columns costs $$O(n^3+pn^2)$$, not $$O(pn^3)$$.

---

### 19.5 QR decomposition (28:30–32:00)

Ryan's favorite ("a bad name, but a beautiful method"). Any $$A\in\mathbb{R}^{m\times n}$$ with $$m\ge n$$ has

$$
A=QR,\qquad Q\in\mathbb{R}^{m\times n},\ Q^TQ=I,\qquad R\in\mathbb{R}^{n\times n}\ \text{upper triangular},
$$

unique if $$A$$ has full column rank. It is computed with **Givens rotations** or **Householder transformations** in a little under $$2n^3$$ flops for square $$A$$ (Golub & Van Loan, _Matrix Computations_). The number of nonzero diagonal entries of $$R$$ equals $$\operatorname{rank}(A)$$. With full column rank, the columns of $$Q$$ span $$\operatorname{col}(A)$$, and $$QQ^T$$ is the projection onto it.

**Solving** $$Ax=b$$ (square, nonsingular): $$QRx=b\Rightarrow Rx=Q^Tb$$ (matrix–vector, $$O(n^2)$$), then back substitution ($$O(n^2)$$).

---

### 19.6 Cholesky decomposition (32:00–38:40)

For $$A$$ **symmetric positive definite**:

$$
A=LL^T,\qquad L\ \text{lower triangular},
$$

unique. It costs about $$n^3/3$$ flops, cheaper than QR.

**Relation to QR:** if $$A=B^TB$$ and $$B=QR$$, then $$A=R^TQ^TQR=R^TR$$, so $$L=R^T$$ (valid, though an inefficient way to compute Cholesky).

**Solving:** $$LL^Tx=b$$. Let $$y=L^Tx$$, solve $$Ly=b$$ by forward substitution, then $$L^Tx=y$$ by back substitution, each $$O(n^2)$$.

"Never write your own QR or Cholesky": use LAPACK, which is free, fast and highly optimized. **Banded Cholesky** (bandwidth $$k$$): factor in $$O(nk^2)$$ and solve in $$O(nk)$$. For constant $$k$$, both are **linear** in $$n$$.

---

### 19.7 Least squares: Cholesky vs. QR (38:40–47:40)

$$\min_\beta\Vert y-X\beta\Vert_2^2$$ with $$X\in\mathbb{R}^{n\times p}$$ of full column rank means solving the **normal equations** $$X^TX\beta=X^Ty$$.

**Via Cholesky:** form $$X^Ty$$ ($$O(np)$$), form $$X^TX$$ ($$O(np^2)$$), factor it ($$O(p^3)$$), solve ($$O(p^2)$$). Total $$O(np^2+p^3)$$, dominated by forming $$X^TX$$ when $$n\gg p$$.

**Via QR (never forming $$X^TX$$):** let $$X=QR$$ and complete $$Q$$ with $$\tilde Q$$ so that $$P=[Q\ \tilde Q]$$ is $$n\times n$$ orthogonal. Orthogonal matrices preserve norms:

$$
\Vert x\Vert_2^2=\Vert P^Tx\Vert_2^2=\Vert Q^Tx\Vert_2^2+\Vert\tilde Q^Tx\Vert_2^2.
$$

With $$x=y-X\beta=y-QR\beta$$:

$$
\Vert y-X\beta\Vert_2^2=\Vert Q^Ty-R\beta\Vert_2^2+\Vert\tilde Q^Ty\Vert_2^2,
$$

using $$Q^TQ=I$$ and $$\tilde Q^TQ=0$$. The second term doesn't depend on $$\beta$$, so solve $$R\beta=Q^Ty$$ exactly (back substitution). Cost: QR $$O(np^2)$$, plus $$Q^Ty$$ $$O(np)$$, plus back substitution $$O(p^2)$$. $$\tilde Q$$ is only used in the argument, never computed. (_Q:_ the cross term vanishes because $$\tilde Q^TQ=0$$.)

---

### 19.8 Sensitivity and conditioning (47:40–56:30)

If $$A$$ is close to singular, solving is numerically delicate. The distance in operator norm to the rank-$$k$$ matrices is exactly

$$
\min_{\operatorname{rank}(B)=k}\Vert A-B\Vert_{\mathrm{op}}=\sigma_{k+1}(A).
$$

A small $$\sigma_{k+1}$$ means $$A$$ is near a low-rank matrix.

**Perturbation theorem.** Let $$x_\epsilon$$ solve $$(A+\epsilon F)x_\epsilon=b+\epsilon f$$ (with $$x=x_0$$). Then

$$
\frac{\Vert x_\epsilon-x\Vert_2}{\Vert x\Vert_2}\le\kappa(A)\,\epsilon\Big(\frac{\Vert F\Vert_{\mathrm{op}}}{\Vert A\Vert_{\mathrm{op}}}+\frac{\Vert f\Vert_2}{\Vert b\Vert_2}\Big)+O(\epsilon^2),\qquad\kappa(A)=\frac{\sigma_{\max}(A)}{\sigma_{\min}(A)}.
$$

(Proof by Taylor expansion, on the slides.) **Takeaway:** with a poorly conditioned matrix, small rounding errors (e.g. in a computed factorization) can propagate into large errors in the solution.

**Cholesky vs. QR for least squares:**

- **Cholesky** works on $$X^TX$$: forming it is costly, and the sensitivity scales with $$\kappa(X^TX)=\kappa(X)^2$$.
- **QR** works on $$X$$ directly: sensitivity scales with $$\kappa(X)$$.

So Cholesky uses less memory and slightly fewer flops; **QR is more stable** (e.g. with highly correlated features). MATLAB's `\` picks between them via heuristics, and leans toward QR.

---

### 19.9 Indirect (iterative) methods (56:30–1:02:30)

**Direct methods** (factorizations) give the exact solution in a fixed number of operations, in exact arithmetic. **Indirect methods** produce iterates $$x^{(k)}\to x^\star$$, like every optimization method in this course. They are used mostly for very large, sparse systems. Paraphrasing **Tim Davis** (author of SuiteSparse, the sparse factorization code behind MATLAB's `\`): if your matrix fits comfortably in memory, use a direct method; consider indirect methods when memory becomes the issue.

**Jacobi and Gauss–Seidel** are coordinate descent on

$$
\phi(x)=\frac12x^TAx-b^Tx\qquad(A\succ0),
$$

whose minimizer solves $$Ax=b$$. Minimizing exactly over coordinate $$x_i$$:

- **Jacobi:** update all coordinates simultaneously from the previous iterate, $$x_i^{(k)}=\big(b_i-\sum_{j\ne i}a_{ij}x_j^{(k-1)}\big)/a_{ii}$$. **Trivially parallel**, but generally **doesn't converge**.
- **Gauss–Seidel:** cycle through coordinates using the **most recent** values. **Always converges** (for $$A\succ0$$), but it is sequential, which spurred much research on parallel convergent variants.

---

### 19.10 Gradient descent for linear systems (1:02:30–1:06:15)

Gradient descent on $$\phi$$: $$x^{(k)}=x^{(k-1)}+t_kr^{(k-1)}$$ with residual $$r=b-Ax=-\nabla\phi(x)$$. Each step is $$O(n^2)$$ (or less if sparse). For a quadratic, **exact line search** is available:

$$
t_k=\frac{r^Tr}{r^TAr}.
$$

**Convergence:** with $$\Vert z\Vert_A^2=z^TAz$$,

$$
\Vert x^{(k)}-x^\star\Vert_A\le\sqrt{1-\frac1{\kappa(A)}}\ \Vert x^{(k-1)}-x^\star\Vert_A,
$$

linear convergence. Reaching relative accuracy $$\epsilon$$ takes $$O(\kappa(A)\log(1/\epsilon))$$ iterations: with $$\kappa$$ in the thousands, that's a lot.

---

### 19.11 Conjugate gradient (1:06:15–1:14:00)

**The problem with gradient descent:** for large $$\kappa$$ the contours are elongated ellipses, and gradient steps zigzag across the valley. Successive directions lack **diversity**.

**Idea:** take steps $$x^{(k)}=x^{(k-1)}+t_kp^{(k)}$$ along directions that are **$$A$$-conjugate**:

$$
p^{(k)T}Ap^{(j)}=0\quad\text{for all } j<k,
$$

i.e. orthogonal in the coordinates rotated by $$A$$ ("conjugate" is a fancy word for $$A$$-orthogonal).

For a fixed direction $$p$$, the optimal step is $$t=p^Tr/(p^TAp)$$, which gives the decrease

$$
\phi(x^+)=\phi(x)-\frac12\frac{(p^Tr)^2}{p^TAp}.
$$

So we want two conflicting things: **$$A$$-conjugacy** (diversity) **and** alignment with $$r$$ (progress). Both are achieved by a simple recursion:

$$
p^{(k)}=r^{(k-1)}+\beta_kp^{(k-1)},\qquad\beta_k=-\frac{p^{(k-1)T}Ar^{(k-1)}}{p^{(k-1)T}Ap^{(k-1)}}.
$$

This makes $$p^{(k)}$$ $$A$$-conjugate to $$p^{(k-1)}$$ (and in fact to all previous directions). It is the residual plus a bit of the previous direction.

**Convergence:** also linear, but in $$O(\sqrt{\kappa(A)}\log(1/\epsilon))$$ iterations, versus $$O(\kappa\log(1/\epsilon))$$ for gradient descent. In exact arithmetic it terminates in at most $$n$$ steps. The analysis is intricate (Chebyshev polynomials) and still yields new proofs and algorithms.

{% include figure.liquid loading="eager" path="assets/img/convex-optimization/lecture-19/gd-vs-cg.svg" class="img-fluid rounded" zoomable=true %}

<div class="caption">On an ill-conditioned 2D quadratic, gradient descent with exact line search zigzags across the narrow valley, while conjugate gradient reaches the exact minimizer in n = 2 steps.</div>

**Experiment:** least squares with i.i.d. $$N(0,1)$$ features (not even ill-conditioned), comparing Jacobi, Gauss–Seidel, gradient descent and conjugate gradient. One iteration (a full pass for the coordinate methods) costs $$O(np)$$ for each, so comparing iterations is fair. Results: **Jacobi hovers or diverges**, gradient descent is slow, and Gauss–Seidel and CG are much faster, with CG slightly better on most problems. Gauss–Seidel's strength: it's coordinate descent, which **generalizes to many non-quadratic problems**, unlike CG. That motivates next lecture.

{% include figure.liquid loading="eager" path="assets/img/convex-optimization/lecture-19/iterative-solvers.svg" class="img-fluid rounded" zoomable=true %}

<div class="caption">A rerun of the comparison on 30 random least-squares problems (thin lines; thick lines are geometric means): Jacobi often fails to converge, gradient descent with exact steps is slow, and Gauss–Seidel and conjugate gradient converge much faster.</div>

---

### 19.12 Lecture 19 takeaways

- Flops: vector ops $$O(n)$$, dense matvec $$O(n^2)$$, dense matmat and dense solves $$O(n^3)$$. Sparsity, bandedness and low rank cut costs dramatically. Associate products wisely.
- Easy systems: diagonal $$O(n)$$, triangular $$O(n^2)$$ (forward/back substitution), orthogonal $$O(n^2)$$, banded $$O(nk^2)$$.
- **Factor once, solve many:** QR ($$\approx2n^3$$, for any tall matrix) and Cholesky ($$\approx n^3/3$$, for SPD), each $$O(n^2)$$ per solve.
- **Least squares:** Cholesky on $$X^TX$$ is cheaper but squares the condition number; **QR** on $$X$$ is more stable.
- Conditioning $$\kappa(A)=\sigma_{\max}/\sigma_{\min}$$ controls the sensitivity of solutions to perturbations.
- **Iterative methods:** Jacobi (parallel, may diverge), Gauss–Seidel (= coordinate descent, converges), gradient descent ($$O(\kappa\log1/\epsilon)$$), **conjugate gradient** ($$O(\sqrt\kappa\log1/\epsilon)$$, $$A$$-conjugate directions).

**Coming next (Lecture 20):** coordinate descent.
