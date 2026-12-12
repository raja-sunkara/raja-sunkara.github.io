---
layout: page
title: "Lecture 15: Equality-Constrained Newton and the Barrier Method"
description: "Newton's method with equality constraints (KKT system), a quasi-Newton preview, the log barrier, the central path and its LP geometry, dual points and the m/t duality gap, central path as perturbed KKT, the barrier method, its convergence and self-concordance, feasibility methods, and a history of interior-point methods."
lecture: 15
video: https://www.youtube.com/watch?v=s8-O28F-YE4
slides: https://www.stat.cmu.edu/~ryantibs/convexopt-F18/lectures/barr-method.pdf
---

[&larr; All lectures]({{ '/convex-optimization/' | relative_url }}) · [Video](https://www.youtube.com/watch?v=s8-O28F-YE4) (~69 min) · [Slides](https://www.stat.cmu.edu/~ryantibs/convexopt-F18/lectures/barr-method.pdf)

The first 11 minutes finish the [Newton's method slides](https://www.stat.cmu.edu/~ryantibs/convexopt-F18/lectures/newton.pdf) (equality constraints); the rest is the barrier method.

### 15.1 Newton's method with equality constraints (0:00–9:50)

Problem: $$\min_xf(x)$$ s.t. $$Ax=b$$, with $$f$$ convex and twice differentiable. Three approaches.

**Option 1: eliminate the constraints.** Write $$x=Fy+x_0$$, where $$Ax_0=b$$ and the columns of $$F$$ span $$\operatorname{null}(A)$$, and minimize $$f(Fy+x_0)$$. _Q (class discussion): why is this often bad for Newton?_ The new Hessian is $$F^T\nabla^2f(Fy+x_0)F$$. Even if $$\nabla^2f$$ is **diagonal** (trivial Newton systems), $$F$$ from an SVD is generically **dense**, and the structure is destroyed.

**Option 2: go to the dual.** The dual function is $$g(v)=-f^*(-A^Tv)-b^Tv$$, unconstrained. If $$f^*$$ is computable, run Newton on the dual and recover the primal (dual decomposition, later).

**Option 3: equality-constrained Newton** (the most straightforward): start at a feasible $$x^{(0)}$$ ($$Ax^{(0)}=b$$), and choose each step to minimize the quadratic model **subject to staying feasible**:

$$
v=\arg\min_{z:\ Az=0}\ \nabla f(x)^Tz+\frac12z^T\nabla^2f(x)z.
$$

By the KKT conditions for equality-constrained quadratics (Lecture 12), $$v$$ solves

$$
\begin{bmatrix}\nabla^2f(x)&A^T\\A&0\end{bmatrix}\begin{bmatrix}v\\w\end{bmatrix}=\begin{bmatrix}-\nabla f(x)\\0\end{bmatrix},
$$

the **KKT matrix** system: slightly bigger than $$\nabla^2f(x)v=-\nabla f(x)$$. Discard $$w$$. This exploits structure in both $$\nabla^2f$$ and $$A$$. Everything else (backtracking, convergence theory) carries over, and the iterates stay feasible.

**Quasi-Newton preview.** Replace $$\nabla^2f(x)$$ by an approximation $$H$$ that is easy to store and solve with. These methods sit between first- and second-order: **superlinear** convergence (faster than linear, slower than quadratic) at $$O(n^2)$$ cost per step (BFGS and friends), versus $$O(n^3)$$ for dense Newton and $$O(n)$$ for gradient descent. Full lecture in about a week.

---

### 15.2 Where interior-point methods fit (11:40–15:30)

A hierarchy of convex problems by difficulty:

1. **Unconstrained quadratic:** closed form (solve a linear system).
2. **Equality-constrained quadratic:** closed form via the KKT linear system.
3. **Equality-constrained smooth:** Newton reduces it to a _sequence_ of case 2.
4. **Equality + inequality constrained smooth:** so far only projected gradient handles it, if projection is easy (often not), and it loses Newton's speed.

**Interior-point methods reduce case 4 to a sequence of case-3 problems**, which Newton then handles.

---

### 15.3 The log barrier (15:30–21:00)

Problem:

$$
\min_x\ f(x)\quad\text{s.t.}\quad h_i(x)\le0,\ i=1,\dots,m,\qquad Ax=b,
$$

with $$f$$ and $$h_i$$ convex and twice differentiable. We assume the strictly feasible set $$\{x:h_i(x)<0\ \forall i,\ Ax=b\}$$ is nonempty, so **Slater** gives strong duality. The **log barrier** is

$$
\phi(x)=-\sum_{i=1}^m\log\big(-h_i(x)\big),\qquad\operatorname{dom}(\phi)=\{x:h_i(x)<0\ \forall i\}.
$$

**Motivation.** Ignoring equalities, the problem equals $$\min f(x)+\sum_iI_{\{h_i\le0\}}(x)$$. Approximate each indicator by the smooth $$-\frac1t\log(-h_i(x))$$, which gets more accurate as $$t$$ grows:

$$
\min_x\ f(x)+\frac1t\phi(x).
$$

{% include figure.liquid loading="eager" path="assets/img/convex-optimization/lecture-15/log-barrier.svg" class="img-fluid rounded" zoomable=true %}

<div class="caption">The indicator of u ≤ 0 (black) and its log-barrier approximations −(1/t) log(−u): as t increases, the barrier stays near zero over more of the feasible region and blows up only near the boundary.</div>

**Derivatives** (chain rule; worth practicing, since interior-point work uses them constantly):

$$
\nabla\phi(x)=-\sum_{i=1}^m\frac{1}{h_i(x)}\nabla h_i(x),\qquad
\nabla^2\phi(x)=\sum_{i=1}^m\frac{1}{h_i(x)^2}\nabla h_i(x)\nabla h_i(x)^T-\sum_{i=1}^m\frac{1}{h_i(x)}\nabla^2h_i(x).
$$

---

### 15.4 The central path (21:00–29:50)

The **barrier problem** (rescaled by $$t$$ for convenience) is

$$
\min_x\ tf(x)+\phi(x)\quad\text{s.t.}\quad Ax=b,
$$

with solution $$x^\star(t)$$. As $$t$$ varies, $$x^\star(t)$$ traces the **central path**, and we hope $$x^\star(t)\to x^\star$$ as $$t\to\infty$$.

**Why not just take $$t$$ huge?** (1) It is numerically unstable. (2) Newton from an arbitrary start takes a long time to reach its quadratic phase. Instead, **traverse the path**: solve for increasing $$t$$, warm-starting each solve at the previous solution. For small $$t$$ the problem is smooth and easy, and careful increases keep Newton in its fast phase throughout.

**LP example.** For $$\min c^Tx$$ s.t. $$Dx\le e$$, the barrier problem is $$\min_x tc^Tx-\sum_i\log(e_i-d_i^Tx)$$ (convex: $$-\log$$ of an affine function). Optimality:

$$
tc+\sum_{i=1}^m\frac{1}{e_i-d_i^Tx^\star(t)}d_i=0,
$$

so **$$\nabla\phi(x^\star(t))$$ is parallel to $$-c$$**: $$x^\star(t)$$ is where a barrier contour is tangent to a level set of the objective. As $$t$$ grows, the central path moves through the **interior** of the polyhedron toward the optimal vertex, hence "interior-point method."

{% include figure.liquid loading="eager" path="assets/img/convex-optimization/lecture-15/central-path.svg" class="img-fluid rounded" zoomable=true %}

<div class="caption">The central path of a small LP, computed with Newton's method: it starts at the analytic center (the minimizer of the barrier alone) and moves through the interior of the polygon toward the optimal vertex as t increases.</div>

---

### 15.5 Dual points from the central path and the $$m/t$$ gap (29:50–38:30)

KKT conditions for the barrier problem (only equality constraints, so just stationarity and primal feasibility):

$$
t\nabla f(x^\star(t))-\sum_i\frac{1}{h_i(x^\star(t))}\nabla h_i(x^\star(t))+A^Tw=0,\qquad Ax^\star(t)=b,\quad h_i(x^\star(t))<0.
$$

$$x^\star(t)$$ is feasible for the original problem, but $$w$$ is a dual variable for the _barrier_ problem, which we don't care about. What we want is a **dual-feasible point for the original problem**. Define

$$
u_i^\star(t)=-\frac{1}{t\,h_i(x^\star(t))},\qquad v^\star(t)=\frac wt.
$$

- $$u_i^\star(t)>0$$ since $$h_i<0$$.
- Dividing the stationarity condition by $$t$$ gives $$\nabla f(x^\star(t))+\sum_iu_i^\star(t)\nabla h_i(x^\star(t))+A^Tv^\star(t)=0$$: **$$x^\star(t)$$ minimizes the original Lagrangian** at $$(u^\star(t),v^\star(t))$$, so $$g(u^\star(t),v^\star(t))>-\infty$$. Dual feasible.

**Duality gap.** Since $$x^\star(t)$$ minimizes $$L(\cdot,u^\star(t),v^\star(t))$$,

$$
g(u^\star(t),v^\star(t))=f(x^\star(t))+\sum_iu_i^\star(t)h_i(x^\star(t))+v^\star(t)^T(Ax^\star(t)-b)=f(x^\star(t))-\frac mt.
$$

So

$$
f(x^\star(t))-f^\star\ \le\ \frac mt.
$$

After solving the barrier problem, we're **at most $$m/t$$ from optimal** ($$m$$ = number of inequality constraints). This gives a stopping rule, and it proves $$x^\star(t)\to$$ optimal as $$t\to\infty$$. All from simple calculations.

---

### 15.6 The central path as perturbed KKT (38:30–44:10)

Rewrite the barrier KKT conditions with $$u_i=-1/(th_i(x))$$ and $$v=w/t$$:

$$
\begin{aligned}
&\nabla f(x)+\sum_iu_i\nabla h_i(x)+A^Tv=0,\\
&u_i\,h_i(x)=-\frac1t,\quad i=1,\dots,m,\\
&h_i(x)\le0,\quad Ax=b,\quad u_i\ge0.
\end{aligned}
$$

These are **exactly the KKT conditions of the original problem**, except complementary slackness $$u_ih_i(x)=0$$ is replaced by **$$u_ih_i(x)=-1/t$$**. As $$t\to\infty$$ we recover KKT. No barrier function appears at all; this alternative motivation of the central path is the launching point for **primal–dual interior-point methods** next lecture.

---

### 15.7 The barrier method (44:10–50:00)

Fix $$t^{(0)}>0$$ and $$\mu>1$$.

- **Initial centering step:** use Newton to solve the barrier problem at $$t=t^{(0)}$$, giving $$x^{(0)}$$.
- **For $$k=1,2,3,\dots$$:**
  - set $$t^{(k)}=\mu\,t^{(k-1)}$$ (e.g. $$t=1,5,25,125,\dots$$ for $$\mu=5$$);
  - **centering step:** solve the barrier problem at $$t=t^{(k)}$$ with Newton, **initialized at $$x^{(k-1)}$$**, giving $$x^{(k)}$$;
  - **stop** when $$m/t^{(k)}\le\epsilon$$.

**Inner iterations** are Newton steps (with backtracking) and **outer iterations** are centering steps. The trade-offs:

- $$\mu$$ too small means many outer iterations; $$\mu$$ too large means warm starts are poor, so each centering takes many Newton steps.
- $$t^{(0)}$$ too large means the first centering is hard; too small means many outer iterations.

**Remarkably robust** to these choices in practice, one reason interior-point methods power commercial solvers (**CPLEX, Gurobi, MOSEK**; free for academic use) for generic LPs, QPs and SDPs with little parameter fiddling.

**Example** (B&V): a small LP with 50 variables and 100 inequality constraints. $$\mu=2$$ takes about 80 total Newton iterations; $$\mu=50$$ or $$150$$ takes about 40. A 75× change in $$\mu$$ only halves the work. Count **total** Newton iterations for a fair comparison.

{% include figure.liquid loading="eager" path="assets/img/convex-optimization/lecture-15/barrier-mu.svg" class="img-fluid rounded" zoomable=true %}

<div class="caption">The barrier method on a random LP with 50 variables and 100 inequalities: each step of a staircase is one centering step, and larger μ uses fewer, slightly longer centerings, but the total Newton work changes only modestly across μ = 2, 50, 150.</div>

---

### 15.8 Convergence analysis (50:00–59:40)

**Coarse result.** If every centering is solved exactly, after $$k$$ outer iterations the gap is $$m/(\mu^kt^{(0)})$$, so reaching accuracy $$\epsilon$$ takes

$$
\left\lceil\frac{\log\big(m/(t^{(0)}\epsilon)\big)}{\log\mu}\right\rceil
$$

centering steps. This is only a consequence of the multiplicative update, not yet a full account. In practice each centering takes a roughly **constant** number of Newton steps, because the multiplicative update keeps Newton in its quadratic phase. Examples: random LPs with increasing $$m$$ (and $$n=2m$$) show linear convergence of the gap in total Newton steps, with the iteration count growing only very slowly in $$m$$.

_Q: does the analysis suggest a choice of $$\mu$$?_ Possibly via the self-concordant analysis, though not in readily available quantities. _Q: why Newton for centering rather than gradient descent?_ The method is designed so each centering is fast because Newton reaches its quadratic phase; gradient descent would need many iterations.

**Self-concordant analysis** (Nesterov & Nemirovski; see B&V §11.5). If $$tf+\phi$$ is self-concordant and the original problem has bounded sublevel sets, then with inexact centering the **total number of Newton iterations** to reach $$\epsilon$$-accuracy is of the same order as the number of centering steps,

$$
O\Big(\log\frac{m}{t^{(0)}\epsilon}\Big),
$$

with constants depending only on the backtracking parameters, not on $$f$$ or $$h_i$$. Self-concordance holds when all $$f$$, $$h_i$$ are **linear or quadratic**, which covers **LPs, QPs and QCQPs**. "The greatest achievement of self-concordance theory."

---

### 15.9 Feasibility methods (phase I) (59:40–1:03:50)

The barrier method needs a **strictly feasible start** ($$h_i(x)<0$$, $$Ax=b$$), which is non-trivial to find. (Primal–dual methods can start infeasible.) **Phase I** finds one, **phase II** runs the barrier method; both use barrier/Newton.

**Phase I problem:**

$$
\min_{x,s}\ s\quad\text{s.t.}\quad h_i(x)\le s,\ i=1,\dots,m,\qquad Ax=b.
$$

A strictly feasible start is easy here (take $$s$$ large). Run the barrier method and **stop as soon as $$s<0$$**: then $$x$$ is strictly feasible for the original problem.

**Variant (sum of infeasibilities):**

$$
\min_{x,s}\ \mathbf1^Ts\quad\text{s.t.}\quad h_i(x)\le s_i,\ s\ge0,\ Ax=b.
$$

One slack per constraint. If it can't reach 0, the nonzero $$s_i$$ identify **which constraints are hardest to satisfy**, which helps diagnose infeasibility.

---

### 15.10 A short history of interior-point methods (1:03:50–1:09:29)

"Interior-point methods were to our parents' generation what first-order methods and SGD are to ours."

- **Dantzig's simplex method:** finds the **exact** LP solution with perfect arithmetic by moving from vertex to vertex. It is not iterative in the "until $$\epsilon$$" sense like every other method in this course. But some LPs take $$2^n$$ steps: **not polynomial time**, which sparked a worldwide quest.
- **Khachiyan (1979):** the first polynomial-time LP algorithm, a variant of the **ellipsoid method**: a theoretical landmark, practically weak.
- **Karmarkar (1984):** the first (polynomial-time) **interior-point method** for LPs, efficient in practice. Patented; the patent expired in 2006.
- **Renegar (1988):** a Newton-based interior-point method, for a long time the best known complexity for LPs, QPs and smooth convex problems with smooth inequality and linear equality constraints. Close to the primal–dual method of next lecture.
- **Lee, Sidford & Wong (2015):** a **cutting-plane** method with better worst-case complexity for general convex problems: complicated, still "circling" the community.
- Modern solvers (e.g. CPLEX) run **both** interior-point and simplex methods and use heuristics (or parallel threads) to decide which to use.

---

### 15.11 Lecture 15 takeaways

- **Equality-constrained Newton:** start feasible and solve the KKT system $$\begin{bmatrix}\nabla^2f&A^T\\A&0\end{bmatrix}\begin{bmatrix}v\\w\end{bmatrix}=\begin{bmatrix}-\nabla f\\0\end{bmatrix}$$. It preserves structure, unlike eliminating constraints.
- Interior-point methods turn inequality-constrained problems into **sequences of equality-constrained Newton problems**.
- **Log barrier** $$\phi=-\sum\log(-h_i)$$; **central path** $$x^\star(t)=\arg\min\{tf+\phi:\ Ax=b\}$$. For LPs, $$\nabla\phi\parallel-c$$ along a path through the interior.
- $$u_i^\star(t)=-1/(th_i(x^\star(t)))$$ is dual feasible and the **duality gap is exactly $$m/t$$**.
- The central path solves **perturbed KKT**: $$u_ih_i=-1/t$$ instead of $$0$$.
- **Barrier method:** multiply $$t$$ by $$\mu$$, warm-start Newton, stop at $$m/t\le\epsilon$$. Robust to $$\mu$$ and $$t^{(0)}$$; about $$\log(m/(t^{(0)}\epsilon))/\log\mu$$ centerings with a few Newton steps each; a self-concordant, scale-free analysis.
- **Phase I** finds a strictly feasible point by minimizing a slack $$s$$.

**Coming next (Lecture 16):** primal–dual interior-point methods.
