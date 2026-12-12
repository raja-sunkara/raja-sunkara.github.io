---
layout: page
title: "Lecture 5: Conic Hierarchy and Gradient Descent"
description: "Second-order cone programs and the full LP/QP/SOCP/SDP/conic hierarchy, then gradient descent: interpretation, step sizes, backtracking, convergence rates (convex, strongly convex, nonconvex) and a proof for the nonconvex case."
lecture: 5
video: https://www.youtube.com/watch?v=VZVye_vOcrI
slides: https://www.stat.cmu.edu/~ryantibs/convexopt-F18/lectures/grad-descent.pdf
---

[&larr; All lectures]({{ '/convex-optimization/' | relative_url }}) · [Video](https://www.youtube.com/watch?v=VZVye_vOcrI) (~80 min) · [Slides](https://www.stat.cmu.edu/~ryantibs/convexopt-F18/lectures/grad-descent.pdf)

The first 24 minutes finish the canonical-problems slides ([canonical-probs.pdf](https://www.stat.cmu.edu/~ryantibs/convexopt-F18/lectures/canonical-probs.pdf)). The rest of the lecture covers gradient descent.

### 5.1 Conic programs revisited (1:20–4:20)

$$
\min_x\ c^Tx\quad\text{s.t.}\quad Ax=b,\ \ D(x)+d\in K,
$$

with $$K$$ a closed **convex cone** and $$D$$ linear.

- **LP:** $$D=I$$, $$d=0$$, $$K=\mathbb{R}^n_+$$ gives $$x\ge0$$, the standard-form LP.
- **SDP:** take $$K=\mathbb{S}^n_+$$ with a matrix variable.

Conic programs are so general that **CVX** casts whatever you give it into a conic program and runs a general (interior-point based) conic solver. That isn't necessarily the fastest approach for, say, an LP, but it's why CVX handles so many problems. Convex problems outside conic programming are "more exotic."

---

### 5.2 Second-order cone programs (4:20–9:45)

An **SOCP**:

$$
\min_x\ c^Tx\quad\text{s.t.}\quad \Vert D_ix+d_i\Vert_2\le e_i^Tx+f_i,\ i=1,\dots,p,\qquad Ax=b.
$$

Each constraint is convex: an $$\ell_2$$ norm of an affine function minus an affine function, all $$\le 0$$.

**SOCP $$\subseteq$$ conic.** The second-order cone is $$Q=\{(x,t):\Vert x\Vert_2\le t\}$$. Each constraint says exactly

$$
(D_ix+d_i,\ e_i^Tx+f_i)\in Q_i.
$$

Stacking all these affine functions into one long vector, the constraints say this vector lies in the **Cartesian product** $$Q_1\times\dots\times Q_p$$ (where $$A\times B=\{(a,b):a\in A,b\in B\}$$), itself a convex cone. So an SOCP is a conic program.

**LP $$\subseteq$$ SOCP.** Take $$D_i=0$$, $$d_i=0$$, $$e_i=e_i$$ (standard basis vector), $$f_i=0$$: the constraint reads $$0\le x_i$$, so the constraints together give $$x\ge0$$.

---

### 5.3 SOCP $$\subseteq$$ SDP via the Schur complement (9:45–15:35)

This is the key step to complete the hierarchy. (Proving "every QP is an SDP" directly, without hints, would be hard; SOCPs are the stepping stone.)

**Schur complement theorem.** For a symmetric block matrix with $$C\succ0$$,

$$
\begin{bmatrix}A & B\\ B^T & C\end{bmatrix}\succeq 0\iff A-BC^{-1}B^T\succeq 0.
$$

**Claim.** For $$t>0$$,

$$
\Vert x\Vert_2\le t\iff\begin{bmatrix}tI & x\\ x^T & t\end{bmatrix}\succeq 0.
$$

_Proof._ The lower-right block is the scalar $$t>0$$, so the Schur complement says the matrix is PSD iff

$$
tI-\frac{1}{t}xx^T\succeq0\iff t^2I-xx^T\succeq0.
$$

Taking $$a=x$$ in $$a^T(t^2I-xx^T)a\ge0$$ gives $$t^2\Vert x\Vert_2^2-\Vert x\Vert_2^4\ge0$$, i.e. $$\Vert x\Vert_2\le t$$. Conversely, the eigenvalues of $$t^2I-xx^T$$ are $$t^2$$ and $$t^2-\Vert x\Vert_2^2$$. ∎ (A student asked how to see the last step; Ryan gave the choice $$a=x$$ and also the smallest-eigenvalue view.)

With the affine functions inside the norm, introduce auxiliary variables plus equality constraints (e.g. $$y=D_ix+d_i$$, $$s=e_i^Tx+f_i$$) and apply the claim. Each SOC constraint becomes an LMI, so an SOCP is an SDP.

---

### 5.4 QP $$\subseteq$$ SOCP, completing the hierarchy (15:35–21:20)

A convex QP $$\min_x c^Tx+\frac12x^TQx$$ s.t. $$Dx\le d$$, $$Ax=b$$ is equivalent (slack variable $$t$$ for the quadratic) to

$$
\min_{x,t}\ c^Tx+t\quad\text{s.t.}\quad \tfrac12x^TQx\le t,\ \ Dx\le d,\ \ Ax=b.
$$

The objective and the old constraints are linear in $$(x,t)$$. The remaining step is the identity

$$
\tfrac12x^TQx\le t\iff\Big\Vert\Big(\tfrac{1}{\sqrt2}Q^{1/2}x,\ \tfrac12(1-t)\Big)\Big\Vert_2\le\tfrac12(1+t).
$$

_Proof._ $$Q^{1/2}$$ is the symmetric square root (from the eigendecomposition; $$Q^{1/2}Q^{1/2}=Q$$). Square both sides:

$$
\tfrac12x^TQx+\tfrac14(1-2t+t^2)\le\tfrac14(1+2t+t^2).
$$

Cancelling the common $$\tfrac14(1+t^2)$$ leaves $$\tfrac12x^TQx\le\tfrac12t+\tfrac12t=t$$. ∎

So **QP $$\subseteq$$ SOCP**, and the full hierarchy is

$$
\text{LP}\subseteq\text{QP}\subseteq\text{SOCP}\subseteq\text{SDP}\subseteq\text{Conic}\subseteq\text{Convex}.
$$

---

### 5.5 Ryan's (non-rigorous) opinions on the hierarchy (21:20–24:40)

- There is a **big gap between QPs and SDPs**. LPs and QPs are algorithmically easy; QPs give no trouble today unless absolutely enormous.
- **"The dirty secret of convex optimization":** we teach SDPs as if "everything's convex, life is good," but a generic SDP with ~1000 variables and dense linear equality constraints is **not** easy. Avoid SDPs if you can; if you can't, make sure the SDP is small or structured.
- _Q: what about SOCPs?_ He thinks of them as close to SDPs: fairly hard.
- Nice, large-scale-solvable exceptions exist: the **graphical lasso**, **trace-norm minimization** / matrix completion (to be solved with proximal gradient in a few lectures).

---

### 5.6 Gradient descent: setup (24:40–30:00)

This starts the first **algorithms unit: first-order methods**, which use only gradient information. Consider unconstrained, smooth convex minimization

$$
\min_x f(x),
$$

with $$f$$ convex and differentiable, $$\operatorname{dom}(f)=\mathbb{R}^n$$, optimal value $$f^\star$$, and a solution $$x^\star$$ that is **assumed to exist** (throughout the course).

**Gradient descent:** choose $$x^{(0)}\in\mathbb{R}^n$$ and repeat

$$
x^{(k)}=x^{(k-1)}-t_k\nabla f(x^{(k-1)}),\quad k=1,2,3,\dots
$$

Stop at some point (stopping rules below). The negative gradient points "downhill."

**Pictures.** On a convex function in 2D, runs from many starting points all converge to the same minimum (no local minima). On a nonconvex function, where you start determines where you end: paths can converge to a **stationary point** (zero gradient) that is not the global minimum.

---

### 5.7 Interpretation: minimizing a simple quadratic model (30:00–36:45)

At $$x$$, approximate $$f$$ by a second-order Taylor expansion, but **replace the Hessian by $$\frac1tI$$**:

$$
f(y)\approx f(x)+\nabla f(x)^T(y-x)+\frac{1}{2t}\Vert y-x\Vert_2^2.
$$

This throws away curvature information in favor of a spherical curvature model. Minimizing over $$y$$ (a convex quadratic: set the gradient $$\nabla f(x)+\frac1t(y-x)$$ to zero) gives

$$
x^+=\arg\min_y\Big\{f(x)+\nabla f(x)^T(y-x)+\frac{1}{2t}\Vert y-x\Vert_2^2\Big\}=x-t\nabla f(x),
$$

exactly the gradient step.

- Two parts: a **linear approximation** of $$f$$, plus a **proximity term** keeping $$y$$ near $$x$$ with weight $$\frac1{2t}$$. The linear part alone would send $$y$$ to infinity. Small $$t$$ means a heavy weight and tiny steps; large $$t$$ means bigger moves.
- Picture: at each iterate build the quadratic model (dotted), jump to its minimizer (red), repeat.
- _Q: why is this useful?_ The same idea motivates less obvious algorithms: **proximal gradient** is derived this way, and **Newton's method** is this idea with the true Hessian.

---

### 5.8 Choosing the step size (36:45–48:00)

**Fixed step size** $$t_k=t$$. Example: a 2D quadratic with minimum at $$(0,0)$$, shown as a contour plot.

- $$t$$ **too large:** gradient descent **diverges**, bouncing farther away each step.
- $$t$$ **too small:** after 100 steps it's still far away; the effective step shrinks because the gradient shrinks near the minimum.
- $$t$$ **"just right":** converges nicely. What "just right" means depends on curvature (the Lipschitz constant, below).

{% include figure.liquid loading="eager" path="assets/img/convex-optimization/lecture-05/step-sizes.svg" class="img-fluid rounded" zoomable=true %}

<div class="caption">Gradient descent on the quadratic f(x) = (x₁² + 10x₂²)/2 (L = 10): a step above 2/L zigzags outward, a tiny step crawls, and a well-chosen step converges quickly.</div>

**Backtracking line search** (popular in practice). Fix $$0<\beta<1$$ and $$0<\alpha\le\frac12$$ before running. At each iteration:

1. Start with $$t=t_{\mathrm{init}}$$ (e.g. $$t=1$$).
2. While $$f(x-t\nabla f(x))>f(x)-\alpha t\Vert\nabla f(x)\Vert_2^2$$, shrink $$t\leftarrow\beta t$$.
3. Take the step $$x^+=x-t\nabla f(x)$$.

Textbooks often fix $$\alpha=\frac12$$, leaving one parameter.

_Q: where does the condition come from?_ For a generic direction $$\Delta x$$ (here $$-\nabla f(x)$$), the tangent line $$f(x)+t\nabla f(x)^T\Delta x$$ lies **below** $$f$$ by convexity (first-order characterization), so you can't hope to achieve it. Reduce its slope by the factor $$\alpha$$ and accept $$t$$ once the actual function value is below this "$$\alpha$$-fraction" line, i.e. you made at least a fraction $$\alpha$$ of the predicted decrease.

_Example:_ with $$\alpha=\beta=0.5$$ on the same quadratic, backtracking adapts the step and reaches the optimum in **12 gradient steps** (40 total inner steps counting the checks), about as good as the best fixed step, but **without knowing anything about the function in advance**.

{% include figure.liquid loading="eager" path="assets/img/convex-optimization/lecture-05/backtracking.svg" class="img-fluid rounded" zoomable=true %}

<div class="caption">One backtracking search on the same quadratic: the trial step t = 0.2 lies above the red α-line, so it is halved; t = 0.1 achieves the required fraction of the tangent-line decrease and is accepted.</div>

**Exact line search:** $$t=\arg\min_{s\ge0}f(x-s\nabla f(x))$$, a 1D **convex** problem (a convex function restricted to a line). Usually not possible exactly, and approximate univariate solvers are typically **more expensive than backtracking** without better overall convergence, so it's rarely used except for simple problems.

---

### 5.9 Convergence analysis: convex case (48:00–56:30)

**Assumption:** $$f$$ convex and differentiable with **$$L$$-Lipschitz gradient**:

$$
\Vert\nabla f(x)-\nabla f(y)\Vert_2\le L\Vert x-y\Vert_2\quad\text{for all } x,y.
$$

If $$f$$ is twice differentiable this is equivalent to $$\nabla^2f(x)\preceq LI$$ (largest Hessian eigenvalue at most $$L$$), a bound on curvature.

> **Theorem.** Gradient descent with fixed step size $$t\le 1/L$$ satisfies
>
> $$f(x^{(k)})-f^\star\ \le\ \frac{\Vert x^{(0)}-x^\star\Vert_2^2}{2tk}.$$
>
> With backtracking, the same holds with $$t$$ replaced by $$t_{\min}=\min\{1,\beta/L\}$$.

- It holds for any solution $$x^\star$$; take the one closest to $$x^{(0)}$$.
- With $$t=1/L$$ (the largest allowed) the bound is $$L\Vert x^{(0)}-x^\star\Vert_2^2/(2k)$$. Backtracking loses only the factor $$\beta$$ (e.g. 0.9).
- The proof starts from the quadratic upper bound implied by the Lipschitz gradient; it was not done in lecture. Ryan proves an easier, related result instead (§5.12).

**Reading rates.** The bound is $$O(1/k)$$. Equivalently, to get $$f(x^{(k)})-f^\star\le\epsilon$$, set $$C/k=\epsilon$$, giving $$k=O(1/\epsilon)$$ iterations. The two views are equivalent but look different for other rates: e.g. a rate $$O(1/k^2)$$ means $$O(1/\sqrt{\epsilon})$$ iterations.

---

### 5.10 Strong convexity and conditioning (56:30–1:07:40)

**Assumption:** additionally, $$f$$ is **$$m$$-strongly convex**. Lipschitz gradient gives a quadratic **upper** bound and strong convexity a quadratic **lower** bound, so $$f$$ is sandwiched between two quadratics, curvature between $$m$$ and $$L$$.

> **Theorem.** With fixed step $$t\le 2/(m+L)$$ (or backtracking),
>
> $$f(x^{(k)})-f^\star\ \le\ c^k\,\frac{L}{2}\Vert x^{(0)}-x^\star\Vert_2^2,\qquad 0<c<1.$$

So the rate is $$O(c^k)$$, i.e. $$O(\log(1/\epsilon))$$ iterations, versus $$O(1/\epsilon)$$ without strong convexity. _Illustration:_ with $$\epsilon=2^{-6}$$ (log base 2) that's roughly 6 versus 64 iterations; the gap explodes for small $$\epsilon$$.

{% include figure.liquid loading="eager" path="assets/img/convex-optimization/lecture-05/rates.svg" class="img-fluid rounded" zoomable=true %}

<div class="caption">Real gradient-descent runs on log scale: strongly convex quadratics converge linearly with a slope that worsens as the condition number L/m grows, while f(x) = x⁴ (not strongly convex) converges only sublinearly.</div>

- This is called **linear convergence** ("oddly"): on a plot with a log-scale $$y$$-axis, $$f(x^{(k)})-f^\star$$ goes down along a straight line (Boyd & Vandenberghe's figure).
- **The contraction factor $$c$$ depends on the condition number** $$\lambda_{\max}(\nabla^2 f)/\lambda_{\min}(\nabla^2 f)\le L/m$$. As $$L/m$$ grows, $$c\to 1$$ and convergence slows dramatically. This is visible in practice, not just in the bound: functions curved a lot in some directions and little in others make gradient descent slow. Second-order methods remedy this.
- _Q: what if $$f$$ is only strongly convex near the optimum?_ There are results giving **local linear convergence** once you're close enough; worst-case global analyses don't tell the whole story.

**Example: least squares** $$f(\beta)=\frac12\Vert y-X\beta\Vert_2^2$$, with $$\nabla f(\beta)=-X^T(y-X\beta)$$ ("you should get a tattoo") and $$\nabla^2f(\beta)=X^TX$$, constant in $$\beta$$.

- **Lipschitz gradient** holds with $$L=\sigma_{\max}^2(X)=\lambda_{\max}(X^TX)$$. Computing it for big $$X$$ is costly, so use backtracking.
- **Strong convexity** needs $$m=\sigma_{\min}^2(X)>0$$. If $$p>n$$, $$X^TX$$ is singular, $$m=0$$, and there is no linear rate. Even when $$p\le n$$, **correlated features** make $$\sigma_{\max}^2(X)/\sigma_{\min}^2(X)$$ huge, so $$c\approx1$$.

---

### 5.11 Practicalities, optimality of rates, and nonconvex functions (1:07:40–1:14:40)

**Stopping rule:** stop when $$\Vert\nabla f(x)\Vert_2$$ is small (the gradient is zero at a solution). If $$f$$ is $$m$$-strongly convex,

$$
\Vert\nabla f(x)\Vert_2\le\sqrt{2m\epsilon}\ \Longrightarrow\ f(x)-f^\star\le\epsilon.
$$

Duality gaps (later) give better stopping rules.

**Pros:** simple; each iteration is cheap (no linear systems, just a vector update once the gradient is known); fast for well-conditioned, strongly convex problems.
**Cons:** often slow, because many problems aren't strongly convex or are poorly conditioned; **can't handle nondifferentiable functions**. Later lectures fix these.

**Can first-order methods beat $$O(1/\epsilon)$$?** A **first-order method** is one whose iterates satisfy

$$
x^{(k)}\in x^{(0)}+\operatorname{span}\{\nabla f(x^{(0)}),\dots,\nabla f(x^{(k-1)})\}.
$$

Gradient descent is one (by induction). **Nesterov's theorem** (early 1980s): for any $$k\le(n-1)/2$$ and any starting point, there is a convex $$f$$ with $$L$$-Lipschitz gradient such that any first-order method satisfies

$$
f(x^{(k)})-f^\star\ge\frac{3L\Vert x^{(0)}-x^\star\Vert_2^2}{32(k+1)^2}.
$$

The lower bound is $$1/k^2$$, while gradient descent achieves $$1/k$$. Nesterov wasn't loose ("very rarely the case"): gradient descent is suboptimal, and **accelerated gradient descent** (also Nesterov) achieves $$O(1/k^2)$$, i.e. $$O(1/\sqrt\epsilon)$$. It's coming in a few lectures.

**Nonconvex case.** With $$f$$ differentiable with $$L$$-Lipschitz gradient but **not** convex, global optimality is too much to ask. Aim for **$$\epsilon$$-stationarity**, $$\Vert\nabla f(x)\Vert_2\le\epsilon$$.

> **Theorem.** Gradient descent with $$t\le1/L$$ satisfies
>
> $$\min_{i=0,\dots,k}\Vert\nabla f(x^{(i)})\Vert_2\ \le\ \sqrt{\frac{2\big(f(x^{(0)})-f^\star\big)}{t(k+1)}}.$$

So an $$\epsilon$$-stationary point is found within $$O(1/\epsilon^2)$$ iterations. (The min is needed because gradient norms need not decrease monotonically. $$f^\star$$ is the global optimal value, just a constant here.) Remarkably, **this rate cannot be improved** over this class by any deterministic algorithm (Carmon, Duchi, Hinder & Sidford, posted the previous year). Lower bounds for nonconvex problems are an active topic.

---

### 5.12 Proof of the nonconvex result (1:14:40–1:20:30)

**Step 1: Quadratic upper bound.** An $$L$$-Lipschitz gradient implies, for all $$x,y$$,

$$
f(y)\le f(x)+\nabla f(x)^T(y-x)+\frac L2\Vert y-x\Vert_2^2.
$$

**Step 2: Plug in the gradient step.** $$y=x^+=x-t\nabla f(x)$$:

$$
f(x^+)\le f(x)-t\Vert\nabla f(x)\Vert_2^2+\frac{Lt^2}{2}\Vert\nabla f(x)\Vert_2^2=f(x)-t\Big(1-\frac{Lt}{2}\Big)\Vert\nabla f(x)\Vert_2^2.
$$

**Step 3: Rearrange.** Let $$w=t(1-Lt/2)$$. For $$t\le1/L$$, $$w\ge t/2>0$$, so

$$
\Vert\nabla f(x)\Vert_2^2\le\frac1w\big(f(x)-f(x^+)\big).
$$

**Step 4: Telescope.** over iterations $$i=0,\dots,k$$:

$$
\sum_{i=0}^k\Vert\nabla f(x^{(i)})\Vert_2^2\le\frac1w\big(f(x^{(0)})-f(x^{(k+1)})\big)\le\frac1w\big(f(x^{(0)})-f^\star\big).
$$

**Step 5: Lower bound the sum.** by $$(k+1)$$ times its smallest term:

$$
(k+1)\min_{i}\Vert\nabla f(x^{(i)})\Vert_2^2\le\frac{f(x^{(0)})-f^\star}{w}\le\frac{2(f(x^{(0)})-f^\star)}{t}.
$$

Divide by $$k+1$$ and take square roots. ∎

The convergence proof for convex functions follows similar steps and is only slightly harder.

---

### 5.13 Lecture 5 takeaways

- **SOCPs** ($$\Vert D_ix+d_i\Vert_2\le e_i^Tx+f_i$$) are conic programs over products of second-order cones. Through the **Schur complement** they are SDPs, and every **QP is an SOCP**. Hierarchy: LP $$\subseteq$$ QP $$\subseteq$$ SOCP $$\subseteq$$ SDP $$\subseteq$$ conic.
- Practically: LPs and QPs are easy; **generic SDPs are hard** ("the dirty secret").
- **Gradient descent** minimizes a linear approximation plus a $$\frac{1}{2t}\Vert y-x\Vert_2^2$$ proximity term.
- Step sizes: too big diverges, too small crawls; **backtracking** adapts automatically; exact line search is rarely worth it.
- Rates: **$$O(1/k)$$** for convex with $$L$$-Lipschitz gradient ($$t\le1/L$$); **linear $$O(c^k)$$** with strong convexity, where $$c$$ worsens with the **condition number** $$L/m$$; **$$O(1/\epsilon^2)$$** to $$\epsilon$$-stationarity for nonconvex (unimprovable).
- Nesterov's lower bound $$\Omega(1/k^2)$$ shows gradient descent is **not optimal** among first-order methods; acceleration closes the gap.

**Coming next (Lecture 6):** how convergence proofs are structured in general, then subgradients for nondifferentiable functions.
