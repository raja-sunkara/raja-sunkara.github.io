---
layout: page
title: "Lecture 23: Frank–Wolfe (Conditional Gradient) Method"
description: "The Frank–Wolfe method: replacing projections with a linear minimization oracle, updates for norm-ball constraints (l1, lp, trace norm), comparison with projected and proximal gradient, the built-in duality gap, convergence via the curvature constant, affine invariance, inexact updates, variants, and path following."
lecture: 23
video: https://www.youtube.com/watch?v=1eaLgYq7tlY
slides: https://www.stat.cmu.edu/~ryantibs/convexopt-F18/lectures/frank-wolfe.pdf
---

[&larr; All lectures]({{ '/convex-optimization/' | relative_url }}) · [Video](https://www.youtube.com/watch?v=1eaLgYq7tlY) (~77 min) · [Slides](https://www.stat.cmu.edu/~ryantibs/convexopt-F18/lectures/frank-wolfe.pdf)

### 23.1 Where Frank–Wolfe fits (0:00–3:15)

Tibshirani calls this the last "need-to-know" method of the course, alongside coordinate descent and ADMM. Like them, it is an old method (Frank and Wolfe, 1956) that was largely forgotten by the optimization community and then became popular again because it suits many modern statistics and machine learning problems. Much of the revival is due to the work of **Martin Jaggi**.

Quick ADMM recap: for $$\min f(x)+g(z)$$ s.t. $$Ax+Bz=c$$, ADMM alternates minimizing the augmented Lagrangian over $$x$$ and over $$z$$, then takes a dual ascent step. It converges like a first-order method, applies very broadly (including SDPs that are hard for interior-point methods), and with a consensus formulation it parallelizes.

---

### 23.2 Motivation: projected gradient descent (3:15–8:45)

For $$\min_xf(x)$$ subject to $$x\in C$$ (with $$f$$ convex and differentiable, $$C$$ convex), **projected gradient descent** takes

$$
x^{(k)}=P_C\big(x^{(k-1)}-t_k\nabla f(x^{(k-1)})\big),
$$

a gradient step followed by a projection back onto $$C$$. The gradient step is the minimizer of a local quadratic model,

$$
x-t\nabla f(x)=\arg\min_y\ \nabla f(x)^T(y-x)+\frac{1}{2t}\Vert y-x\Vert_2^2,
$$

and we then project. The catch is the projection, which is a case-by-case question:

- For a general polyhedron $$\{x:Ax\leq b\}$$, projecting is itself a QP, which is hard in general.
- For special polyhedra it can be cheap: projection onto the probability simplex takes linear time.

Small changes in the form of the constraint can change the cost of projection dramatically. Frank–Wolfe changes **both** steps: it uses a linear model instead of a quadratic one, and it never projects.

---

### 23.3 The Frank–Wolfe method (8:45–18:00)

**Why not "linearize, then project"?** _Class Q._ Minimizing a linear function $$a^Ty$$ over all of $$\mathbb{R}^n$$ sends $$y$$ off to infinity unless $$a=0$$, so the unconstrained minimizer of a linear model makes no sense.

**Frank and Wolfe's idea:** minimize the linear approximation **over the constraint set** directly:

$$
s^{(k-1)}\in\arg\min_{s\in C}\ \nabla f(x^{(k-1)})^Ts,
$$

$$
x^{(k)}=(1-\gamma_k)\,x^{(k-1)}+\gamma_k\,s^{(k-1)}.
$$

- The map from the gradient to $$s$$ is called the **linear minimization oracle** (LMO). It is a different rule from projection, and the reason Frank–Wolfe is useful is that the LMO is often available in closed form when projections are, and frequently even when they are not.
- (The term $$\nabla f(x)^Tx$$ in the linear approximation $$\nabla f(x)^T(s-x)$$ is a constant, so it can be dropped.)
- Simply setting $$x^{(k)}=s^{(k-1)}$$ does **not** converge in general. The second clever idea is to move only partway toward $$s$$.
- **Default step sizes:** $$\gamma_k=2/(k+1)$$, chosen because they make the convergence proof clean. They are not the only option (§23.8).
- **Feasibility is automatic:** $$s\in C$$ by construction, $$x^{(k-1)}\in C$$ by induction, and $$C$$ is convex, so the convex combination stays in $$C$$. No projection is ever needed.
- Equivalent form: $$x^{(k)}=x^{(k-1)}+\gamma_k\big(s^{(k-1)}-x^{(k-1)}\big)$$, a step of size $$\gamma_k$$ in the direction $$s-x$$. Since $$\gamma_k\sim 1/k$$, we move a smaller and smaller fraction of the way toward the LMO's point as we go.

**Picture (from Jaggi):** at the current $$x$$, draw the tangent plane to $$f$$. The point of $$C$$ (called $$D$$ in Jaggi's figure) that minimizes this plane is $$s$$, typically an extreme point of $$C$$. We then step from $$x$$ partway toward $$s$$.

{% include figure.liquid loading="eager" path="assets/img/convex-optimization/lecture-23/fw-geometry.svg" class="img-fluid rounded" zoomable=true %}

<div class="caption">Over the ℓ1 ball the linear minimization oracle always returns a vertex, so Frank–Wolfe (red) zigzags between the vertices (1, 0) and (0, 1) as it closes in on the solution on that edge, while projected gradient (black) moves straight there.</div>

---

### 23.4 Norm constraints: the LMO is a dual-norm subgradient (18:00–24:20)

Suppose $$C=\{x:\Vert x\Vert\leq t\}$$ for any norm (an $$\ell_p$$ norm, a matrix norm, ...). Then

$$
s\in\arg\min_{\Vert s\Vert\leq t}\ \nabla f(x)^Ts=-t\cdot\arg\max_{\Vert z\Vert\leq 1}\ \nabla f(x)^Tz=-t\cdot\partial\Vert\nabla f(x)\Vert_*.
$$

**Derivation.**

- Minimizing $$\nabla f(x)^Ts$$ is the same as maximizing $$-\nabla f(x)^Ts$$.
- Because the norm ball is symmetric about the origin, we can flip $$z\mapsto -z$$; because it is a norm, rescaling from radius $$t$$ to radius 1 just multiplies the maximizer by $$t$$.
- The dual norm is $$\Vert y\Vert_*=\max_{\Vert z\Vert\leq 1}y^Tz$$. By the rule for subgradients of a pointwise maximum (Lecture 6), its subgradients at $$y$$ are exactly the maximizers $$z$$.

So for norm constraints, **the LMO is $$-t$$ times a subgradient of the dual norm at the gradient.** We need to know the dual norm and how to compute one of its subgradients, and this is often simpler or cheaper than projecting onto the norm ball.

---

### 23.5 Examples: l1, lp and trace-norm balls (24:20–39:50)

**$$\ell_1$$ ball** (e.g. the constrained lasso or constrained logistic lasso, $$\min f(x)$$ s.t. $$\Vert x\Vert_1\leq t$$). The dual of $$\ell_p$$ is $$\ell_q$$ with $$1/p+1/q=1$$, so the dual of $$\ell_1$$ is $$\ell_\infty$$. A subgradient of $$\Vert y\Vert_\infty$$ is $$e_i$$ (times a sign) for any $$i$$ achieving the maximum absolute value. Frank–Wolfe becomes:

$$
i_{k-1}\in\arg\max_{i}\ \big\lvert\nabla_if(x^{(k-1)})\big\rvert,\qquad x^{(k)}=(1-\gamma_k)x^{(k-1)}-\gamma_k\,t\,\operatorname{sign}\big(\nabla_{i_{k-1}}f(x^{(k-1)})\big)\,e_{i_{k-1}}.
$$

- This looks like **greedy coordinate descent**: instead of cycling through coordinates, update the coordinate with the largest gradient component (with diminishing steps, though that is not essential).
- Cost: one scan of the gradient, $$O(n)$$. Projection onto the $$\ell_1$$ ball can also be done in $$O(n)$$ (by reducing it to a simplex projection), but that algorithm is considerably more sophisticated.

**$$\ell_p$$ ball, general $$p$$.** With $$1/p+1/q=1$$, the LMO is

$$
s_i=-\alpha\cdot\operatorname{sign}\big(\nabla_if(x)\big)\cdot\big\lvert\nabla_if(x)\big\rvert^{q/p},\qquad i=1,\dots,n,
$$

with $$\alpha>0$$ chosen so that $$\Vert s\Vert_p=t$$, so that $$s$$ lies on the boundary of the constraint ball. You can check that this attains equality in Hölder's inequality, i.e. it achieves the maximum defining $$\Vert\nabla f(x)\Vert_q$$. (The slides and the lecture write the exponent as $$p/q$$ and normalize in $$\Vert\cdot\Vert_q$$. The Hölder equality condition $$\lvert s_i\rvert^p\propto\lvert\nabla_if(x)\rvert^q$$ gives the version above.) Projection onto an $$\ell_p$$ ball is known in closed form only for special cases ($$p=1$$: the linear-time algorithm; $$p=2$$: divide by the norm; $$p=\infty$$: truncation). For, say, $$p=3$$ there is no simple projection, while Frank–Wolfe stays trivial.

**Trace-norm ball** (matrix completion and similar problems): $$\min f(X)$$ s.t. $$\Vert X\Vert_{\mathrm{tr}}\leq t$$. The dual of the trace norm (sum of singular values) is the **operator norm** (largest singular value), just as $$\ell_\infty$$ is dual to $$\ell_1$$. A subgradient of the operator norm at $$Y$$ is $$uv^T$$, with $$u,v$$ the leading left and right singular vectors. So

$$
S^{(k-1)}=-t\,uv^T,\qquad u,v\ \text{the leading singular vectors of}\ \nabla f(X^{(k-1)}).
$$

- Computing $$u,v$$ takes, e.g., a few iterations of the **power method**, which only needs matrix-vector products (very cheap if the gradient is sparse).
- Projection onto the trace-norm ball needs a **full SVD**. This is the example where Frank–Wolfe's advantage is largest.
- _Q: how fast does the power method converge?_ Linearly, with a contraction factor governed by the gap between the top two singular values. With no gap it may not converge, but any method for a full SVD can also be stopped early to get just the top pair, so it is always cheaper.

**A fair comparison.** In statistics and machine learning we usually solve a problem over a whole range of tuning parameters and pick one by cross-validation, so we are free to use either the constrained form ($$\Vert x\Vert\leq t$$) or the penalized form ($$+\lambda\Vert x\Vert$$), whichever is easier. (Strictly, the best-$$t$$ and best-$$\lambda$$ estimators are not identical, because the mapping between $$t$$ and $$\lambda$$ depends on the data, but to first order either is fine.) So Frank–Wolfe should be compared against both projected and proximal gradient:

- **$$\ell_1$$:** projection and the prox (soft-thresholding) are both $$O(n)$$, so there is no reason to prefer Frank–Wolfe on cost.
- **$$\ell_p$$:** neither the projection nor the prox is generally computable; Frank–Wolfe is.
- **Trace norm:** both the projection and the prox (singular value thresholding) need a full SVD; Frank–Wolfe needs only the top singular pair.

There are many more problems where Frank–Wolfe applies; Jaggi's thesis and papers survey them.

---

### 23.6 In practice: a caveat (39:50–41:40)

**Upshot:** Frank–Wolfe applies broadly, its updates are simple, and its convergence theory matches projected gradient. **But** in Tibshirani's experience it often converges more slowly in practice than first-order methods (for example, on matrix completion). On a constrained lasso, where both methods cost $$O(n)$$ per iteration, Frank–Wolfe is **not a descent method** (the criterion bounces up and down) and it converges more slowly than projected gradient. Frank–Wolfe enthusiasts reply that line search helps. It can, but in his experience it doesn't make a huge difference. Run your own comparisons.

{% include figure.liquid loading="eager" path="assets/img/convex-optimization/lecture-23/fw-vs-pgd.svg" class="img-fluid rounded" zoomable=true %}

<div class="caption">A constrained lasso: Frank–Wolfe is non-monotone and converges at roughly a 1/k rate, far behind projected gradient, and its duality gap (dotted) is a computable upper bound on its suboptimality at every iteration.</div>

---

### 23.7 A free duality gap (41:40–48:50)

Frank–Wolfe gives you a certificate of suboptimality at no extra cost. Define

$$
g(x^{(k)})=\nabla f(x^{(k)})^T\big(x^{(k)}-s^{(k)}\big),
$$

which uses only quantities already computed for the next step. Then $$f(x^{(k)})-f^\star\leq g(x^{(k)})$$.

**Proof.**

**Step 1: First-order convexity.** For all $$s$$,

$$
f(s)\geq f(x^{(k)})+\nabla f(x^{(k)})^T\big(s-x^{(k)}\big).
$$

**Step 2: Minimize both sides over $$s\in C$$.** The left side becomes $$f^\star$$. On the right, only the last term depends on $$s$$, and its minimizer over $$C$$ is exactly $$s^{(k)}$$ by definition:

$$
f^\star\geq f(x^{(k)})+\nabla f(x^{(k)})^T\big(s^{(k)}-x^{(k)}\big).
$$

**Step 3: Rearrange.** This gives $$f(x^{(k)})-f^\star\leq\nabla f(x^{(k)})^T(x^{(k)}-s^{(k)})$$.

**Why "duality gap"?** Write the problem as $$\min_xf(x)+I_C(x)$$. Its dual is $$\max_u-f^*(u)-I_C^*(-u)$$, where $$I_C^*$$ is the support function of $$C$$. For primal-dual feasible $$(x,u)$$, the gap is

$$
f(x)+f^*(u)+I_C^*(-u)\geq x^Tu+I_C^*(-u)
$$

by **Fenchel's inequality**. Take $$x=x^{(k)}$$ and $$u=\nabla f(x^{(k)})$$, for which Fenchel's inequality holds with equality. Then $$I_C^*(-u)=\max_{s\in C}-\nabla f(x^{(k)})^Ts$$ is attained at $$s^{(k)}$$, and the gap is exactly $$\nabla f(x^{(k)})^T(x^{(k)}-s^{(k)})$$. The elementary proof above needs no duality; this argument just explains the name.

---

### 23.8 Convergence analysis (48:50–58:50)

**Curvature constant** of $$f$$ over $$C$$ (Jaggi):

$$
M=\max_{\substack{x,s\in C,\ \gamma\in[0,1]\\ y=(1-\gamma)x+\gamma s}}\ \frac{2}{\gamma^2}\Big(f(y)-f(x)-\nabla f(x)^T(y-x)\Big).
$$

- The quantity in parentheses is the gap between $$f$$ and its linear approximation, the **Bregman divergence** of $$f$$ between $$x$$ and $$y$$ (central in the mirror descent lecture).
- For linear $$f$$, $$M=0$$. $$M$$ is large when $$f$$ is highly curved over $$C$$.

**Theorem.** With $$\gamma_k=2/(k+1)$$,

$$
f(x^{(k)})-f^\star\leq\frac{2M}{k+2}.
$$

This is an $$O(1/k)$$ rate, so $$O(1/\epsilon)$$ iterations, the same as projected gradient, whose bound has the Lipschitz constant $$L$$ of $$\nabla f$$ (times the squared initial distance) in place of $$M$$. The proof (on the slides, about two slides) manipulates the duality gap from §23.7, so the gap is useful for the theory as well as in practice.

**How $$M$$ relates to $$L$$.** If $$\nabla f$$ is $$L$$-Lipschitz, then

$$
f(y)-f(x)-\nabla f(x)^T(y-x)\leq\frac L2\Vert y-x\Vert_2^2.
$$

Plug this into the definition of $$M$$ with $$y-x=\gamma(s-x)$$. The $$\gamma^2$$ cancels (_Class Q_ about this step: the factor of $$\gamma$$ pulls out of the norm and cancels with the $$1/\gamma^2$$), leaving

$$
M\leq\max_{x,s\in C}\ L\Vert x-s\Vert_2^2=L\cdot\operatorname{diam}^2(C).
$$

So a Lipschitz gradient plus a compact constraint set already gives finite curvature: assuming bounded $$M$$ is hardly stronger than assuming a Lipschitz gradient.

---

### 23.9 Affine invariance (58:50–1:08:30)

A surprising property: Frank–Wolfe is **affine invariant**, something we have otherwise only seen for second-order methods like Newton's method, even though it uses only gradients. The reason is that it minimizes a linear approximation.

**Setup.** Let $$A$$ be invertible, $$x=Ax'$$, and $$F(x')=f(Ax')$$. The constraint $$x\in C$$ becomes $$x'\in A^{-1}C$$. Frank–Wolfe on $$F$$ takes

$$
s'=\arg\min_{z\in A^{-1}C}\ \nabla F(x')^Tz,\qquad x'^{+}=(1-\gamma)x'+\gamma s'.
$$

**Claim.** Multiplying by $$A$$ recovers the Frank–Wolfe step on $$f$$: $$Ax'^{+}=(1-\gamma)x+\gamma\,As'$$, so it suffices to show $$As'=s$$.

**Proof.** By the chain rule, $$\nabla F(x')=A^T\nabla f(Ax')=A^T\nabla f(x)$$, so

$$
As'=A\cdot\arg\min_{z\in A^{-1}C}\ \nabla f(x)^TAz.
$$

Substitute $$w=Az$$, so $$z\in A^{-1}C$$ iff $$w\in C$$. The **minimum values** agree, but the **minimizers** differ by a factor: the minimizing $$z$$ is $$A^{-1}$$ times the minimizing $$w$$. (Tibshirani tripped on this in class: argmins transform differently from mins.) The $$A^{-1}$$ cancels the leading $$A$$, giving

$$
As'=\arg\min_{w\in C}\ \nabla f(x)^Tw=s.
$$

So the iterates are identical up to the change of variables, and in principle Frank–Wolfe should not suffer from bad conditioning. **Even the analysis is affine invariant:** the curvature constant $$M$$ does not change under reparametrization (a similar chain-rule calculation), unlike the Lipschitz constant $$L$$. Compare Newton's method, where getting an affine-invariant analysis required the elegant but difficult machinery of self-concordance.

---

### 23.10 Inexact updates and variants (1:08:30–1:12:50)

**Inexact LMO.** Suppose we solve the linear subproblem only approximately: we pick $$\tilde s^{(k-1)}\in C$$ with

$$
\nabla f(x^{(k-1)})^T\tilde s^{(k-1)}\leq\min_{s\in C}\nabla f(x^{(k-1)})^Ts+\frac{M\gamma_k}{2}\,\delta,
$$

for some $$\delta\geq 0$$. Even for a fixed $$\delta$$ the allowed error shrinks like $$\gamma_k\sim1/k$$. Then the rate becomes

$$
f(x^{(k)})-f^\star\leq\frac{2M}{k+2}(1+\delta),
$$

barely different. Analogous results hold for projected and proximal gradient with inexact projections or proxes; in all cases the error in the subproblem must go to zero fast enough. The proof is not much harder than the exact case.

**Variants.**

- **Line search:** choose $$\gamma_k$$ by backtracking (or exactly, when possible) along the segment from $$x$$ to $$s$$, instead of $$2/(k+1)$$.
- **Fully corrective Frank–Wolfe:** keep all the atoms found so far, $$x^{(0)},s^{(0)},\dots,s^{(k-1)}$$, and take the next iterate to be the best point in their convex hull. Each step is much more expensive, but when it is feasible (the hull is a simplex, so it is sometimes tractable) convergence is much faster.
- **Away steps:** allow moving _away_ from previously found atoms. Under strong convexity this variant achieves **linear convergence**, matching projected gradient, whereas plain Frank–Wolfe is only known to be sublinear.
- There are now more than five such variants, with broadly similar properties and increasing complexity.

---

### 23.11 Path following (1:12:50–1:16:56)

Often we want the solution $$\hat x(t)$$ of $$\min f(x)$$ s.t. $$\Vert x\Vert\leq t$$ for a whole range of $$t$$, usually solving at a grid of values and then cross-validating. **Path following** instead seeks an approximate solution path with an $$\epsilon$$-suboptimality guarantee at **every** $$t$$ in a continuum, a much stronger goal that is usually only possible for special problem structures. With Frank–Wolfe it is possible just by tracking the duality gap:

**Step 1: Solve accurately at one point.** At $$t_{k-1}$$, run Frank–Wolfe until the duality gap is at most $$\epsilon/m$$ for some constant $$m>1$$, i.e. better than needed.

**Step 2: Hold the solution constant.** Keep the same $$x$$ for larger $$t$$. In this parametric setup the duality gap changes **linearly in $$t$$**, so it is easy to find the largest $$t_k$$ at which the gap is still at most $$\epsilon$$.

**Step 3: Repeat.** At $$t_k$$, rerun Frank–Wolfe to gap $$\epsilon/m$$, hold it constant until the gap reaches $$\epsilon$$, and so on.

The result is a piecewise-constant path that is $$\epsilon$$-suboptimal everywhere. It is only possible because Frank–Wolfe comes with this simple duality gap.

---

### 23.12 Lecture 23 takeaways

- Frank–Wolfe replaces "quadratic model plus projection" with "**minimize a linear model over $$C$$**" (the LMO), then steps partway: $$x^{+}=(1-\gamma_k)x+\gamma_ks$$ with $$\gamma_k=2/(k+1)$$. Iterates stay feasible by convexity.
- Over a norm ball, the LMO is $$-t$$ times a **subgradient of the dual norm** at the gradient. For $$\ell_1$$ this is a greedy coordinate step; for general $$\ell_p$$ it has a closed form; for the trace norm it needs only the **top singular vector pair**, versus a full SVD for projections or proxes.
- It comes with a free **duality gap** $$\nabla f(x)^T(x-s)\geq f(x)-f^\star$$, useful for stopping, for proofs and for path following.
- **Rate** $$2M/(k+2)$$, with the curvature constant $$M\leq L\operatorname{diam}^2(C)$$: the same $$O(1/k)$$ as projected gradient.
- It is **affine invariant**, and so is its analysis.
- It tolerates inexact LMOs. Variants include line search, fully corrective steps, and away steps (which give linear convergence under strong convexity).
- In practice it is often slower than projected or proximal gradient and not monotone, so it is most compelling when projections are expensive (trace norm, general $$\ell_p$$).

**Coming next (Lecture 24):** modern stochastic methods (variance reduction, momentum, adaptive step sizes).
