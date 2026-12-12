---
layout: page
title: "Lecture 7: Subgradient Method"
description: "The subgradient method: step-size rules, convergence proof via the basic inequality, the O(1/epsilon^2) rate, logistic regression comparison, Polyak steps, alternating projections, projected subgradient method, and Nesterov's lower bound."
lecture: 7
video: https://www.youtube.com/watch?v=q5xEioKvC4I
slides: https://www.stat.cmu.edu/~ryantibs/convexopt-F18/lectures/sg-method.pdf
---

[&larr; All lectures]({{ '/convex-optimization/' | relative_url }}) · [Video](https://www.youtube.com/watch?v=q5xEioKvC4I) (~75 min) · [Slides](https://www.stat.cmu.edu/~ryantibs/convexopt-F18/lectures/sg-method.pdf)

### 7.1 Recap of gradient descent (0:00–3:50)

Gradient descent on smooth convex $$f$$, with fixed $$t\le1/L$$ or backtracking, needs $$O(1/\epsilon)$$ iterations: about 1000 iterations for $$\epsilon=10^{-3}$$.

- **Pros:** simple, cheap per iteration, portable.
- **Cons:** (1) requires **differentiability** (removed today); (2) can be **slow** (to be improved throughout the semester, starting with acceleration next lecture).

The subgradient method is one of the **most general** methods in the course: it only needs a convex $$f$$ for which you can compute **some** subgradient at any point.

---

### 7.2 The subgradient method (3:50–10:10)

For convex $$f$$ with $$\operatorname{dom}(f)=\mathbb{R}^n$$, possibly nondifferentiable: choose $$x^{(0)}$$ and repeat

$$
x^{(k)}=x^{(k-1)}-t_k\,g^{(k-1)},\quad k=1,2,3,\dots,
$$

where $$g^{(k-1)}\in\partial f(x^{(k-1)})$$ is **any** subgradient. (Recall: $$g$$ is a subgradient if the line through $$(x,f(x))$$ with slope $$g$$ lies below $$f$$ everywhere.)

**It is not a descent method.** On a nonsmooth function, the criterion can go **up** as well as down from one iteration to the next. So Ryan calls it the "subgradient method," not "subgradient descent," and we track the **best iterate**:

$$
f(x^{(k)}_{\mathrm{best}})=\min_{i=0,\dots,k}f(x^{(i)}).
$$

If forced to stop, report $$x^{(k)}_{\mathrm{best}}$$.

_Q: why is gradient descent a descent method but this isn't?_ For gradient descent the descent property came from a strong assumption, the Lipschitz gradient. It gives the quadratic upper bound, which with $$t\le1/L$$ yields $$f(x^+)\le f(x)-\frac t2\Vert\nabla f(x)\Vert_2^2$$. Here we have no gradient and no control over curvature, so no such bound.

---

### 7.3 Step-size choices (10:10–13:40)

- **Fixed:** $$t_k=t$$ for all $$k$$. Generally **won't converge to the optimum** even if run forever (see the theorem below).
- **Diminishing:** the classical choice. One sufficient pair of conditions is

$$
\sum_{k=1}^\infty t_k^2<\infty,\qquad\sum_{k=1}^\infty t_k=\infty,
$$

i.e. the steps go to zero, but not too fast. _Example (from the class):_ $$t_k=1/k$$. ($$\sum1/k^2=\pi^2/6$$; "I heard a bunch of pi's.") $$t_k=1/\sqrt k$$ fails these conditions but satisfies other valid sufficient conditions.

Key difference from gradient descent: **no backtracking.** Step sizes are fixed in advance, not adapted to the function.

---

### 7.4 Convergence theorems (13:40–16:55)

**Assumption:** $$f$$ convex and **Lipschitz with constant $$G$$**: $$\lvert f(x)-f(y)\rvert\le G\Vert x-y\Vert_2$$. This implies that every subgradient satisfies $$\Vert g\Vert_2\le G$$, a weak regularity condition (no differentiability needed).

> **Theorem (fixed step).** With $$t_k=t$$,
>
> $$\lim_{k\to\infty}f(x^{(k)}_{\mathrm{best}})\le f^\star+\frac{G^2t}{2}.$$

> **Theorem (diminishing steps).** If $$\sum t_k^2<\infty$$ and $$\sum t_k=\infty$$,
>
> $$\lim_{k\to\infty}f(x^{(k)}_{\mathrm{best}})=f^\star.$$

Both are weaker than the gradient-descent result: they are **limiting** statements, not finite-$$k$$ bounds (a rate comes in §7.6).

---

### 7.5 Proof: the basic inequality (16:55–31:30)

Same anatomy as before (a one-step comparison, then iterate), but using only the definition of a subgradient and Lipschitzness. Let $$x^\star$$ be a solution.

**Step 1: expand one step.**

$$
\begin{aligned}
\Vert x^{(k)}-x^\star\Vert_2^2&=\Vert x^{(k-1)}-t_kg^{(k-1)}-x^\star\Vert_2^2\\
&=\Vert x^{(k-1)}-x^\star\Vert_2^2-2t_k\,g^{(k-1)T}(x^{(k-1)}-x^\star)+t_k^2\Vert g^{(k-1)}\Vert_2^2.
\end{aligned}
$$

**Step 2: bound each term.** $$\Vert g^{(k-1)}\Vert_2^2\le G^2$$ by Lipschitzness. For the cross term, the subgradient definition at $$y=x^\star$$ gives

$$
f(x^\star)\ge f(x^{(k-1)})+g^{(k-1)T}(x^\star-x^{(k-1)}),
$$

i.e. $$-g^{(k-1)T}(x^{(k-1)}-x^\star)\le-\big(f(x^{(k-1)})-f^\star\big)$$. Hence

$$
\Vert x^{(k)}-x^\star\Vert_2^2\le\Vert x^{(k-1)}-x^\star\Vert_2^2-2t_k\big(f(x^{(k-1)})-f^\star\big)+t_k^2G^2.
$$

**Step 3: iterate.** Apply the same bound to $$\Vert x^{(k-1)}-x^\star\Vert_2^2$$, then to $$\Vert x^{(k-2)}-x^\star\Vert_2^2$$, and so on back to $$x^{(0)}$$. (_Student Q:_ "why no sum?" We don't add bounds; we substitute recursively, and the terms accumulate.) With $$R=\Vert x^{(0)}-x^\star\Vert_2$$:

$$
0\le\Vert x^{(k)}-x^\star\Vert_2^2\le R^2-2\sum_{i=1}^kt_i\big(f(x^{(i-1)})-f^\star\big)+G^2\sum_{i=1}^kt_i^2.
$$

**Step 4: use the best iterate.** Each gap $$f(x^{(i-1)})-f^\star$$ is at least $$f(x^{(k)}_{\mathrm{best}})-f^\star$$, so

$$
2\Big(\sum_{i=1}^kt_i\Big)\big(f(x^{(k)}_{\mathrm{best}})-f^\star\big)\le R^2+G^2\sum_{i=1}^kt_i^2,
$$

which gives the **basic inequality**:

$$
f(x^{(k)}_{\mathrm{best}})-f^\star\ \le\ \frac{R^2+G^2\sum_{i=1}^kt_i^2}{2\sum_{i=1}^kt_i}.
$$

**Reading off the theorems.**

- _Fixed_ $$t_i=t$$: the bound is $$\dfrac{R^2+G^2t^2k}{2tk}=\dfrac{R^2}{2tk}+\dfrac{G^2t}{2}\to\dfrac{G^2t}{2}$$ as $$k\to\infty$$.
- _Diminishing:_ the numerator stays bounded ($$\sum t_i^2<\infty$$) while the denominator diverges ($$\sum t_i=\infty$$), so the gap goes to 0. This is exactly why those two conditions were imposed.

---

### 7.6 Convergence rate (31:30–39:30)

_Q (step-size practice):_ there are two uses. (1) Classical optimization uses diminishing steps to truly optimize. (2) In ML/stats, people often use **stochastic** subgradient methods with a **fixed** step, run until progress stagnates, then cut the step by a constant factor; they don't care about exact optimality. Ryan knows of no standard rules that adapt to finer properties of $$f$$.

**Deriving a rate.** With fixed $$t$$ the bound is $$\frac{R^2}{2tk}+\frac{G^2t}{2}$$. To make it $$\le\epsilon$$, make each term $$\le\epsilon/2$$:

- $$\frac{G^2t}{2}\le\frac\epsilon2$$ gives $$t=\epsilon/G^2$$;
- $$\frac{R^2}{2tk}\le\frac\epsilon2$$ gives $$k\ge\frac{R^2}{t\epsilon}=\frac{R^2G^2}{\epsilon^2}$$.

So the subgradient method has convergence rate **$$O(1/\epsilon^2)$$**.

**Not a sloppy analysis:** even the optimal (unknowable) step sizes, which use $$f^\star$$, give the same $$O(1/\epsilon^2)$$.

**Comparison:** for $$\epsilon=10^{-3}$$, gradient descent needs about $$10^3$$ iterations and the subgradient method about $$10^6$$ (assuming comparable constants). The rate is the same as gradient descent's rate to an $$\epsilon$$-stationary point for nonconvex functions. (_Q:_ that analysis used a Lipschitz gradient, a different assumption.)

---

### 7.7 Example: regularized logistic regression (39:30–49:40)

Given $$(x_i,y_i)\in\mathbb{R}^p\times\{0,1\}$$, $$i=1,\dots,n$$, the logistic loss is

$$
f(\beta)=\sum_{i=1}^n\Big(-y_ix_i^T\beta+\log\big(1+\exp(x_i^T\beta)\big)\Big).
$$

It is convex (a linear term plus log-sum-exp composed with an affine map), with gradient

$$
\nabla f(\beta)=-\sum_{i=1}^n\big(y_i-p_i(\beta)\big)x_i,\qquad p_i(\beta)=\frac{\exp(x_i^T\beta)}{1+\exp(x_i^T\beta)},
$$

analogous to least squares: features times "residuals," with $$p_i(\beta)$$ the predicted probability of class 1.

Two regularized problems:

$$
\min_\beta\ f(\beta)+\lambda\Vert\beta\Vert_2^2\ \ \text{(ridge: smooth, use gradient descent)}\qquad
\min_\beta\ f(\beta)+\lambda\Vert\beta\Vert_1\ \ \text{(lasso: nonsmooth, use subgradient method)}.
$$

Experiment: $$n=1000$$, $$p=20$$, standard Gaussian features (well conditioned), step sizes hand-tuned to favor each method.

- **Gradient descent (ridge):** a straight line on a log-scale plot: **linear convergence** (the loss is strongly convex on the initial sublevel set). It reaches numerical precision in about 50–60 iterations.
- **Subgradient method (lasso):** with a fixed step of 0.001 it bounces around a plateau (within $$G^2t/2$$). With diminishing steps it creeps down slowly; after many iterations it hasn't even reached a gap of $$10^{-2}$$. Note the completely different $$y$$-axis scales.

The slowness comes from being forced into diminishing steps, plus the fact that subgradients aren't gradients.

{% include figure.liquid loading="eager" path="assets/img/convex-optimization/lecture-07/gd-vs-subgradient.svg" class="img-fluid rounded" zoomable=true %}

<div class="caption">A rerun of the experiment (n = 1000, p = 20, Gaussian features, λ = 5): gradient descent on ridge-regularized logistic regression converges linearly within about 15 iterations, while the subgradient method on the lasso version stalls with a fixed step and creeps slowly with diminishing steps.</div>

**Q&A:**

- _Which subgradient do you pick?_ Any: random or a deterministic rule. The analysis only uses that $$g\in\partial f(x)$$.
- _How do you compute subgradients in practice?_ Like checking convexity: know basic functions (norms, ...) and use the subgradient calculus. Here $$\nabla f(\beta)+\lambda v$$ with $$v\in\partial\Vert\beta\Vert_1$$. Ryan knows of no automatic "subdifferentiation" analogous to autodiff.
- _Local subgradients for nonconvex functions?_ That is the **Clarke subdifferential**, with some theory and algorithms, but hard to characterize for many nonconvex functions in practice. Other generalized notions exist too.

---

### 7.8 Polyak step sizes (49:40–54:30)

In the one-step inequality

$$
\Vert x^{(k)}-x^\star\Vert_2^2\le\Vert x^{(k-1)}-x^\star\Vert_2^2-2t_k\big(f(x^{(k-1)})-f^\star\big)+t_k^2\Vert g^{(k-1)}\Vert_2^2,
$$

the right side is a quadratic in $$t_k$$, minimized by the **Polyak step size**

$$
t_k=\frac{f(x^{(k-1)})-f^\star}{\Vert g^{(k-1)}\Vert_2^2}.
$$

It requires knowing $$f^\star$$ (but not $$x^\star$$), so it's rarely usable. Even with it, the rate is still $$O(1/\epsilon^2)$$, which confirms the earlier analysis is tight.

_Q: try many guesses of $$f^\star$$? Use a lower bound on $$f^\star$$?_ Ryan hasn't seen the former; with a lower bound you might get a statement about the gap to the bound. He wasn't sure offhand.

---

### 7.9 Example: intersection of sets and alternating projections (54:30–1:06:30)

**Problem:** find a point in $$C_1\cap\dots\cap C_m$$ (closed convex sets, nonempty intersection). This arises e.g. when a method needs a feasible starting point. Pose it as

$$
\min_x\ f(x)=\max_{i=1,\dots,m}\operatorname{dist}(x,C_i),
$$

which is convex (distance to a convex set is convex, and a max of convex functions is convex). Since the intersection is nonempty, **$$f^\star=0$$ is known**, so Polyak steps are available.

**Computing a subgradient.**

- For $$f_i(x)=\operatorname{dist}(x,C_i)=\min_{y\in C_i}\Vert y-x\Vert_2$$ with $$x\notin C_i$$, $$f_i$$ is differentiable with

$$
\nabla f_i(x)=\frac{x-P_{C_i}(x)}{\Vert x-P_{C_i}(x)\Vert_2},
$$

the unit vector pointing from the projection to $$x$$ (last lecture).

- Max rule: $$\partial f(x)$$ is the convex hull of the gradients of the active (farthest) sets. We need just **one** subgradient, so pick any farthest set $$C_i$$ (ties don't matter) and use $$g=\nabla f_i(x)$$.

**The update.** With $$C_i$$ farthest from $$x^{(k-1)}$$, $$\Vert g\Vert_2=1$$, and the Polyak step $$t_k=f(x^{(k-1)})-0=\Vert x^{(k-1)}-P_{C_i}(x^{(k-1)})\Vert_2$$:

$$
x^{(k)}=x^{(k-1)}-\Vert x^{(k-1)}-P_{C_i}(x^{(k-1)})\Vert_2\cdot\frac{x^{(k-1)}-P_{C_i}(x^{(k-1)})}{\Vert x^{(k-1)}-P_{C_i}(x^{(k-1)})\Vert_2}=P_{C_i}(x^{(k-1)}).
$$

The subgradient method reduces to **"project onto the farthest set,"** a form of **alternating projections**.

- For two sets this is **von Neumann's** (1950) alternating projection algorithm, since the other set is always the farthest.
- For many sets, the farthest-set variant goes back to **Halperin** (1960s).

You might invent this from first principles, but as a free bonus the subgradient analysis gives the rate: $$O(1/\epsilon^2)$$ iterations to get within $$\epsilon$$ of every set, which would be non-obvious to prove geometrically. (Improved alternating-type methods exist; possibly an advanced lecture later.)

{% include figure.liquid loading="eager" path="assets/img/convex-optimization/lecture-07/alternating-projections.svg" class="img-fluid rounded" zoomable=true %}

<div class="caption">Finding a point in the intersection of a disk and a line: each subgradient step with the Polyak step size projects onto whichever set is currently farthest, so the iterates alternate between the two sets.</div>

---

### 7.10 Projected subgradient method (1:06:30–1:10:50)

To solve $$\min_x f(x)$$ subject to $$x\in C$$ when **projection onto $$C$$ is easy**:

$$
x^{(k)}=P_C\big(x^{(k-1)}-t_kg^{(k-1)}\big),
$$

i.e. take a subgradient step (likely leaving $$C$$) and project back to the closest point of $$C$$. Same step-size rules, **same convergence guarantees**. Projected gradient descent works analogously (a special case of proximal gradient, next time). Second-order methods will handle general constraints differently.

**Sets that are easy to project onto** (search the literature for your set; there may be a fast algorithm):

- affine images and solution sets of linear systems $$\{x: Ax=b\}$$;
- the **nonnegative orthant** $$\mathbb{R}^n_+$$: $$P(x)=\max\{x,0\}$$ componentwise (truncate negatives);
- **norm balls**: $$\ell_2$$ (rescale to norm 1 if outside), $$\ell_\infty$$ (clip each entry to $$[-1,1]$$), and $$\ell_1$$ (not simple, but there are $$O(n\log n)$$ and even linear-time algorithms);
- some simple polyhedra and cones, e.g. the PSD cone.

**Warning:** move a little away from these and projection gets hard. Projecting onto a **general polyhedron** $$\{x: Ax\le b\}$$ has no closed form and is as hard as a generic QP. Projections should be cheap subroutines (near linear cost).

---

### 7.11 Lower bound: the subgradient method is optimal (1:10:50–1:14:56)

Subgradient methods are slow: $$O(1/\epsilon^2)$$ for convex Lipschitz $$f$$. A **nonsmooth first-order method** (with a **weak oracle**: you're handed _a_ subgradient and can't choose which) updates

$$
x^{(k)}\in x^{(0)}+\operatorname{span}\{g^{(0)},\dots,g^{(k-1)}\}.
$$

> **Theorem (Nesterov).** For any $$k\le n-1$$ and starting point $$x^{(0)}$$, there is a convex $$G$$-Lipschitz $$f$$ such that any nonsmooth first-order method satisfies
>
> $$f(x^{(k)})-f^\star\ \ge\ \frac{RG}{2(1+\sqrt{k+1})}.$$

So the rate $$O(1/\sqrt k)$$, i.e. $$O(1/\epsilon^2)$$, is **unimprovable** for this class: to do better you must use more information or more structure.

**Way forward.** Many nonsmooth problems are a **smooth function plus a simple nonsmooth function**, e.g. logistic loss $$+\ \lambda\Vert\beta\Vert_1$$. For $$f=g+h$$ with $$g$$ convex and smooth and $$h$$ convex, nonsmooth but "simple," we can recover gradient descent's $$O(1/\epsilon)$$ rate, and even faster with acceleration: **proximal gradient descent**, next lecture.

---

### 7.12 Lecture 7 takeaways

- **Subgradient method:** $$x^{(k)}=x^{(k-1)}-t_kg^{(k-1)}$$ with any $$g^{(k-1)}\in\partial f(x^{(k-1)})$$. It is **not a descent method**, so track the best iterate.
- Steps are **predetermined** (fixed, or diminishing with $$\sum t_k^2<\infty$$, $$\sum t_k=\infty$$); no backtracking.
- **Basic inequality:** $$f^{(k)}_{\mathrm{best}}-f^\star\le\big(R^2+G^2\sum t_i^2\big)/\big(2\sum t_i\big)$$. Fixed steps stall at $$G^2t/2$$; diminishing steps converge.
- Rate **$$O(1/\epsilon^2)$$**, tight even with Polyak steps, and optimal by **Nesterov's lower bound** for nonsmooth first-order methods.
- **Polyak steps** need $$f^\star$$. For set intersection ($$f^\star=0$$) they turn the subgradient method into **alternating projections onto the farthest set**.
- **Projected subgradient method** handles constraints that are easy to project onto (orthant, norm balls, affine sets, PSD cone), but not general polyhedra.

**Coming next (Lecture 8):** proximal gradient descent and acceleration for smooth + simple nonsmooth problems.
