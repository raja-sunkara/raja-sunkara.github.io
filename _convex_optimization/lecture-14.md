---
layout: page
title: "Lecture 14: Newton's Method"
description: "Newton's method as minimizing a second-order model, Newton-Raphson root finding, affine invariance, the Newton decrement, damped Newton with backtracking, the two-phase convergence analysis with proof of local quadratic convergence, self-concordance, and a comparison with gradient descent."
lecture: 14
video: https://www.youtube.com/watch?v=P4IVLfSWax0
slides: https://www.stat.cmu.edu/~ryantibs/convexopt-F18/lectures/newton.pdf
---

[&larr; All lectures]({{ '/convex-optimization/' | relative_url }}) · [Video](https://www.youtube.com/watch?v=P4IVLfSWax0) (~78 min) · [Slides](https://www.stat.cmu.edu/~ryantibs/convexopt-F18/lectures/newton.pdf)

### 14.1 Recap and the second-order unit (1:06–4:20)

This begins the **second-order methods** unit, the last "classical" unit before more modern and advanced topics. Recap of conjugates: $$f^*(y)=\max_xy^Tx-f(x)$$ is always convex; for closed convex $$f$$, $$x\in\partial f^*(y)\iff y\in\partial f(x)$$ (useful later for ADMM and dual decomposition); and the dual of $$\min f(x)+g(x)$$ is $$\max -f^*(u)-g^*(-u)$$. Second-order methods will turn out to be intimately tied to duality via interior-point methods.

---

### 14.2 Newton's method and its quadratic-model interpretation (4:20–13:30)

For unconstrained, smooth convex minimization $$\min_xf(x)$$ with $$f$$ twice differentiable and $$\operatorname{dom}(f)=\mathbb{R}^n$$:

- **Gradient descent:** $$x^+=x-t\nabla f(x)$$.
- **(Pure) Newton's method:** no step size, and a different direction:

$$
x^+=x-\big(\nabla^2f(x)\big)^{-1}\nabla f(x).
$$

**Interpretation.** Gradient descent minimizes the model $$f(x)+\nabla f(x)^T(y-x)+\frac{1}{2t}\Vert y-x\Vert_2^2$$, whose curvature $$\frac1tI$$ is spherical and ignores the problem's geometry. Newton uses the true **second-order Taylor expansion**:

$$
x^+=\arg\min_y\ f(x)+\nabla f(x)^T(y-x)+\frac12(y-x)^T\nabla^2f(x)(y-x).
$$

Setting the gradient $$\nabla f(x)+\nabla^2f(x)(y-x)$$ to zero gives $$y=x-(\nabla^2f(x))^{-1}\nabla f(x)$$.

**Example:** $$f(x)=\frac12(10x_1^2+x_2^2)+5\log(1+e^{-x_1-x_2})$$. _Q: why add the log term?_ For a pure quadratic, Newton converges in **one step** (the gradient is linear), so there'd be nothing to compare. Step sizes were tuned so both methods take steps of similar length:

- Gradient descent moves **orthogonal to the contour lines** (the gradient is normal to level sets) and zigzags inward.
- Newton chooses completely different directions and heads to the minimum much faster, adapting to the curvature in the Hessian.

{% include figure.liquid loading="eager" path="assets/img/convex-optimization/lecture-14/newton-vs-gd-path.svg" class="img-fluid rounded" zoomable=true %}

<div class="caption">On the example function, gradient descent (black) first moves along the steep x₁ direction and then crawls down the valley, while damped Newton (purple) follows a nearly straight path to the minimizer.</div>

---

### 14.3 Historical view: root finding (13:30–18:10)

To solve a nonlinear system $$F(x)=0$$: linearize at $$x$$, $$F(y)\approx F(x)+DF(x)(y-x)$$, and solve for the zero:

$$
x^+=x-\big(DF(x)\big)^{-1}F(x),
$$

where $$DF$$ is the Jacobian. Repeat. Applied to $$F=\nabla f$$ (whose Jacobian is $$\nabla^2f$$) this is exactly Newton's method for optimization, since minimizing a smooth convex $$f$$ means solving $$\nabla f(x)=0$$. Newton (and Raphson, hence **Newton–Raphson**) developed it for roots of polynomials; it was applied to general nonlinear equations and to optimization (Simpson) decades later.

{% include figure.liquid loading="eager" path="assets/img/convex-optimization/lecture-14/newton-raphson.svg" class="img-fluid rounded" zoomable=true %}

<div class="caption">Newton–Raphson on Newton's own example, F(x) = x³ − 2x − 5: each iterate is the zero of the tangent line at the previous one, and the iterates close in on the root very rapidly.</div>

---

### 14.4 Affine invariance (18:10–22:35)

For nonsingular $$A$$, let $$g(y)=f(Ay)$$ (or $$f(Ay+b)$$). Then **Newton on $$g$$ and on $$f$$ produce the same iterates** (with $$x=Ay$$).

_Proof (chain rule)._ $$\nabla g(y)=A^T\nabla f(Ay)$$ and $$\nabla^2g(y)=A^T\nabla^2f(Ay)A$$. So

$$
y^+=y-\big(A^T\nabla^2f(Ay)A\big)^{-1}A^T\nabla f(Ay)=y-A^{-1}\big(\nabla^2f(Ay)\big)^{-1}\nabla f(Ay),
$$

using $$(A^THA)^{-1}=A^{-1}H^{-1}A^{-T}$$. Multiply by $$A$$: $$Ay^+=Ay-(\nabla^2f(Ay))^{-1}\nabla f(Ay)$$, i.e. $$x^+=x-(\nabla^2f(x))^{-1}\nabla f(x)$$. ∎

So Newton's progress is **independent of the coordinate system**. Gradient descent is not: it is strongly affected by conditioning, which is why **preconditioning** (a good linear change of coordinates) is a big topic for it. For Newton it's irrelevant.

---

### 14.5 The Newton decrement (22:35–27:00)

$$
\lambda(x)=\big(\nabla f(x)^T(\nabla^2f(x))^{-1}\nabla f(x)\big)^{1/2}.
$$

Two interpretations:

- **Gap to the quadratic model's minimum:** $$f(x)-\min_y\big\{f(x)+\nabla f(x)^T(y-x)+\frac12(y-x)^T\nabla^2f(x)(y-x)\big\}=\frac12\lambda(x)^2$$. When the model is accurate, $$\frac12\lambda^2$$ approximates the suboptimality $$f(x)-f^\star$$, which makes it a useful stopping criterion.
- **Length of the Newton step in the Hessian norm:** with $$v=-(\nabla^2f(x))^{-1}\nabla f(x)$$, we have $$\lambda(x)=\Vert v\Vert_{\nabla^2f(x)}=(v^T\nabla^2f(x)v)^{1/2}$$.

Like the Newton step itself, $$\lambda(x)$$ is **affine invariant**.

---

### 14.6 Damped Newton and backtracking (27:00–32:20)

**Pure Newton ($$t=1$$) need not converge** from arbitrary starting points. In practice use **damped Newton**:

$$
x^+=x-t\,(\nabla^2f(x))^{-1}\nabla f(x),
$$

with backtracking. The natural scale helps: always try $$t=1$$ first. With $$v=-(\nabla^2f(x))^{-1}\nabla f(x)$$ and parameters $$0<\alpha\le\frac12$$, $$0<\beta<1$$: starting at $$t=1$$, while

$$
f(x+tv)>f(x)+\alpha t\nabla f(x)^Tv,
$$

shrink $$t\leftarrow\beta t$$. This is the same exit criterion as for gradient descent (beat an $$\alpha$$-degraded tangent line), just with the Newton direction.

**Example: logistic regression** with $$n=500$$, $$p=100$$, both methods with backtracking (least squares would be solved by Newton in one step). Newton reaches about $$10^{-10}$$ suboptimality in about 6 iterations, then falls off the plot. Gradient descent shows a straight line on a log scale (linear convergence, $$c^k$$).

_Class poll:_ what's Newton's rate? With $$c=\frac12$$, it is **$$(1/2)^{2^k}$$**: **quadratic convergence**, a whole different regime.

{% include figure.liquid loading="eager" path="assets/img/convex-optimization/lecture-14/newton-convergence.svg" class="img-fluid rounded" zoomable=true %}

<div class="caption">A rerun of the logistic regression comparison: gradient descent decreases the gap linearly on a log scale, while Newton's method, after a few damped steps, plunges to machine precision, the hallmark of local quadratic convergence.</div>

---

### 14.7 Convergence theorem (32:20–40:40)

**Assumptions:** $$f$$ convex, twice differentiable, $$\operatorname{dom}(f)=\mathbb{R}^n$$, and

- $$\nabla f$$ is $$L$$-Lipschitz;
- $$f$$ is $$m$$-strongly convex;
- **$$\nabla^2f$$ is $$M$$-Lipschitz:** $$\Vert\nabla^2f(x)-\nabla^2f(y)\Vert_{\mathrm{op}}\le M\Vert x-y\Vert_2$$. (This extra assumption doesn't help gradient descent at all, but is key for Newton.)

> **Theorem.** Newton's method with backtracking satisfies a **two-stage** bound:
>
> $$f(x^{(k)})-f^\star\le\begin{cases}\big(f(x^{(0)})-f^\star\big)-\gamma k & k\le k_0\\[4pt] \dfrac{2m^3}{M^2}\Big(\dfrac12\Big)^{2^{k-k_0+1}} & k>k_0\end{cases}$$
>
> where $$\gamma=\alpha\beta^2\eta^2m/L^2$$, $$\eta=\min\{1,3(1-2\alpha)\}m^2/M$$, and $$k_0$$ is the number of steps until $$\Vert\nabla f(x^{(k_0+1)})\Vert_2<\eta$$.

**The two phases:**

- **Damped phase** ($$\Vert\nabla f(x)\Vert_2\ge\eta$$): backtracking picks $$t<1$$, and each step decreases $$f$$ by at least $$\gamma$$. A pessimistic but valid bound.
- **Pure (quadratically convergent) phase** ($$\Vert\nabla f(x)\Vert_2<\eta$$): backtracking always accepts $$t=1$$, and

$$
\frac{M}{2m^2}\Vert\nabla f(x^+)\Vert_2\le\Big(\frac{M}{2m^2}\Vert\nabla f(x)\Vert_2\Big)^2,
$$

which is where "quadratic convergence" gets its name. Once in this phase you never leave (plugging $$\eta\le m^2/M$$ into this inequality keeps the gradient below $$\eta$$).

---

### 14.8 Proof of the quadratic phase (40:40–1:04:00)

Assume we're in the pure phase with $$t=1$$, so $$x^+=x+v$$ with $$v=-(\nabla^2f(x))^{-1}\nabla f(x)$$.

**Fact 1 (any $$m$$-strongly convex $$f$$):** $$f(x)-f^\star\le\frac{1}{2m}\Vert\nabla f(x)\Vert_2^2$$.
_Proof._ Strong convexity gives $$f(y)\ge f(x)+\nabla f(x)^T(y-x)+\frac m2\Vert y-x\Vert_2^2$$. Minimize both sides over $$y$$: the left is $$f^\star$$, and the right (a quadratic, minimized at $$y=x-\frac1m\nabla f(x)$$) is $$f(x)-\frac1{2m}\Vert\nabla f(x)\Vert_2^2$$. Rearrange. (This fact also underlies gradient descent's linear rate.)

**Fact 2 (the key inequality).** Add and subtract $$\nabla^2f(x)v=-\nabla f(x)$$:

$$
\nabla f(x^+)=\nabla f(x+v)-\nabla f(x)-\nabla^2f(x)v=\int_0^1\big[\nabla^2f(x+sv)-\nabla^2f(x)\big]v\,ds,
$$

using the fundamental theorem of calculus, $$\nabla f(x+v)-\nabla f(x)=\int_0^1\nabla^2f(x+sv)v\,ds$$. Take norms, move the norm inside the integral, use the operator norm and the Lipschitz Hessian:

$$
\Vert\nabla f(x^+)\Vert_2\le\int_0^1Ms\Vert v\Vert_2^2\,ds=\frac M2\Vert v\Vert_2^2\le\frac M2\Vert(\nabla^2f(x))^{-1}\Vert_{\mathrm{op}}^2\Vert\nabla f(x)\Vert_2^2\le\frac{M}{2m^2}\Vert\nabla f(x)\Vert_2^2.
$$

(The last step uses strong convexity: the eigenvalues of $$(\nabla^2f)^{-1}$$ are at most $$1/m$$.) Multiply by $$\frac{M}{2m^2}$$ to get the displayed inequality.

**Fact 3 (iterate).** Let $$a_k=\frac{M}{2m^2}\Vert\nabla f(x^{(k)})\Vert_2$$. Then $$a_k\le a_{k-1}^2\le a_{k-2}^4\le\dots\le a_{k_0}^{2^{k-k_0}}$$: powers of 2 appear. At $$k_0$$, $$\Vert\nabla f\Vert_2<\eta\le m^2/M$$, so $$a_{k_0}\le\frac12$$, giving $$a_k\le(1/2)^{2^{k-k_0}}$$. Then by Fact 1,

$$
f(x^{(k)})-f^\star\le\frac1{2m}\Vert\nabla f(x^{(k)})\Vert_2^2\le\frac{2m^3}{M^2}\Big(\frac12\Big)^{2^{k-k_0+1}}.
$$

∎ (A small typo in the slides' exponent was corrected in class.)

---

### 14.9 Reading the rate; self-concordance (1:04:00–1:13:00)

**In $$\epsilon$$ terms:** reach $$f(x^{(k)})-f^\star\le\epsilon$$ within

$$
\frac{f(x^{(0)})-f^\star}{\gamma}+\log\log(\epsilon_0/\epsilon)
$$

iterations ($$\epsilon_0=2m^3/M^2$$): steps to enter the pure phase, plus about $$\log\log(1/\epsilon)$$ there. Compare gradient descent: $$O(1/\epsilon)$$, or $$O(\log(1/\epsilon))$$ with strong convexity.

- This is a **local** rate. Globally (worst-case start) Newton is no better than linear, but in practice you enter the quadratic phase quickly, and with **warm starts** you can stay in it. That is the design principle of **interior-point methods**.
- Boyd & Vandenberghe treat $$\log\log(1/\epsilon)$$ as a constant, about 5 or 6: $$2^{-2^6}=2^{-64}$$ is beyond double precision.

**A tension with affine invariance.** Newton's _iterates_ don't depend on conditioning, but the bound involves $$L$$, $$m$$, $$M$$, which change under linear transformations. A scale-free analysis was found by **Nesterov and Nemirovski** via **self-concordance**: a convex $$f:\mathbb{R}\to\mathbb{R}$$ is self-concordant if

$$
\lvert f'''(x)\rvert\le2f''(x)^{3/2}\quad\text{for all } x,
$$

and $$f:\mathbb{R}^n\to\mathbb{R}$$ is self-concordant if it is so along every line. The canonical example is $$-\log x$$, which attains equality. For self-concordant $$f$$, Newton with backtracking needs at most

$$
C(\alpha,\beta)\big(f(x^{(0)})-f^\star\big)+\log\log(1/\epsilon)
$$

iterations, with $$C$$ depending only on $$\alpha,\beta$$: no conditioning constants. This underlies self-concordant **barrier functions** in interior-point methods.

---

### 14.10 Newton vs. gradient descent (1:13:00–1:18:30)

|                      | Newton                                                                                   | Gradient descent                                  |
| -------------------- | ---------------------------------------------------------------------------------------- | ------------------------------------------------- |
| Memory               | $$O(n^2)$$ (store a dense Hessian)                                                       | $$O(n)$$                                          |
| Computation per step | $$O(n^3)$$ to solve $$\nabla^2f(x)v=-\nabla f(x)$$ (dense)                               | $$O(n)$$                                          |
| Backtracking         | same cost ($$v$$ fixed)                                                                  | same cost                                         |
| Conditioning         | **affine invariant**; unaffected                                                         | degrades badly; needs preconditioning             |
| Fragility            | more sensitive to numerical errors in $$\nabla^2f$$, $$\nabla f$$, inexact linear solves | robust (even works with noisy gradients, cf. SGD) |

The fragility point is semi-rigorous, based on experience and emerging literature.

**Logistic example redone against wall-clock time:** once per-iteration cost is accounted for, the gap shrinks a lot (Newton still wins here, with only 100 variables). **Quasi-Newton methods** (in three lectures) are a middle ground that keeps much of Newton's strength at lower cost. Equality-constrained Newton is deferred to next lecture.

---

### 14.11 Lecture 14 takeaways

- Newton step $$x^+=x-(\nabla^2f(x))^{-1}\nabla f(x)$$ minimizes the **second-order Taylor model**. It is Newton–Raphson applied to $$\nabla f=0$$.
- **Affine invariant**: iterates don't depend on coordinates or conditioning, unlike gradient descent.
- **Newton decrement** $$\lambda(x)^2=\nabla f^T(\nabla^2f)^{-1}\nabla f$$ estimates suboptimality ($$\approx\lambda^2/2$$) and is affine invariant.
- **Damped Newton** with backtracking starting at $$t=1$$; pure Newton may diverge.
- Under strong convexity plus a Lipschitz gradient and Hessian: a **damped phase** (a constant decrease per step) then a **local quadratic phase** with $$\Vert\nabla f(x^+)\Vert\le\frac{M}{2m^2}\Vert\nabla f(x)\Vert^2$$, about $$\log\log(1/\epsilon)$$ iterations.
- **Self-concordance** gives a scale-free analysis and powers interior-point methods.
- Cost: $$O(n^2)$$ memory and $$O(n^3)$$ per step versus $$O(n)$$ for gradient descent; quasi-Newton sits in between.

**Coming next (Lecture 15):** equality-constrained Newton and the barrier method.
