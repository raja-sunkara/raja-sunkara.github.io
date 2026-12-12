---
layout: page
title: "Lecture 16: Primal-Dual Interior-Point Methods"
description: "Interior-point methods as following the central path; barrier vs. primal-dual; perturbed KKT as a nonlinear system; Newton root-finding gives the barrier method (eliminating u) or the primal-dual method (keeping u); residuals, the surrogate duality gap, the algorithm, backtracking, and standard-form LPs."
lecture: 16
video: https://www.youtube.com/watch?v=UfPvb_K78ik
slides: https://www.stat.cmu.edu/~ryantibs/convexopt-F18/lectures/primal-dual.pdf
---

[&larr; All lectures]({{ '/convex-optimization/' | relative_url }}) · [Video](https://www.youtube.com/watch?v=UfPvb_K78ik) (~75 min) · [Slides](https://www.stat.cmu.edu/~ryantibs/convexopt-F18/lectures/primal-dual.pdf)

### 16.1 The picture: following the central path (4:17–6:30)

Canonical example: an LP, $$\min c^Tx$$ s.t. $$Dx\le e$$, over a polyhedron. Interior-point methods approach the optimal vertex **from the interior** along (near) the **central path**. The barrier and primal–dual methods differ in **how they traverse it**: the barrier method stays very close to the path, while the primal–dual method bounces around it.

---

### 16.2 Recap: the barrier method (6:30–13:00)

For $$\min f(x)$$ s.t. $$h_i(x)\le0$$, $$Ax=b$$ ($$f$$, $$h_i$$ convex and twice differentiable, strictly feasible, so strong duality holds), the barrier problem is

$$
\min_x\ tf(x)+\phi(x)\ \ \text{s.t.}\ \ Ax=b,\qquad\phi(x)=-\sum_i\log(-h_i(x)).
$$

Equivalently $$\min f+\frac1t\phi$$, a smooth approximation of $$f+\sum_iI_{\{h_i\le0\}}$$. With $$u_i=-1/(th_i(x^\star(t)))$$ and $$v=w/t$$ (dual feasible), the gap is $$f(x^\star(t))-f^\star\le m/t$$. The method: centering with Newton at $$t$$, warm start, $$t\leftarrow\mu t$$, stop when $$m/t\le\epsilon$$. The multiplicative update gives about $$\log(1/\epsilon)$$ centerings and keeps Newton in its quadratic phase (about 5–6 steps each).

---

### 16.3 Barrier vs. primal–dual at a glance (13:00–17:20)

|                            | Barrier method                     | Primal–dual interior-point                            |
| -------------------------- | ---------------------------------- | ----------------------------------------------------- |
| Newton steps per $$t$$     | many (to convergence)              | **one**, then update $$t$$                            |
| Levels of iteration        | outer (centering) + inner (Newton) | **one**: iteration count reflects cost                |
| Dual iterates              | feasible, exact gap $$m/t$$        | **not necessarily feasible**: surrogate gap           |
| Efficiency                 | good                               | **usually better**; empirically sometimes superlinear |
| Intuition / implementation | simpler                            | less intuitive, more complex                          |

Ryan's advice: remember Newton and the barrier method as the minimal second-order toolkit. Primal–dual methods are "the pinnacle achievement of optimization in the 70s, 80s and 90s" and the **workhorse** of commercial solvers for LPs, QPs, QCQPs and SDPs. The barrier method doesn't really make it into those packages.

---

### 16.4 Perturbed KKT as a nonlinear system (17:20–25:30)

From last lecture, the central path solves the **perturbed KKT conditions**:

$$
\nabla f(x)+\sum_iu_i\nabla h_i(x)+A^Tv=0,\qquad u_ih_i(x)=-\frac1t,\qquad h_i(x)\le0,\ \ Ax=b,\ \ u_i\ge0.
$$

Complementary slackness is perturbed from 0 to $$-1/t$$ (negative, since $$u_i\ge0$$ and $$h_i\le0$$). Set the sign constraints aside (they'll be maintained by initialization and backtracking) and stack the equalities. With $$h=(h_1,\dots,h_m)$$ and its Jacobian $$Dh(x)$$ (rows $$\nabla h_i(x)^T$$):

$$
r(x,u,v)=\begin{bmatrix}\nabla f(x)+Dh(x)^Tu+A^Tv\\ -\operatorname{diag}(u)h(x)-\frac1t\mathbf1\\ Ax-b\end{bmatrix}=0.
$$

($$\operatorname{diag}(u)h(x)$$ is the vector with entries $$u_ih_i(x)$$.) The true KKT system has 0 in place of $$-\frac1t\mathbf1$$.

**Newton's method for root finding** (Lecture 14): for $$F(y)=0$$, linearize $$F(y+\Delta y)\approx F(y)+DF(y)\Delta y$$ and solve $$DF(y)\,\Delta y=-F(y)$$. There are two ways to apply it to this system.

---

### 16.5 Version 1: eliminate $$u$$, which gives the barrier method (25:30–30:50)

The middle block is trivial to solve: $$u_i=-1/(th_i(x))$$. Substituting gives a reduced system in $$(x,v)$$:

$$
r(x,v)=\begin{bmatrix}\nabla f(x)+\sum_i\big(-\tfrac{1}{th_i(x)}\big)\nabla h_i(x)+A^Tv\\ Ax-b\end{bmatrix}=0.
$$

Its Newton step solves

$$
\begin{bmatrix}H_{\mathrm{bar}}(x)&A^T\\A&0\end{bmatrix}\begin{bmatrix}\Delta x\\\Delta v\end{bmatrix}=-r(x,v),
$$

$$
H_{\mathrm{bar}}(x)=\nabla^2f(x)+\sum_i\frac{1}{th_i(x)^2}\nabla h_i(x)\nabla h_i(x)^T+\sum_i\Big(-\frac{1}{th_i(x)}\Big)\nabla^2h_i(x),
$$

which is exactly the Hessian of $$f+\frac1t\phi$$. So this is **one equality-constrained Newton step of the barrier method**. We just derived the barrier method from the perturbed KKT conditions.

---

### 16.6 Version 2: keep $$u$$, which gives the primal–dual method (30:50–39:00)

Counterintuitively, **not** eliminating $$u$$ gives better Newton steps. Name the blocks of $$r(y)$$, $$y=(x,u,v)$$:

- **dual residual** $$r_{\mathrm{dual}}=\nabla f(x)+Dh(x)^Tu+A^Tv$$;
- **centrality residual** $$r_{\mathrm{cent}}=-\operatorname{diag}(u)h(x)-\frac1t\mathbf1$$;
- **primal residual** $$r_{\mathrm{prim}}=Ax-b$$.

The Newton step solves

$$
\begin{bmatrix}H_{\mathrm{pd}}(x)&Dh(x)^T&A^T\\-\operatorname{diag}(u)Dh(x)&-\operatorname{diag}(h(x))&0\\A&0&0\end{bmatrix}\begin{bmatrix}\Delta x\\\Delta u\\\Delta v\end{bmatrix}=-\begin{bmatrix}r_{\mathrm{dual}}\\r_{\mathrm{cent}}\\r_{\mathrm{prim}}\end{bmatrix},
$$

with the simpler $$H_{\mathrm{pd}}(x)=\nabla^2f(x)+\sum_iu_i\nabla^2h_i(x)$$ (no chain rule through $$u_i(x)$$).

**Notes:**

- Primal and dual directions are now **coupled** non-trivially; in version 1 the dual was a deterministic function of the primal. The two versions give **different** updates (Newton on a partially solved system is not Newton on the full system).
- **Complication:** backtracking can keep $$u>0$$, but nothing guarantees $$(u,v)$$ lies in the domain of the dual function, so the **dual iterates may be infeasible**. In the barrier method, $$x^\star(t)$$ minimized the Lagrangian at $$(u,v)$$, guaranteeing feasibility.

_Q: why does the barrier method iterate Newton to convergence while primal–dual takes one step?_ Partly history and motivation: the barrier method comes from solving each approximation $$f+\frac1t\phi$$ accurately, so it hugs the central path. Primal–dual takes one Newton step toward the perturbed-KKT solution and updates $$t$$, bouncing around the path.

{% include figure.liquid loading="eager" path="assets/img/convex-optimization/lecture-16/pd-iterates.svg" class="img-fluid rounded" zoomable=true %}

<div class="caption">On a small 2D LP, the barrier method's Newton steps (blue) stay close to the central path, while the primal–dual iterates (red) take a single Newton step per value of t and cut a looser route to the optimal vertex in fewer total steps.</div>

---

### 16.7 The surrogate duality gap (44:30–50:10)

For the barrier method, plugging $$u_i=-1/(th_i)$$ into the dual gave the gap $$-\sum_iu_ih_i(x)=m/t$$. For primal–dual iterates, define the **surrogate duality gap**

$$
\eta=-h(x)^Tu=-\sum_{i=1}^mu_ih_i(x).
$$

It equals the true gap **only if** $$x$$ is primal feasible ($$r_{\mathrm{prim}}=0$$) and $$(u,v)$$ is dual feasible ($$r_{\mathrm{dual}}=0$$, meaning $$x$$ minimizes the Lagrangian, so $$(u,v)$$ is in the dual domain). That's why these blocks are called the primal and dual residuals. Near convergence the iterates are nearly feasible and $$\eta$$ becomes a meaningful gap. If perturbed complementary slackness held exactly, $$\eta=m/t$$, so the matching parameter is $$t=m/\eta$$.

---

### 16.8 The primal–dual interior-point method (50:10–55:50)

1. Choose $$x^{(0)}$$ with $$h_i(x^{(0)})<0$$ for all $$i$$ (it need **not** satisfy $$Ax=b$$), $$u^{(0)}>0$$, any $$v^{(0)}$$. Let $$\eta^{(0)}=-h(x^{(0)})^Tu^{(0)}$$ and fix $$\mu>1$$.
2. For $$k=1,2,3,\dots$$:
   - set $$t=\mu m/\eta^{(k-1)}$$;
   - compute the primal–dual direction $$\Delta y$$ from the Newton system above;
   - choose a step $$s$$ by backtracking and update $$y^{(k)}=y^{(k-1)}+s\,\Delta y$$;
   - compute $$\eta^{(k)}=-h(x^{(k)})^Tu^{(k)}$$;
   - **stop** if $$\eta^{(k)}\le\epsilon$$ **and** $$\big(\Vert r_{\mathrm{prim}}\Vert_2^2+\Vert r_{\mathrm{dual}}\Vert_2^2\big)^{1/2}\le\epsilon$$.

If you start with $$Ax^{(0)}=b$$, Newton steps preserve it. But starting infeasible is allowed (finding a point satisfying both $$Ax=b$$ and $$h<0$$ can itself be expensive), which is an advantage over the barrier method. (Ryan noted the slide's "strictly feasible" should be clarified to mean only $$h_i(x^{(0)})<0$$.)

_Q: why does this converge?_ The specific combination of the multiplicative update via $$\eta$$ and this Newton step keeps iterates in a **neighborhood (tube) of the central path**. Variants (short-step, long-step, ...) use different neighborhoods and norms. See Stephen Wright's book _Primal–Dual Interior-Point Methods_; whole courses exist on these methods. SDP versions are especially impressive and subtle.

---

### 16.9 Backtracking (55:50–59:00)

We need $$h_i(x^+)<0$$ and $$u^+>0$$. **Multi-stage backtracking:**

**Step 1.** Largest step keeping $$u>0$$:

$$
s_{\max}=\min\Big\{1,\ \min\{-u_i/\Delta u_i:\ \Delta u_i<0\}\Big\}.
$$

Use $$s=0.99\,s_{\max}$$ to stay strictly positive.

**Step 2.** Shrink $$s\leftarrow\beta s$$ until $$h_i(x+s\Delta x)<0$$ for all $$i$$.

**Step 3.** Further shrink $$s\leftarrow\beta s$$ until the residual decreases enough:

$$
\Vert r(x+s\Delta x,u+s\Delta u,v+s\Delta v)\Vert_2\le(1-\alpha s)\Vert r(x,u,v)\Vert_2.
$$

Step 3 is optional for feasibility but drives the primal and dual residuals to zero, which matters when starting infeasible.

---

### 16.10 Standard-form LPs (1:05:47–1:15:51)

Primal and dual:

$$
\min_x\ c^Tx\ \ \text{s.t.}\ \ Ax=b,\ x\ge0\qquad\qquad\max_{u,v}\ b^Tv\ \ \text{s.t.}\ \ A^Tv+u=c,\ u\ge0.
$$

"A beautiful symmetry; worth memorizing." KKT:

1. stationarity: $$A^Tv+u=c$$;
2. complementary slackness: $$x_iu_i=0$$;
3. primal feasibility: $$Ax=b$$, $$x\ge0$$;
4. dual feasibility: $$u\ge0$$.

**How methods differ:** interior-point methods maintain 1, 3 and 4 and reach 2 in the limit via $$x_iu_i=1/t$$. The **simplex method** maintains 1, 2 and 3 (moving among vertices) and reaches 4 at the end.

**Perturbed KKT** ($$h_i(x)=-x_i$$): $$A^Tv+u-c=0$$, $$Ax-b=0$$, $$x_iu_i=1/t$$.

- **Barrier:** eliminate $$u=\frac1t\operatorname{diag}(x)^{-1}\mathbf1$$ and solve $$A^Tv+\frac1t\operatorname{diag}(x)^{-1}\mathbf1-c=0$$, $$Ax=b$$ by Newton steps in $$(x,v)$$ to convergence, then $$t\leftarrow\mu t$$.
- **Primal–dual:** solve the full system in $$(x,u,v)$$ with one Newton step, then update $$t$$.

**Example** (B&V): a standard-form LP with 50 variables and 100 equality constraints.

- Barrier: about 80 Newton steps ($$\mu=2$$) or about 30–40 ($$\mu=50$$, $$150$$) to reach a gap of about $$10^{-4}$$. Robust to $$\mu$$.
- Primal–dual ($$\mu=10$$): about 15–20 iterations to $$10^{-4}$$, and near $$10^{-10}$$ after 25–30. The feasibility residual is essentially zero after about 20 iterations, so the surrogate gap is then trustworthy.

As $$m$$ grows, iteration counts grow only slowly (about $$\log(m/\epsilon)$$ for the barrier method), even when primal–dual is run to four orders of magnitude higher accuracy. The primal–dual method is often more efficient, sometimes superlinear, and it is what your favorite standard solver uses.

{% include figure.liquid loading="eager" path="assets/img/convex-optimization/lecture-16/pd-vs-barrier.svg" class="img-fluid rounded" zoomable=true %}

<div class="caption">Both methods on a random inequality-form LP: the barrier method's gap m/t drops in a staircase, one step per centering, while the primal–dual method drives its surrogate gap and dual residual to about 10⁻¹⁰ in roughly 20 Newton steps.</div>

---

### 16.11 Lecture 16 takeaways

- Both methods are **Newton root-finding on the perturbed KKT system** ($$u_ih_i=-1/t$$).
- **Eliminating $$u$$** gives the barrier Newton step (with the Hessian of $$f+\frac1t\phi$$); **keeping $$u$$** gives the primal–dual step with $$H_{\mathrm{pd}}=\nabla^2f+\sum u_i\nabla^2h_i$$.
- Primal–dual takes **one Newton step per $$t$$**, so it has a single loop, often converges faster (sometimes superlinearly), and can start primal infeasible.
- Dual iterates may be infeasible: use the **surrogate gap** $$\eta=-h(x)^Tu$$ together with the **primal and dual residuals** for stopping; set $$t=\mu m/\eta$$.
- **Backtracking:** keep $$u>0$$ (ratio test), keep $$h<0$$, then require sufficient residual decrease.
- **Standard-form LP:** interior-point methods relax complementary slackness; simplex relaxes dual feasibility.

**Coming next (Lecture 17, guest lecture):** quasi-Newton methods.
