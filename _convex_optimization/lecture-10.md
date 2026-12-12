---
layout: page
title: "Lecture 10: Duality in Linear Programs"
description: "Constructing LP duals by combining constraints to lower-bound the optimal value, the general-form LP dual, max-flow/min-cut as LP duality and a tight relaxation, Lagrangian duality for LPs, and von Neumann's minimax theorem for matrix games."
lecture: 10
video: https://www.youtube.com/watch?v=AiyY9LJmDzA
slides: https://www.stat.cmu.edu/~ryantibs/convexopt-F18/lectures/dual-lps.pdf
---

[&larr; All lectures]({{ '/convex-optimization/' | relative_url }}) · [Video](https://www.youtube.com/watch?v=AiyY9LJmDzA) (~74 min) · [Slides](https://www.stat.cmu.edu/~ryantibs/convexopt-F18/lectures/dual-lps.pdf)

### 10.1 A new unit: duality and optimality (2:50–6:30)

After a theory unit (convexity) and a first-order algorithms unit, this is the second theory unit: **duality and optimality**. Editorial: duality is "an absolutely beautiful subject." The arguments are mathematically simple but lead to deep conclusions. Today builds duality **constructively** for linear programs, then previews the more general **Lagrangian** duality.

(Recap of SGD: unbiased gradient estimates for averages $$\frac1m\sum_if_i$$, cheap iterations, but slower rates that don't adapt to strong convexity.)

---

### 10.2 Lower-bounding an LP: warm-up examples (6:30–21:00)

**Goal:** find a lower bound $$B\le f^\star$$ on the optimal value, as tight as possible.

**Example 1.**

$$
\min_{x,y}\ x+y\quad\text{s.t.}\quad x+y\ge2,\ x\ge0,\ y\ge0.
$$

The first constraint directly says $$x+y\ge2$$, so $$B=2$$. Too easy?

**Example 2.** Same constraints, criterion $$x+3y$$. Multiply $$y\ge0$$ by 2 and add it to $$x+y\ge2$$:

$$
x+3y\ge2,
$$

so again $$B=2$$. We **generated** a new valid inequality by taking nonnegative combinations of the constraints.

**Example 3 (general criterion).** $$\min\ px+qy$$ subject to the same constraints. For any $$a,b,c\ge0$$,

$$
a(x+y)\ge2a,\quad bx\ge0,\quad cy\ge0\ \Longrightarrow\ (a+b)x+(a+c)y\ge2a.
$$

If $$a+b=p$$ and $$a+c=q$$, the left side **is the criterion**, so $$px+qy\ge2a$$ at every feasible point. The **best** lower bound solves

$$
\max_{a,b,c}\ 2a\quad\text{s.t.}\quad a+b=p,\ a+c=q,\ a,b,c\ge0,
$$

which is itself an LP: the **dual LP**. The original is the **primal**.

**Observations:**

- **One dual variable per primal constraint** (here 3 constraints give $$a,b,c$$). _Student remark:_ $$b$$ can be eliminated; true, it just simplifies the dual. _When are constraints tight?_ That's answered by **complementary slackness** (KKT, upcoming).
- _What if no feasible $$a,b,c$$ exists_ (e.g. $$p<0$$)? Then the dual is a max over the empty set, $$-\infty$$: a trivial bound. But then the primal is also $$-\infty$$ (take $$x\to\infty$$, $$y=0$$), so the bound is still tight.
- _Poll: is the dual bound tight in general?_ For LPs, **essentially always**, except in pathological cases (more next lecture).

**Example 4 (with an equality constraint).**

$$
\min\ px+qy\quad\text{s.t.}\quad x\ge0,\ y\le1,\ 3x+y=2.
$$

Take $$a,b\ge0$$ for the inequalities (write $$y\le1$$ as $$-y\ge-1$$) and $$c$$ **unrestricted in sign** for the equality (an equality can be multiplied by any number):

$$
ax\ge0,\quad -by\ge-b,\quad 3cx+cy=2c\ \Longrightarrow\ (a+3c)x+(c-b)y\ge2c-b.
$$

Dual:

$$
\max_{a,b,c}\ 2c-b\quad\text{s.t.}\quad a+3c=p,\ c-b=q,\ a,b\ge0.
$$

---

### 10.3 Duality for general-form LPs (21:00–29:20)

Primal:

$$
\min_x\ c^Tx\quad\text{s.t.}\quad Ax=b,\ Gx\le h.
$$

Take $$u$$ (any sign, one entry per equality) and $$v\ge0$$ (one per inequality). For feasible $$x$$, $$u^T(Ax-b)=0$$ and $$v^T(Gx-h)\le0$$, so

$$
u^T(Ax-b)+v^T(Gx-h)\le0\iff(-A^Tu-G^Tv)^Tx\ge-b^Tu-h^Tv.
$$

If $$-A^Tu-G^Tv=c$$, the left side is $$c^Tx$$, giving the bound $$c^Tx\ge-b^Tu-h^Tv$$. Maximizing it:

$$
\max_{u,v}\ -b^Tu-h^Tv\quad\text{s.t.}\quad -A^Tu-G^Tv=c,\ v\ge0.
$$

This is the dual of **any** LP. By construction, primal optimal value $$\ge$$ dual optimal value.

---

### 10.4 Max flow and min cut (29:20–47:00)

A rich history: Ford and Fulkerson and Soviet mathematicians worked in parallel in the post-war period, and advances in one camp spurred the other (see Schrijver's history paper).

**Setup.** A directed graph $$G=(V,E)$$ with source $$s$$ and sink $$t$$. A **flow** $$f\in\mathbb{R}^{\lvert E\rvert}$$ satisfies:

- $$f_{ij}\ge0$$ for all $$(i,j)\in E$$ (push only along edge directions);
- $$f_{ij}\le c_{ij}$$, with edge **capacities** $$c_{ij}$$;
- **conservation:** $$\sum_{(i,k)\in E}f_{ik}=\sum_{(k,j)\in E}f_{kj}$$ for all $$k\in V\setminus\{s,t\}$$ (what enters a node leaves it).

**Max flow:**

$$
\max_f\ \sum_{(s,j)\in E}f_{sj}\quad\text{s.t. the three conditions above},
$$

an LP: linear objective, linear inequalities and equalities.

**Dual (upper bound, since this is a max).** Assign $$a_{ij}\ge0$$ to $$f_{ij}\ge0$$, $$b_{ij}\ge0$$ to $$-f_{ij}\ge-c_{ij}$$, and $$x_k$$ (free) to conservation at node $$k$$. Combining constraints gives

$$
\sum_{(i,j)\in E}\big[-a_{ij}f_{ij}+b_{ij}(f_{ij}-c_{ij})\big]+\sum_{k\ne s,t}x_k\Big(\sum_{(i,k)}f_{ik}-\sum_{(k,j)}f_{kj}\Big)\le0.
$$

Rearranged as $$\sum M_{ij}(a,b,x)f_{ij}\le\sum b_{ij}c_{ij}$$. Requiring the coefficients to reproduce the criterion (1 on edges out of $$s$$, 0 elsewhere) and eliminating $$a$$ gives

$$
\min_{b,x}\ \sum_{(i,j)\in E}b_{ij}c_{ij}\quad\text{s.t.}\quad b_{ij}+x_j-x_i\ge0,\ b\ge0,\ x_s=1,\ x_t=0.
$$

**Interpretation.** The constraints force $$0\le x\le1$$. Suppose the solution has $$x$$ **binary**. Let $$A=\{k:x_k=1\}\ni s$$ and $$B=\{k:x_k=0\}\ni t$$. The constraint $$b_{ij}\ge x_i-x_j$$ only bites for $$i\in A$$, $$j\in B$$, forcing $$b_{ij}=1$$, so the criterion becomes

$$
\sum_{i\in A,\ j\in B}c_{ij},
$$

the **capacity of the cut** $$(A,B)$$. So the binary version is **min cut**, and the dual LP is its **LP relaxation** ($$x_k\in\{0,1\}$$ relaxed to $$[0,1]$$). Chain of inequalities:

$$
\text{max flow}\ \le\ \text{dual LP optimal value}\ \le\ \text{min cut capacity}.
$$

(The first is duality; the second holds because a relaxation can only lower a minimum.) The **max-flow min-cut theorem** (Ford–Fulkerson) says max flow $$=$$ min cut, so **all are equalities**. Two conclusions:

1. The combinatorial, nonconvex min-cut problem **equals its convex relaxation**.
2. **Strong duality** holds here: the dual is tight.

{% include figure.liquid loading="eager" path="assets/img/convex-optimization/lecture-10/maxflow-mincut.svg" class="img-fluid rounded" zoomable=true %}

<div class="caption">A small network solved with an LP solver: edge labels show flow/capacity. The dual LP returns a 0/1 labeling of the nodes (blue: source side, orange: sink side), and the capacities of the red edges crossing the cut add up exactly to the maximum flow.</div>

---

### 10.5 Another perspective: Lagrangian duality for LPs (47:00–52:40)

Same primal $$\min c^Tx$$ s.t. $$Ax=b$$, $$Gx\le h$$. For $$u$$ free and $$v\ge0$$ and any **feasible** $$x$$:

$$
c^Tx\ \ge\ c^Tx+u^T(Ax-b)+v^T(Gx-h)=:L(x,u,v),
$$

the **Lagrangian**. Let $$C$$ be the feasible set. Then

$$
f^\star=\min_{x\in C}c^Tx\ \ge\ \min_{x\in C}L(x,u,v)\ \ge\ \min_{x\in\mathbb{R}^n}L(x,u,v)=:g(u,v).
$$

Dropping the constraint can only lower the minimum. Since $$L$$ is **linear** in $$x$$:

$$
g(u,v)=\begin{cases}-b^Tu-h^Tv & \text{if } c+A^Tu+G^Tv=0\\ -\infty&\text{otherwise.}\end{cases}
$$

Maximizing $$g$$ over $$u$$ and $$v\ge0$$ reproduces **exactly the same dual**. This route is less constructive, but **much more general**: it applies to arbitrary (even nonconvex) problems. It is the focus of next lecture.

---

### 10.6 Matrix games and von Neumann's minimax theorem (52:40–1:13:45)

Two players: Ryan (R) and **John von Neumann** (J). A **payout matrix** $$P\in\mathbb{R}^{m\times n}$$: J picks row $$i$$, R picks column $$j$$, and J pays R $$P_{ij}$$ (negative means R pays). **Mixed strategies:** J draws $$i$$ from $$x\in\Delta_m$$ and R draws $$j$$ from $$y\in\Delta_n$$ independently, where $$\Delta$$ denotes the probability simplex. The expected payout to R is

$$
\sum_{i,j}x_iy_jP_{ij}=x^TPy.
$$

**Case 1: J reveals $$x$$ first.** R solves $$\max_{y\in\Delta_n}(P^Tx)^Ty$$, a linear function over the simplex, maximized by putting all mass on the largest entry: value $$\max_j(P^Tx)_j$$. Knowing this, J protects himself:

$$
f_1^\star=\min_{x\in\Delta_m}\ \max_{j=1,\dots,n}(P^Tx)_j.
$$

**Case 2: R reveals $$y$$ first.** By the same logic,

$$
f_2^\star=\max_{y\in\Delta_n}\ \min_{i=1,\dots,m}(Py)_i.
$$

Clearly $$f_1^\star\ge f_2^\star$$: it can't be worse for R to know J's strategy. **Von Neumann's minimax theorem:** $$f_1^\star=f_2^\star$$. Under optimal play it doesn't matter who reveals first, a surprising result.

**Proof via LP duality.** Rewrite Case 1 as an LP with an epigraph variable $$t$$:

$$
\min_{x,t}\ t\quad\text{s.t.}\quad x\ge0,\ \mathbf{1}^Tx=1,\ P^Tx\le t\mathbf{1}
$$

(never loose at the optimum, so equivalent). Lagrangian with multipliers $$u\ge0$$ (for $$-x\le0$$), $$v$$ free (for the equality), and $$y\ge0$$ (for $$P^Tx-t\mathbf1\le0$$):

$$
L(x,t,u,v,y)=t-u^Tx+v(1-\mathbf1^Tx)+y^T(P^Tx-t\mathbf1)=(Py-u-v\mathbf1)^Tx+(1-\mathbf1^Ty)\,t+v.
$$

Minimizing over $$x,t$$ gives $$g=v$$ if $$Py-u-v\mathbf1=0$$ and $$\mathbf1^Ty=1$$, and $$-\infty$$ otherwise. The dual is

$$
\max_{u,v,y}\ v\quad\text{s.t.}\quad Py-u=v\mathbf1,\ \mathbf1^Ty=1,\ u\ge0,\ y\ge0
\ \iff\
\max_{y\in\Delta_n,\,v}\ v\quad\text{s.t.}\quad Py\ge v\mathbf1,
$$

eliminating $$u$$ (it turns the equality into $$\ge$$). Eliminating the "slack" $$v$$ gives exactly $$\max_{y\in\Delta_n}\min_i(Py)_i$$, Case 2. So the two problems are **LP duals**, and LP strong duality gives $$f_1^\star=f_2^\star$$. ∎ (The multiplier was named $$y$$ on purpose.)

{% include figure.liquid loading="eager" path="assets/img/convex-optimization/lecture-10/matrix-game.svg" class="img-fluid rounded" zoomable=true %}

<div class="caption">A 2×2 game: the blue curve is R's best payout when J commits to x, minimized by J; the orange curve is J's best defense when R commits to y, maximized by R. The min of the upper envelope equals the max of the lower one, as the minimax theorem asserts.</div>

Two famous theorems, max-flow min-cut and the minimax theorem, are both just **LP duality**.

---

### 10.7 Lecture 10 takeaways

- The **LP dual** comes from combining constraints with multipliers: **nonnegative** for inequalities, **free** for equalities, chosen so the combination reproduces the criterion. Maximize the resulting lower bound.
- One dual variable per primal constraint; a min-primal gives a max-dual and vice versa. **Weak duality** (dual $$\le$$ primal) holds by construction.
- General LP $$\min c^Tx$$ s.t. $$Ax=b$$, $$Gx\le h$$ has dual $$\max -b^Tu-h^Tv$$ s.t. $$-A^Tu-G^Tv=c$$, $$v\ge0$$.
- **Max flow $$=$$ min cut**: the dual of max flow is the LP relaxation of min cut, and both inequalities are tight (a tight convex relaxation of a combinatorial problem, plus strong duality).
- **Lagrangian duality** gives the same dual by minimizing $$L(x,u,v)$$ over unconstrained $$x$$, and it generalizes to any problem.
- **Minimax theorem:** $$\min_x\max_j(P^Tx)_j=\max_y\min_i(Py)_i$$ for mixed strategies, a consequence of LP strong duality.

**Coming next (Lecture 11):** Lagrangian duality for general programs; weak and strong duality, Slater's condition.
