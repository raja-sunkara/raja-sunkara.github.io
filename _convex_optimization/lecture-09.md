---
layout: page
title: "Lecture 9: Acceleration and Stochastic Gradient Descent"
description: "Nesterov acceleration for proximal gradient (O(1/k^2) rate, FISTA, when acceleration does not help), then stochastic gradient descent: unbiased gradients, step sizes, rates, mini-batches, variance reduction, SGD in machine learning, and early stopping as implicit regularization."
lecture: 9
video: https://www.youtube.com/watch?v=ht-gvPFsYh4
slides: https://www.stat.cmu.edu/~ryantibs/convexopt-F18/lectures/stochastic-gd.pdf
---

[&larr; All lectures]({{ '/convex-optimization/' | relative_url }}) · [Video](https://www.youtube.com/watch?v=ht-gvPFsYh4) (~82 min) · [Slides](https://www.stat.cmu.edu/~ryantibs/convexopt-F18/lectures/stochastic-gd.pdf)

The first half finishes the acceleration part of the [proximal gradient slides](https://www.stat.cmu.edu/~ryantibs/convexopt-F18/lectures/prox-grad.pdf); the second half covers stochastic gradient descent.

### 9.1 Recap: proximal gradient (0:00–3:20)

For $$\min_x g(x)+h(x)$$ with $$g$$ convex and smooth and $$h$$ convex with an inexpensive prox,

$$
\operatorname{prox}_{h,t}(x)=\arg\min_z\frac{1}{2t}\Vert x-z\Vert_2^2+h(z),\qquad x^{(k)}=\operatorname{prox}_{h,t_k}\big(x^{(k-1)}-t_k\nabla g(x^{(k-1)})\big).
$$

Examples: the prox of $$\Vert\cdot\Vert_1$$ is soft-thresholding, the prox of the trace norm is matrix soft-thresholding, and the prox of an indicator is projection (giving projected gradient). With $$t\le1/L$$ or backtracking, the rate is $$O(1/\epsilon)$$, the same as gradient descent.

---

### 9.2 Accelerated proximal gradient (3:20–10:10)

**History.** _Momentum_ in iterative methods predates Nesterov (at least to Polyak in the 1960s). Nesterov's four papers (early 1980s to late 2000s) gave _particular_ momentum schemes with **provable** speedups; generic momentum need not have such guarantees. The lecture follows Nesterov (1983) and its composite extension by Beck and Teboulle (2008).

**Method.** Set $$x^{(-1)}=x^{(0)}$$. For $$k=1,2,3,\dots$$:

$$
v=x^{(k-1)}+\frac{k-2}{k+1}\big(x^{(k-1)}-x^{(k-2)}\big),\qquad x^{(k)}=\operatorname{prox}_{h,t_k}\big(v-t_k\nabla g(v)\big).
$$

- Instead of taking the prox-gradient step at $$x^{(k-1)}$$, first push along the direction of the last move, from $$x^{(k-2)}$$ to $$x^{(k-1)}$$, landing at $$v$$, then take the step from $$v$$.
- The momentum weights are special: they must satisfy certain conditions for the guarantee, and $$(k-2)/(k+1)$$ is a simple choice that works. There is no momentum at $$k=1,2$$; the weight then approaches 1 quickly.
- With $$h=0$$: the **accelerated gradient method**.

**Not a descent method.** Zoom into the lasso convergence plot from last time and the accelerated curve shows small bumps, **"Nesterov ripples"**, so call it the accelerated gradient _method_, not _descent_.

- _Q: should we track the best iterate, as with subgradients?_ The ripples are mild; people usually just keep the last iterate.
- _Q: why the ripples?_ Not fully understood. Work analyzing acceleration with infinitesimal step sizes (ODE / continuous-time limits) tries to explain such dynamics.

---

### 9.3 Backtracking and convergence (10:10–14:30)

**Backtracking for acceleration** differs in one important way: at iteration $$k$$ you **start from the previous step size $$t_{k-1}$$**, not from a large $$t_{\mathrm{init}}$$. So step sizes can only decrease. With $$x^+=\operatorname{prox}_{h,t}(v-t\nabla g(v))$$, shrink $$t\leftarrow\beta t$$ while

$$
g(x^+)>g(v)+\nabla g(v)^T(x^+-v)+\frac{1}{2t}\Vert x^+-v\Vert_2^2.
$$

This is required by the Beck–Teboulle analysis. It works against acceleration somewhat, but in practice the momentum tends to wash this out. More complicated strategies avoid it.

> **Theorem.** With $$g$$ convex with $$L$$-Lipschitz gradient and $$h$$ convex with computable prox (the **same assumptions** as before), accelerated proximal gradient with fixed $$t\le1/L$$ satisfies
>
> $$f(x^{(k)})-f^\star\ \le\ \frac{2\Vert x^{(0)}-x^\star\Vert_2^2}{t(k+1)^2},$$
>
> and the same with $$t=\beta/L$$ under backtracking.

So the rate is $$O(1/k^2)$$, i.e. $$O(1/\sqrt\epsilon)$$ iterations. This **matches Nesterov's lower bound** for first-order methods, even in the simpler smooth case $$h=0$$. In theory there's no point designing a faster first-order method; you can only improve constants or practical behavior.

---

### 9.4 FISTA and empirical evidence (14:30–22:15)

**FISTA** (fast ISTA) is acceleration applied to ISTA for the lasso:

$$
v=\beta^{(k-1)}+\frac{k-2}{k+1}\big(\beta^{(k-1)}-\beta^{(k-2)}\big),\qquad \beta^{(k)}=S_{\lambda t_k}\big(v+t_kX^T(y-Xv)\big).
$$

**Experiments.** 100 random lasso instances ($$n=100$$, $$p=500$$, fixed $$\lambda$$): essentially every accelerated run dominates every unaccelerated one, and the mean curves are well separated. For $$\ell_1$$-regularized **logistic regression** the same holds. Switching to logistic loss only changes the gradient (a few exponentials), which is the strength of the proximal framework.

_Q: where does the randomness come from?_ Data generated as $$y=X\beta+\epsilon$$ with random $$X$$ and noise, 100 replications.

_Q: intuition for why acceleration helps?_ Near optimality, gradients get small, and with step sizes capped (around $$1/L$$) plain gradient steps make tiny progress. If the last move was a good one, momentum keeps pushing in that good direction. Beyond this, Ryan says Nesterov acceleration is "not as well understood as it should be": the proof is mechanical and not insightful. Continuous-time analyses try to explain it. _Q: is it approximating a second-order method?_ Not really; second-order methods converge much faster.

_Q: where do the weight conditions come from?_ See Beck and Teboulle (2008), which gives sufficient conditions on the momentum weights, analogous to the step-size conditions for subgradient methods.

---

### 9.5 Is acceleration always useful? (22:15–30:30)

Surprisingly, **no**.

**Warm starts.** In practice we solve over a **path of tuning parameters** $$\lambda_1>\lambda_2>\dots>\lambda_r$$ (for cross-validation). Start at the largest $$\lambda$$, where proximal gradient converges fastest: many coordinates are zeroed and stay fixed. Initialize each subsequent problem at the previous solution. Solutions vary continuously in $$\lambda$$, so this is a great initialization. With warm starts, acceleration often makes **little difference**. It helps most with **cold starts**.

**Matrix completion: acceleration can hurt.** Recall soft-impute with $$t=1$$:

$$
B^+=S_\lambda\big(P_\Omega(Y)+P_\Omega^\perp(B)\big).
$$

The argument is **sparse + low rank**, so its SVD is cheap. With acceleration, the prox is applied at $$v$$, a combination of two low-rank iterates, which is **not low rank** in general (rank isn't convex: half of one rank-1 matrix plus half of another can have rank 2). The SVD becomes expensive. Mazumder, Hastie & Tibshirani show empirically that acceleration hurts here. This doesn't contradict the theory: iteration counts drop, but **each iteration costs much more**.

---

### 9.6 Stochastic gradient descent (34:40–44:50)

**Setting:** a criterion that is an **average** of functions,

$$
\min_x\ f(x)=\frac1m\sum_{i=1}^mf_i(x).
$$

_Class example:_ least squares, $$\frac1n\sum_i(y_i-x_i^T\beta)^2$$. More generally, maximum likelihood and **empirical risk minimization**, with one loss term per data point, are very common in stats/ML.

**Gradient descent** uses $$\nabla f=\frac1m\sum_i\nabla f_i$$:

$$
x^{(k)}=x^{(k-1)}-t_k\cdot\frac1m\sum_{i=1}^m\nabla f_i(x^{(k-1)}).
$$

**Stochastic gradient descent** uses one function at a time:

$$
x^{(k)}=x^{(k-1)}-t_k\nabla f_{i_k}(x^{(k-1)}),\qquad i_k\in\{1,\dots,m\}.
$$

Two index rules:

- **Randomized:** $$i_k$$ uniform on $$\{1,\dots,m\}$$. More common, and much easier to analyze (expectations).
- **Cyclic:** $$i_k=1,2,\dots,m,1,2,\dots$$. Harder to analyze; some advocate it in practice.

Under the randomized rule, $$\mathbb{E}[\nabla f_{i_k}(x)]=\nabla f(x)$$: SGD uses an **unbiased estimate** of the gradient.

**Appeal:** the per-iteration cost is **independent of $$m$$**, and the **memory** savings are big too: load one data point, compute its gradient, step.

**Example: logistic regression.** With $$f_i(\beta)=-y_ix_i^T\beta+\log(1+e^{x_i^T\beta})$$, the full gradient is $$-\frac1n\sum_i(y_i-p_i(\beta))x_i$$ with $$p_i(\beta)=1/(1+e^{-x_i^T\beta})$$. A full (**batch**) step costs $$O(np)$$ and a stochastic step $$O(p)$$. For $$n$$ in the hundreds of millions, you can afford many stochastic steps but few batch steps.

**The classic picture** (tiny example, $$n=10$$, $$p=2$$): SGD makes great progress **far from the optimum**, then **bounces around near it**, while batch gradient descent converges smoothly.

{% include figure.liquid loading="eager" path="assets/img/convex-optimization/lecture-09/sgd-vs-gd-path.svg" class="img-fluid rounded" zoomable=true %}

<div class="caption">Batch gradient descent (blue) and SGD with a fixed step (red) on a small regularized logistic regression: SGD heads toward the optimum quickly but then wanders around it, while each blue step uses all n gradients.</div>

_Q: can momentum etc. speed SGD up?_ Yes, there are many variants (see §9.9).

---

### 9.7 Step sizes and convergence rates (44:50–53:45)

**Standard in optimization: diminishing steps**, e.g. $$t_k=1/k$$.

**Why not fixed steps?** Consider the cyclic rule with fixed $$t$$ over one full cycle of $$m$$ updates:

$$
x^{(k+m)}=x^{(k)}-t\sum_{i=1}^m\nabla f_i\big(x^{(k+i-1)}\big),
$$

whereas one batch step moves by $$t\sum_{i=1}^m\nabla f_i(x^{(k)})$$. The difference,

$$
t\sum_{i=1}^m\big[\nabla f_i(x^{(k+i-1)})-\nabla f_i(x^{(k)})\big],
$$

**does not vanish** as $$k$$ grows when $$t$$ is constant, so SGD with fixed $$t$$ doesn't converge. The step must shrink to kill this discrepancy.

**Rates (convex $$f$$):**

| Assumptions               | Gradient descent    | SGD                    |
| ------------------------- | ------------------- | ---------------------- |
| convex (subgradient-type) | $$O(1/\sqrt k)$$    | $$O(1/\sqrt k)$$       |
| + Lipschitz gradient      | $$O(1/k)$$          | still $$O(1/\sqrt k)$$ |
| + strongly convex         | $$O(c^k)$$ (linear) | $$O(1/k)$$             |

(SGD rates are for expected suboptimality; see Nemirovski et al., or Bertsekas' monograph.) Startling: SGD **does not adapt** to smoothness or strong convexity. It matches gradient descent only in the most basic setting. Optimization people long viewed this as SGD's downfall.

Two responses: (1) improve SGD; (2) ask whether we really care (an ML perspective, §9.10).

---

### 9.8 Mini-batches (53:45–1:00:50)

Sample a random subset $$I_k$$ of size $$b$$ and use

$$
x^{(k)}=x^{(k-1)}-t_k\cdot\frac1b\sum_{i\in I_k}\nabla f_i(x^{(k-1)}).
$$

Still unbiased; the gradient variance drops by a factor $$1/b$$, but each step costs $$b$$ times more, so the trade-off is unclear.

**Example:** regularized logistic regression $$\frac1n\sum_i\big[-y_ix_i^T\beta+\log(1+e^{x_i^T\beta})\big]+\frac\lambda2\Vert\beta\Vert_2^2$$, with $$n=10{,}000$$, $$p=20$$, fixed step sizes. Costs per step are $$O(np)$$ for batch, $$O(bp)$$ for a mini-batch, and $$O(p)$$ for stochastic.

- **Per iteration:** bigger batches look much better ($$b=100$$ is close to full gradient).
- **Per flop:** mini-batches **don't help**. Variance reduction is paid for exactly by the extra cost; SGD may make the most progress per unit computation (but stalls, bouncing around).
- **Suboptimality on a log scale:** full gradient descent shows a straight line (linear rate; the $$\ell_2$$ penalty makes it strongly convex). The stochastic methods look "pathetic" for high accuracy.

{% include figure.liquid loading="eager" path="assets/img/convex-optimization/lecture-09/minibatch.svg" class="img-fluid rounded" zoomable=true %}

<div class="caption">A rerun of the mini-batch experiment (n = 10,000, p = 20, fixed step): per iteration, larger batches look better, but per unit of computation, small batches make faster early progress and larger batches only pay more for the same decrease, while plain SGD stalls at a noisy level.</div>

**Summary:** SGD is super effective in iteration cost and memory and is the de facto standard for huge sums, but it's slow to converge and doesn't adapt to strong convexity. Theory agrees mini-batches don't improve rates per computation. They remain popular for **implementation** reasons: communication, data loading and parallel hardware.

---

### 9.9 The end of the story? Variance reduction (1:00:50–1:04:35)

For a while people thought so, partly because of matching **lower bounds** for stochastic optimization. But those bounds are for the more general problem

$$
\min_x\ \mathbb{E}_\xi\big[F(x,\xi)\big]=\int F(x,\xi)\,dP(\xi),
$$

e.g. you only observe $$F$$ at noisy perturbations of $$x$$. A **finite sum** is a special case, and the lower bounds **don't apply** to it, something recognized only around 2014–2015. Since then, **variance reduction** methods (**SVRG, SAG, SAGA**) keep a table of past gradients to better estimate the current one, and they **recover gradient descent's rates** on finite sums: linear under strong convexity and $$O(1/k)$$ with a Lipschitz gradient. In Ryan's experience they can be much faster than SGD in practice.

Other popular variants use momentum, **coordinate-adaptive step sizes** and averaging: **AdaGrad, Adam, AdaMax**, and many more. Possibly an advanced lecture later.

---

### 9.10 SGD in large-scale machine learning (1:04:35–1:12:40)

In ML, high-accuracy optimization often **doesn't matter**: on a hard prediction task, knowing logistic coefficients to 10 digits doesn't change test accuracy. Bouncing around the optimum is fine.

- Hence **fixed step sizes** are the norm (diminishing ones are uncommon). A typical heuristic: try many fixed step sizes on a **small fraction of the training data**, run each for a budget of iterations, and use the one that made the most progress on the full data.
- See Bottou's "Stochastic gradient tricks" (2012) for many heuristics.
- _Q: so it's not a descent method?_ Right. John Duchi suggests calling it **SGE, "stochastic gradient experience,"** given how much personal tuning sweat goes into making it work.
- _Q: is the point to improve generalization?_ No, not here: it's that generalization barely changes whether or not you run 10,000 more iterations. That's distinct from early stopping (next).

---

### 9.11 Early stopping and implicit regularization (1:12:40–1:22:30)

Strange to optimizers, central to ML. Consider logistic regression with **large $$p$$**.

**Explicit regularization** (constrained form):

$$
\min_\beta\ \frac1n\sum_{i=1}^n\big[-y_ix_i^T\beta+\log(1+e^{x_i^T\beta})\big]\quad\text{s.t.}\quad\Vert\beta\Vert_2\le t.
$$

This trades a bit of bias for a large variance reduction and better out-of-sample prediction.

**Early stopping:** run gradient descent on the **unregularized** problem, from $$\beta^{(0)}=0$$ with a small step $$\epsilon$$, and stop **far from the optimum** (the unregularized optimum would predict poorly when $$p$$ is large). Treat $$\beta^{(k)}$$ as an approximate solution of the constrained problem with $$t=\Vert\beta^{(k)}\Vert_2$$. As $$k$$ grows, the iterates approximately trace the **regularization path**. Monitor held-out error along the path and pick a good iterate (a bias–variance trade-off).

- _Folklore origin:_ Bell Labs researchers training neural nets in the 1980s, whose computer died overnight, stopping gradient descent early, and the result was better.
- _Advantages:_ convenient (no regularizer to implement) and efficient: one run gives a whole path, versus solving over many $$t$$ with warm starts.
- **Empirical connection:** gradient descent with tiny steps (**gradient flow**) versus the ridge-logistic path, both plotted against $$\Vert\beta\Vert_2$$, are **similar but not identical**, even in the limit. Still, there is abundant evidence of competitive statistical performance. Nothing here is specific to logistic loss.

{% include figure.liquid loading="eager" path="assets/img/convex-optimization/lecture-09/early-stopping.svg" class="img-fluid rounded" zoomable=true %}

<div class="caption">Coefficient paths for a small logistic regression: the exact ℓ2-constrained (ridge) path, left, and the path of gradient-descent iterates started at zero, right, plotted against the ℓ2 norm. They are strikingly similar but not identical.</div>

- **Other algorithms give other regularizers:** early-stopped _coordinate descent_ mimics $$\ell_1$$ regularization; other algorithms mimic the trace norm, and so on (see Ryan's paper on this).
- This is **implicit (algorithmic) regularization**; **dropout** for deep nets is another example. It is a rich intersection of optimization and ML.

---

### 9.12 Lecture 9 takeaways

- **Accelerated proximal gradient:** momentum $$v=x^{(k-1)}+\frac{k-2}{k+1}(x^{(k-1)}-x^{(k-2)})$$, then a prox-gradient step at $$v$$. Rate **$$O(1/k^2)$$**, optimal for first-order methods. Not monotone (Nesterov ripples); backtracking must not increase $$t$$.
- **FISTA** dominates ISTA on lasso/logistic instances, but acceleration matters less with **warm starts**, and it can **hurt** when it breaks structure (matrix completion: the SVD of a non-low-rank matrix).
- **SGD** for $$\frac1m\sum f_i$$: unbiased gradient estimates, $$O(p)$$ per step and low memory; great far from the optimum, noisy near it.
- Fixed-step SGD doesn't converge (diminishing steps are needed). SGD rates **don't improve** with smoothness or strong convexity ($$O(1/\sqrt k)$$, $$O(1/k)$$).
- **Mini-batches** reduce variance but not cost per progress; useful for systems reasons.
- **Variance reduction** (SVRG/SAG/SAGA) recovers gradient-descent rates for finite sums; Adam-type methods are popular in ML.
- In ML: fixed steps tuned on subsamples; **early stopping** of gradient descent approximates ridge regularization (**implicit regularization**).

**Coming next (Lecture 10):** duality, starting with linear programs.
