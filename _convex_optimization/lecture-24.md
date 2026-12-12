---
layout: page
title: "Lecture 24: Modern Stochastic Methods"
description: "Revisiting SGD for finite sums, why SGD cannot use fixed step sizes, variance reduction (SAG and SAGA) and the control-variate view of their bias-variance tradeoff, optimality of accelerated variance-reduced methods, momentum (heavy ball vs. Nesterov), and adaptive step sizes (AdaGrad)."
lecture: 24
video: https://www.youtube.com/watch?v=WuDgJbfGaMc
slides: https://www.stat.cmu.edu/~ryantibs/convexopt-F18/lectures/modern-sgd.pdf
---

[&larr; All lectures]({{ '/convex-optimization/' | relative_url }}) · [Video](https://www.youtube.com/watch?v=WuDgJbfGaMc) (~76 min) · [Slides](https://www.stat.cmu.edu/~ryantibs/convexopt-F18/lectures/modern-sgd.pdf)

### 24.1 Overview and Frank–Wolfe recap (2:50–5:30)

The slides were prepared with **Sashank Reddi** (a former TA for the course, now a researcher at Google), whose research covers both variance reduction and adaptive stochastic methods. This lecture is a snapshot of what people currently care about in stochastic optimization, with most of the time on **variance reduction**, where the story for convex problems is essentially complete and is regarded as a celebrated recent achievement.

**Recap of Frank–Wolfe:** minimize a local linear approximation over the constraint set, $$s\in\arg\min_{s\in C}\nabla f(x^{(k-1)})^Ts$$, then move partway toward it, $$x^{(k)}=(1-\gamma_k)x^{(k-1)}+\gamma_ks$$. It has essentially the same guarantees as projected gradient, needs no projections, and is affine invariant.

---

### 24.2 SGD for finite sums (5:30–12:10)

**Setting:** minimize an average of functions,

$$
\min_x\ f(x)=\frac1n\sum_{i=1}^nf_i(x).
$$

This is the typical form of a loss over $$n$$ data points: for example, regression with $$f_i(\beta)=\frac12(y_i-x_i^T\beta)^2$$, or classification with the logistic loss $$f_i(\beta)=-y_ix_i^T\beta+\log(1+\exp(x_i^T\beta))$$.

- **Full (batch) gradient descent:** $$x^{(k)}=x^{(k-1)}-t_k\cdot\frac1n\sum_{i=1}^n\nabla f_i(x^{(k-1)})$$.
- **Stochastic gradient descent (SGD):** draw $$i_k$$ uniformly from $$\{1,\dots,n\}$$ and set $$x^{(k)}=x^{(k-1)}-t_k\nabla f_{i_k}(x^{(k-1)})$$.

In practice people usually cycle through a random permutation of the data, somewhere between the cyclic and the fully randomized rule. The theory is easiest for the randomized rule (sampling with replacement), which is what we analyze. Under that rule,

$$
\mathbb{E}\big[\nabla f_{i_k}(x)\big]=\frac1n\sum_{i=1}^n\nabla f_i(x)=\nabla f(x),
$$

so SGD follows an **unbiased estimate** of the gradient.

**Mini-batch SGD:** sample a set $$I_k$$ of $$b\ll n$$ indices (with $$b=o(n)$$) and step along $$\frac1b\sum_{i\in I_k}\nabla f_i(x^{(k-1)})$$. This estimate is still unbiased, with variance reduced by a factor of $$1/b$$, but each step costs $$b$$ times as much.

**Costs for logistic regression with $$n$$ points and $$p$$ features:** a full gradient costs $$O(np)$$, a mini-batch step $$O(bp)$$, and an SGD step $$O(p)$$.

---

### 24.3 Experiments and the limits of SGD (12:10–17:30)

On a logistic regression with $$n=10{,}000$$, $$p=20$$, comparing full gradient, SGD, and mini-batches of size 10 and 100:

- **By iteration**, the stochastic methods are not descent methods. They decrease the criterion quickly at first and then **bounce around** near the optimum. Larger mini-batches look better per iteration.
- **By flops** (iteration count times cost per iteration), SGD and the two mini-batch sizes trace out essentially the **same curve**, so mini-batching is a wash, and all of them make good early progress for less work than a single full gradient step.
- **On a log scale of $$f-f^\star$$** (a smaller problem: $$n=100$$, $$p=10$$), full gradient descent converges **linearly**. The logistic loss is strongly convex on its sublevel set, and gradient descent never leaves that set. SGD with fixed steps never converges; with diminishing steps it would converge, but slowly and sublinearly.

---

### 24.4 Convergence rates: where SGD falls short (17:30–25:20)

Rates of $$f(x^{(k)})-f^\star$$ in $$k$$ (for SGD, in expectation):

| assumptions on $$f$$     | gradient descent | SGD              |
| ------------------------ | ---------------- | ---------------- |
| convex (Lipschitz $$f$$) | $$O(1/\sqrt k)$$ | $$O(1/\sqrt k)$$ |
| $$+$$ Lipschitz gradient | $$O(1/k)$$       | $$O(1/\sqrt k)$$ |
| $$+$$ strongly convex    | $$O(c^k)$$       | $$O(1/k)$$       |

For merely convex functions SGD matches gradient descent (both rates come from the subgradient-method analysis), but **it does not improve** with a Lipschitz gradient, and under strong convexity it gets only a **sublinear** $$1/k$$ rate instead of linear.

**Why: step sizes.** Gradient descent's faster rates rely on **fixed** steps ($$t=1/L$$, or $$t=2/(L+m)$$ under strong convexity). Not shrinking the steps lets it keep making large gains late in the run. SGD **must** use diminishing steps, because otherwise the variance of the gradient estimate prevents convergence: near the optimum the true gradient is tiny, and the noise around it dominates. With fixed steps SGD does not converge in general; with diminishing steps it converges, slowly.

**Mini-batches don't fix this.** They reduce the variance by $$1/b$$ but cost $$b$$ times more per step; measured per flop, the rates are **exactly the same**, in theory and in practice. Mini-batches remain popular for other reasons, mainly **communication and memory costs**: it is more efficient to pull a batch of data into memory than one point at a time.

**Was this the end of the road?** A famous paper by **Nemirovski et al. (2009)** proved matching lower bounds: for stochastic strongly convex problems, no method can beat $$O(1/k)$$. But that result is for the general **stochastic** problem $$\min_x\mathbb{E}_\xi[F(x,\xi)]$$, where the worst-case instances need, e.g., a continuous distribution for $$\xi$$. Around 2012–2014 people realized that for **finite sums** (the case $$\xi$$ uniform over $$n$$ points, which is what matters in ML and statistics) the lower bound is too conservative.

**Key takeaway of the lecture:** with **variance reduction**, for convex finite sums, SGD-like methods move from the SGD column to the gradient-descent column of the table.

Outline: variance reduction (well settled), then acceleration and momentum (less understood), then adaptive step sizes (settled for convex problems, unsettled for the nonconvex problems most people care about).

---

### 24.5 SAG: stochastic average gradient (25:20–30:45)

**SAG** (Schmidt, Le Roux & Bach, 2013) was a breakthrough, and variance reduction dominated the NIPS optimization workshop that year. (That workshop is a good place to watch for trends in ML optimization.)

**Algorithm.** Maintain a table of gradients $$g_1,\dots,g_n$$, where $$g_i$$ is the most recently computed gradient of $$f_i$$.

- **Initialize:** $$g_i^{(0)}=\nabla f_i(x^{(0)})$$ for all $$i$$ (other initializations, such as zero, also have theory).
- **Repeat:** pick $$i_k$$ uniformly at random and set $$g_{i_k}^{(k)}=\nabla f_{i_k}(x^{(k-1)})$$, leaving all other entries unchanged. Then update

$$
x^{(k)}=x^{(k-1)}-t_k\cdot\frac1n\sum_{i=1}^ng_i^{(k)}.
$$

This interpolates between SGD (using only $$g_{i_k}$$) and full gradient descent (if every $$g_i$$ were current). We use the freshest gradient for $$f_{i_k}$$ and stale ones for the rest; if a point was visited not too long ago, its stored gradient is close to $$\nabla f_i(x^{(k-1)})$$.

- Its roots go back to the **incremental aggregated gradient** method of Blatt, Hero and Gauchman (2007).
- The SAG gradient estimate is **biased**, but it has much lower variance because it averages $$n$$ terms.
- **Cost per step is the same as SGD** (more memory, same computation), because the average can be updated incrementally:

$$
\frac1n\sum_{i=1}^ng_i^{(k)}=\frac1n\sum_{i=1}^ng_i^{(k-1)}-\frac1ng_{i_k}^{(k-1)}+\frac1ng_{i_k}^{(k)},
$$

an $$O(p)$$ update.

---

### 24.6 SAG convergence theory and an experiment (30:45–41:40)

**Setting:** each $$\nabla f_i$$ is $$L$$-Lipschitz; let $$\bar x^{(k)}=\frac1k\sum_{\ell=0}^{k-1}x^{(\ell)}$$ be the average iterate. (Because the method is not a descent method, it is common to analyze the average or the best iterate.)

**Theorem (Schmidt, Le Roux & Bach).** With fixed step $$t=1/(16L)$$ and the gradient table initialized at centered gradients $$g_i^{(0)}=\nabla f_i(x^{(0)})-\nabla f(x^{(0)})$$,

$$
\mathbb{E}\big[f(\bar x^{(k)})\big]-f^\star\leq\frac{48n}{k}\big(f(x^{(0)})-f^\star\big)+\frac{128L}{k}\Vert x^{(0)}-x^\star\Vert_2^2,
$$

where the expectation is over the random indices.

- **Fixed step sizes are allowed again**, a huge change from SGD; the step is $$1/(16L)$$ rather than gradient descent's $$1/L$$.
- The same result holds for the best iterate so far, and there are bounds for other initializations (zero initialization gives a slightly worse bound).
- **Rate $$O(1/k)$$**, matching gradient descent, versus $$O(1/\sqrt k)$$ for SGD. The constants are worse: 128 instead of gradient descent's $$1/2$$, and an extra term that grows with $$n$$. Follow-up work reduces this with better initializations.

**Theorem (strongly convex case).** If additionally $$f$$ is $$m$$-strongly convex, the same step size gives

$$
\mathbb{E}\big[f(x^{(k)})\big]-f^\star\leq\Big(1-\min\Big\{\frac{m}{16L},\frac{1}{8n}\Big\}\Big)^k\Big(\frac32\big(f(x^{(0)})-f^\star\big)+\frac{4L}{n}\Vert x^{(0)}-x^\star\Vert_2^2\Big).
$$

This is a **linear rate**, versus $$O(1/k)$$ for SGD, and the contraction factor depends on $$m/L$$ the way gradient descent's does, so SAG is **adaptive to strong convexity**: the same algorithm and steps speed up automatically. (Here the bound is on the last iterate: after enough iterations it behaves like a descent method.)

**The proofs are hard.** They look nothing like the gradient-descent or SGD proofs. The long journal version uses a Lyapunov function and needs a **computer-aided** verification that certain polynomials are nonnegative. Tibshirani attributes the difficulty to SAG's **bias**.

**Experiment** ($$n=10{,}000$$, $$p=20$$, 30 random instances): SGD's curves are highly variable, while SAG's look almost deterministic and go much lower, at the same cost per iteration. Caveats from running it:

- It didn't work well out of the box. What worked: one plain SGD pass over the data first (costing $$O(np)$$), then start both methods from that point, with SAG's table initialized at the gradients from that pass. Zero or centered initializations did no better than SGD.
- Step-size tuning was tricky; he used about the largest step that didn't diverge.
- Mark Schmidt noted that SAG's advantage over SGD is biggest for **ill-conditioned** problems. The iid Gaussian design here is well conditioned, yet the gap is still large.
- _Q: why does SAG look non-monotone early?_ Probably the steps were larger than the theory's $$1/(16L)$$. His practical advice: use SAGA instead, which is much easier to use.

---

### 24.7 SAGA (41:40–45:10)

**SAGA** (Defazio, Bach & Lacoste-Julien, 2014), a follow-up to SAG. Tibshirani isn't sure what the "A" stands for. It uses the same gradient table and the same initialization; the only change is that the new and old gradients are **not divided by $$n$$**:

$$
x^{(k)}=x^{(k-1)}-t_k\Big(g_{i_k}^{(k)}-g_{i_k}^{(k-1)}+\frac1n\sum_{i=1}^ng_i^{(k-1)}\Big).
$$

This makes a big difference:

- **Higher variance:** unscaled random terms are added and subtracted.
- **Unbiased:** surprisingly, this is a genuine unbiased estimate of $$\nabla f(x^{(k-1)})$$.
- The analysis becomes much simpler, and in Tibshirani's experience the method works better in practice. He jokes that the names should have been swapped, since the later paper is the short, simple one.

---

### 24.8 The control-variate view of SAG vs. SAGA (45:10–50:40)

To estimate $$\mathbb{E}[X]$$, take another random variable $$Y$$ correlated with $$X$$ whose mean $$\mathbb{E}[Y]$$ we know, and consider the family

$$
\theta_\alpha=\alpha\big(X-Y\big)+\mathbb{E}[Y],\qquad \alpha\in[0,1].
$$

**First moment:**

$$
\mathbb{E}[\theta_\alpha]=\alpha\,\mathbb{E}[X]+(1-\alpha)\,\mathbb{E}[Y],
$$

which is unbiased for $$\alpha=1$$; for $$\alpha<1$$ it is biased unless $$\mathbb{E}[Y]=\mathbb{E}[X]$$.

**Variance:**

$$
\operatorname{Var}(\theta_\alpha)=\alpha^2\big(\operatorname{Var}(X)+\operatorname{Var}(Y)-2\operatorname{Cov}(X,Y)\big),
$$

which can be far below $$\operatorname{Var}(X)$$ when $$X$$ and $$Y$$ are highly correlated.

**Mapping to our methods:** $$X=\nabla f_{i_k}(x^{(k-1)})$$, whose mean is the full gradient we want; $$Y=g_{i_k}^{(k-1)}$$, the stored gradient; and $$\mathbb{E}[Y]=\frac1n\sum_ig_i^{(k-1)}$$, the table average.

- **SAGA uses $$\alpha=1$$:** unbiased, at the cost of higher variance.
- **SAG uses $$\alpha=1/n$$:** biased, but with variance reduced by a factor of $$1/n^2$$.

The two methods sit at opposite ends of this tradeoff. SAGA has essentially **the same convergence guarantees as SAG** (fixed steps, $$O(1/k)$$, linear under strong convexity), with **elementary proofs** that would fit in a homework. It also extends to **composite problems** $$\frac1n\sum_if_i(x)+h(x)$$ by applying the prox of $$h$$ after the step, just as proximal SGD does. That makes it usable for regularized likelihoods.

_Q: what about $$\alpha>1$$?_ You'd lose unbiasedness and inflate the variance, possibly above SGD's, so it is probably a bad idea.

**Experiment:** on the same 30 logistic regressions (same warm start), SAGA is visibly stochastic, unlike SAG, but converges about as fast as SAG, and both are far better than SGD. Its step sizes were easy to choose: anything near $$1/L$$ worked.

{% include figure.liquid loading="eager" path="assets/img/convex-optimization/lecture-24/sgd-sag-saga.svg" class="img-fluid rounded" zoomable=true %}

<div class="caption">A rerun on a logistic regression with n = 2000, warm-started from one SGD pass: with the same per-step cost, SAG and SAGA converge linearly while SGD (fixed or diminishing steps) stalls near 10⁻².</div>

---

### 24.9 Other variance-reduction methods and optimality (55:00–59:30)

Many other variance-reduction methods appeared around 2013–2014: SDCA, SVRG, S2GD, MISO, Finito, and more. Some come from quite different directions. Tibshirani's view: SAGA "pretty much wraps it up" (simple, unbiased, proximal, full guarantees), and the SAGA and SVRG papers both review this literature well.

**Optimality (new since he last taught this in 2014).** A paper that claimed a gap between the upper bounds and the lower bounds was found to contain bugs. The story is now complete: for strongly convex finite sums, the number of iterations to reach $$\epsilon$$-suboptimality is

$$
\text{upper bound (SAG/SAGA):}\ O\Big(\big(n+\tfrac{L}{m}\big)\log\tfrac1\epsilon\Big),\qquad\text{lower bound:}\ \Omega\Big(\big(n+\sqrt{n\tfrac{L}{m}}\big)\log\tfrac1\epsilon\Big),
$$

and **accelerated** variance-reduced methods (applying Nesterov-type acceleration) attain the lower bound. This is the finite-sum analogue of accelerated gradient descent being optimal among deterministic first-order methods.

**Beyond finite sums:**

- For the general **stochastic** problem $$\min_x\mathbb{E}_\xi[F(x,\xi)]$$, which is heavily studied in operations research, SGD's rates **cannot be improved** (Nemirovski et al.'s lower bounds apply), so variance reduction offers nothing there in principle.
- For **nonconvex** problems things are murky. Tibshirani's editorial: many people in nonconvex stochastic optimization view variance reduction as possibly the wrong idea, because variance can _help_ escape saddle points and poor local minima.

---

### 24.10 Momentum: heavy ball vs. Nesterov (59:30–1:04:50)

In nonconvex practice, acceleration shows up mainly as **momentum**. **Polyak's heavy-ball method** predates Nesterov's acceleration by nearly two decades:

$$
x^{(k)}=x^{(k-1)}-t_k\nabla f_{i_k}(x^{(k-1)})+\alpha\big(x^{(k-1)}-x^{(k-2)}\big),
$$

with a fixed momentum constant $$\alpha$$ that pushes us further in the direction we were already moving. Nesterov's method for strongly convex functions looks very similar, but evaluates the gradient at the extrapolated point (a "gradient correction").

On a convex quadratic, the two start out similar. After the early "Nesterov ripples," Nesterov becomes a descent method (typical in the strongly convex case), while heavy ball keeps bouncing around. Momentum works very well in practice but can be **fragile**, especially when the noise can't be damped, and understanding when and why it works for nonconvex problems is very active research.

{% include figure.liquid loading="eager" path="assets/img/convex-optimization/lecture-24/heavy-ball-vs-nesterov.svg" class="img-fluid rounded" zoomable=true %}

<div class="caption">On a quadratic with condition number 100, Nesterov's method with its prescribed momentum descends steadily, while heavy ball with too much momentum (α = 0.95) oscillates and converges slowly; a well-tuned heavy ball does well on quadratics, but its sensitivity to α is the fragility mentioned in lecture.</div>

---

### 24.11 Adaptive step sizes: AdaGrad (1:04:50–1:16:00)

**Motivating example:** sentiment classification of movie reviews with logistic regression. $$y_i=\pm1$$ says whether the review is positive, and $$x_{ij}$$ counts occurrences of word $$j$$ in review $$i$$. For instance: "a piece of subtle art, maybe a masterpiece, ... a special story about the ambiguity of existence." Words fall into three groups:

- **common and uninformative** ("a", "the", "about");
- **rare and uninformative** ("ambiguity", "existence");
- **rare and informative** ("masterpiece", "special", "subtle", "art"), which are the words we want the classifier to pick up.

**Why SGD struggles.** The per-example gradient is

$$
\nabla f_i(\beta)=\Big(-y_i+\frac{1}{1+\exp(-x_i^T\beta)}\Big)x_i,
$$

so its $$j$$-th component is **zero whenever $$x_{ij}=0$$**. For a rare word, most SGD steps don't move $$\beta_j$$ at all. SGD also uses the same step for every coordinate, and by the time it finally meets a rare informative word, the diminishing step size is tiny, so it learns large coefficients for rare features **very slowly**.

**AdaGrad** (Duchi, Hazan & Singer, 2010/2011), the first adaptive method with solid theory: with $$g^{(k)}=\nabla f_{i_k}(x^{(k-1)})$$, take a **per-coordinate** step

$$
x_j^{(k)}=x_j^{(k-1)}-\frac{\alpha}{\sqrt{\sum_{\ell=1}^k\big(g_j^{(\ell)}\big)^2}}\,g_j^{(k)},\qquad j=1,\dots,p,
$$

with a fixed constant $$\alpha$$ (not sent to zero). A coordinate's learning rate shrinks only as **its own** gradients accumulate, so rare features keep large steps. (_Q: can the denominator be zero?_ One can initialize the accumulators, e.g. with the initial gradient, so they are nonzero; in practice a small constant is added.)

- It can give **huge** improvements over SGD on sparse problems; it was a big boost for NLP when it appeared.
- It is not a universal winner: it can do worse than SGD.
- Newer variants such as **RMSProp, Adam** and Nadam use the same idea of adaptive step sizes and are the standard tools for training deep nets.

{% include figure.liquid loading="eager" path="assets/img/convex-optimization/lecture-24/adagrad-rare-features.svg" class="img-fluid rounded" zoomable=true %}

<div class="caption">Logistic regression where 20 informative features appear in only 2% of examples: with each method's best step constant from a small grid, AdaGrad's per-coordinate steps reach a criterion several times lower than SGD with a 1/√k step.</div>

**Where AdaGrad comes from.** Compare gradient descent, $$x-t\nabla f(x)$$, with a quasi-Newton step $$x-tH^{-1}\nabla f(x)$$. AdaGrad approximates the Hessian by the **sum of outer products of past gradients**, $$\sum_\ell g^{(\ell)}(g^{(\ell)})^T$$, and for computational convenience uses only the **square root of its diagonal**. The diagonal entries are exactly the sums of squared past gradients in each coordinate. Part of the motivation comes from mirror descent (next lecture), and there is also a statistical, likelihood-based reason to expect this to approximate the Hessian. The AdaGrad paper also analyzes the full-matrix version, which costs more.

**Theory sketch.** For convex problems, the SGD and subgradient bound is about $$RG/\sqrt k$$, where $$R$$ is the initial distance to a solution. On a bounded domain in $$p$$ dimensions, $$R$$ may scale like $$\sqrt p$$, giving about $$\sqrt{p/k}$$. On sparse problems AdaGrad improves the dimension dependence to roughly $$\log p$$ (perhaps $$\sqrt{\log p}$$; Tibshirani wasn't sure), by adapting to the problem's geometry. In the worst, non-sparse case its bound can be worse than SGD's.

---

### 24.12 Lecture 24 takeaways

- For finite sums, SGD uses an unbiased gradient estimate at $$O(p)$$ cost, but it needs **diminishing steps** to control variance. That caps it at $$O(1/\sqrt k)$$ (smooth) or $$O(1/k)$$ (strongly convex), and mini-batches don't change the rates per flop.
- The Nemirovski et al. lower bounds apply to general stochastic problems, **not to finite sums**.
- **Variance reduction** (SAG, SAGA, SVRG, ...) stores past gradients and allows **fixed steps**, recovering gradient descent's rates: $$O(1/k)$$, and **linear under strong convexity**, at SGD's cost per step.
- SAG is biased (control-variate weight $$\alpha=1/n$$) with very hard proofs; SAGA is unbiased ($$\alpha=1$$), simpler, proximal-friendly, and easier to tune. **Accelerated** variance reduction is provably optimal for finite sums.
- **Momentum** (heavy ball, Nesterov) is popular for nonconvex problems but can be fragile.
- **Adaptive step sizes** (AdaGrad, and descendants like Adam) scale each coordinate by its accumulated squared gradients, which helps a lot with sparse features.

**Coming next (Lecture 25):** mirror descent (guest lecture by Aditya Ramdas).
