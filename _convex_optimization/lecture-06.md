---
layout: page
title: "Lecture 6: Subgradients"
description: "Anatomy of convergence proofs, a note on saddle points and gradient boosting, then subgradients: definition, examples, subdifferentials, normal cones, subgradient calculus, subgradient optimality, and lasso / soft-thresholding examples."
lecture: 6
video: https://www.youtube.com/watch?v=M2ZquPYN_Lo
slides: https://www.stat.cmu.edu/~ryantibs/convexopt-F18/lectures/subgrad.pdf
---

[&larr; All lectures]({{ '/convex-optimization/' | relative_url }}) · [Video](https://www.youtube.com/watch?v=M2ZquPYN_Lo) (~73 min) · [Slides](https://www.stat.cmu.edu/~ryantibs/convexopt-F18/lectures/subgrad.pdf)

### 6.1 How convergence proofs are structured (0:00–9:00)

Recall the canonical result: for $$f$$ convex with $$L$$-Lipschitz gradient and $$t\le 1/L$$, gradient descent achieves $$f(x^{(k)})-f^\star=O(1/k)$$, i.e. $$O(1/\epsilon)$$ iterations. Almost every rate proof in the course has the same three steps:

1. **Quadratic bounds.** Use assumptions to bound $$f(y)$$ around the current iterate $$x$$:
   - Lipschitz gradient gives an **upper bound** $$f(y)\le f(x)+\nabla f(x)^T(y-x)+\frac L2\Vert y-x\Vert_2^2$$;
   - strong convexity gives a **lower bound** $$f(y)\ge f(x)+\nabla f(x)^T(y-x)+\frac m2\Vert y-x\Vert_2^2$$.
2. **Sufficient descent** for one step. E.g. plugging in $$y=x^+=x-t\nabla f(x)$$ with $$t\le1/L$$ (so $$1-Lt/2\ge\frac12$$) gives $$f(x^+)\le f(x)-\frac t2\Vert\nabla f(x)\Vert_2^2$$. With strong convexity, the lower bound brings a quadratic term in the iterates into play, and one typically gets a **contraction of distances**, e.g. $$\Vert x^+-x^\star\Vert_2^2\le c\,\Vert x-x^\star\Vert_2^2$$.
3. **Iterate / recurse** the one-step property over all iterations to get a global statement. A contraction in distances yields a **linear** rate; a decrease of the "$$f(x)$$ minus something" type yields a **sublinear** rate.

The same template covers proximal gradient and even Newton's method. The nonconvex proof from last time was a small detour: it rearranged step 2 into a bound on $$\Vert\nabla f\Vert_2^2$$ and then summed.

---

### 6.2 Aside: which stationary points does gradient descent find? (9:00–11:20)

The $$O(1/\epsilon^2)$$ nonconvex result only guarantees a **stationary point**, which could be a local minimum, a **saddle point**, or a local maximum, so on its face it's weak. But a recent result (paraphrased): for sufficiently smooth (twice differentiable) $$f$$ and suitable step sizes, the set of initializations from which gradient descent converges to a saddle point or local max has **Lebesgue measure zero**. With random initialization you'd have to be extremely unlucky. Near a saddle there is a direction of negative curvature, and gradient descent "blows through" it. So in practice the stationary points found are typically **local minima**.

---

### 6.3 Aside: gradient boosting in two sentences (11:20–15:35)

Gradient boosting is gradient descent on a smooth loss (classification or regression) where the **gradient is replaced by the closest approximation from a weak learner**, typically a tree. Optimizing directly over "linear combinations of all depth-5 trees" is hopeless to parameterize. Instead:

1. compute the gradient, the fastest-descent direction if predictions were unconstrained;
2. fit a tree whose predictions align with that vector;
3. add the tree (times a step) to the ensemble, and repeat.

The final predictor is a linear combination of trees. Sometimes called _functional gradient descent_; it wins a large fraction of Kaggle competitions. (The rest of the slides were skipped.)

---

### 6.4 Definition of a subgradient (15:35–22:00)

Subgradients are a brief mathematical pause in the algorithms unit. We need them for the subgradient method and proximal gradient.

**Motivation.** A differentiable $$f$$ is convex iff $$f(y)\ge f(x)+\nabla f(x)^T(y-x)$$ for all $$x,y$$: the tangent plane is a global underestimator.

**Definition.** A **subgradient** of a convex $$f$$ at $$x$$ is any $$g\in\mathbb{R}^n$$ such that

$$
f(y)\ \ge\ f(x)+g^T(y-x)\quad\text{for all } y.
$$

The affine function $$y\mapsto f(x)+g^T(y-x)$$ is a global underestimator touching $$f$$ at $$x$$.

- If $$f$$ is differentiable at $$x$$, then $$g=\nabla f(x)$$ is the **unique** subgradient.
- If not, there can be **many** subgradients.
- **Existence:** a subgradient always exists for convex $$f$$ at points in the (relative) interior of $$\operatorname{dom}(f)$$, i.e. away from where $$f$$ is infinite. _Proof:_ the supporting hyperplane theorem applied to the epigraph.
- The same definition makes sense for **nonconvex** $$f$$, but subgradients **need not exist**. _Example_ (from the class): $$f(x)=x^3$$ is smooth with $$f'(0)=0$$, yet no line through $$(0,0)$$ lies below it globally. (Concave functions are another example: they admit global overestimators, not underestimators.)

---

### 6.5 Examples (22:00–31:55)

**Absolute value** $$f(x)=\lvert x\rvert$$:

- $$x>0$$: $$g=1$$. $$x<0$$: $$g=-1$$. The only line below $$f$$ through $$(x,\lvert x\rvert)$$ is $$f$$'s own linear piece.
- $$x=0$$: any slope in $$[-1,1]$$ gives a line through the origin below $$\lvert x\rvert$$, so $$g\in[-1,1]$$.

**Euclidean norm** $$f(x)=\Vert x\Vert_2$$:

- $$x\ne0$$: differentiable, $$g=\nabla f(x)=x/\Vert x\Vert_2$$ (differentiate $$\sqrt{\sum_ix_i^2}$$ in $$x_i$$).
- $$x=0$$: not differentiable (the formula blows up). The definition requires $$\Vert y\Vert_2\ge g^Ty$$ for all $$y$$, which by **Cauchy–Schwarz** holds iff $$\Vert g\Vert_2\le1$$. So $$g$$ is any element of the unit $$\ell_2$$ ball $$\{z:\Vert z\Vert_2\le1\}$$.

**$$\ell_1$$ norm** $$f(x)=\Vert x\Vert_1=\sum_i\lvert x_i\rvert$$: nondifferentiable along every coordinate axis. Componentwise,

$$
g_i\in\begin{cases}\{\operatorname{sign}(x_i)\} & x_i\ne 0\\ [-1,1] & x_i=0\end{cases}
$$

**Max of two differentiable convex functions** $$f=\max\{f_1,f_2\}$$ (convex, but possibly kinked where they cross):

- $$f_1(x)>f_2(x)$$: near $$x$$, $$f=f_1$$, so $$g=\nabla f_1(x)$$ uniquely.
- $$f_2(x)>f_1(x)$$: $$g=\nabla f_2(x)$$ uniquely.
- $$f_1(x)=f_2(x)$$: any point on the **segment** between $$\nabla f_1(x)$$ and $$\nabla f_2(x)$$, i.e. $$g=\theta\nabla f_1(x)+(1-\theta)\nabla f_2(x)$$, $$\theta\in[0,1]$$ (provable from the definition; a special case of the general max rule).

{% include figure.liquid loading="eager" path="assets/img/convex-optimization/lecture-06/subgradients.svg" class="img-fluid rounded" zoomable=true %}

<div class="caption">Left: at the kink of |x| every line through the origin with slope in [−1, 1] stays below the function. Right: where two smooth convex functions cross, the subgradients of their maximum are all slopes between the two gradients.</div>

_Q: does the neighborhood argument need continuity?_ Yes, implicitly. Convex functions are **continuous on the relative interior of their domain** (intuitive, not trivial to prove): you can't put a jump inside the domain without breaking convexity.

---

### 6.6 The subdifferential (31:55–34:05)

The **subdifferential** $$\partial f(x)$$ is the set of all subgradients of $$f$$ at $$x$$.

- Nonempty for convex $$f$$ on the relative interior of the domain.
- **Always closed and convex**, even for nonconvex $$f$$ (where it may be empty, which is trivially closed and convex). Convex combinations of subgradients are subgradients.
- If $$f$$ is convex and differentiable at $$x$$: $$\partial f(x)=\{\nabla f(x)\}$$.
- Conversely, if $$f$$ is convex and $$\partial f(x)=\{g\}$$ is a single point, then $$f$$ is differentiable at $$x$$ with $$\nabla f(x)=g$$. This gives a slick way to **prove smoothness**: show the subgradient is unique.

---

### 6.7 Connection to convex geometry: the normal cone (34:05–41:00)

For a convex set $$C$$, consider the indicator $$I_C$$ (0 on $$C$$, $$\infty$$ off it). For $$x\in C$$:

$$
\partial I_C(x)=\mathcal{N}_C(x)=\{g:\ g^Tx\ge g^Ty\ \text{for all } y\in C\}.
$$

_Proof._ $$g\in\partial I_C(x)$$ iff $$I_C(y)\ge I_C(x)+g^T(y-x)=g^T(y-x)$$ for all $$y$$ (since $$I_C(x)=0$$).

- If $$y\in C$$: the condition is $$0\ge g^T(y-x)$$, i.e. $$g^Tx\ge g^Ty$$.
- If $$y\notin C$$: the left side is $$\infty$$, so it holds vacuously.

So $$g$$ is a subgradient iff $$g^Tx\ge g^Ty$$ for all $$y\in C$$: the normal cone. ∎

**Picture** (cones drawn translated to the boundary point for intuition; really they emanate from 0):

- At a point where the boundary is **smooth**, the normal cone is the ray **orthogonal to the boundary**, pointing out.
- At a **corner**, it's a proper 2D cone between the outward normals of the adjacent edges.
- At an **interior point**, it is just $$\{0\}$$: for any $$g\ne0$$, a nearby point of $$C$$ (in a ball around $$x$$) is better aligned with $$g$$.

{% include figure.liquid loading="eager" path="assets/img/convex-optimization/lecture-06/normal-cone.svg" class="img-fluid rounded" zoomable=true %}

<div class="caption">Normal cones of a polygon: a ray orthogonal to the boundary on a smooth edge, a two-dimensional cone at a corner, and only the zero vector at an interior point.</div>

---

### 6.8 Subgradient calculus (41:00–54:00)

For convex functions:

- **Scaling:** $$\partial(af)=a\cdot\partial f$$ for $$a>0$$ (negative $$a$$ would make the function concave).
- **Addition:** $$\partial(f_1+f_2)=\partial f_1+\partial f_2$$ (Minkowski sum). Convexity of each term matters: two nonconvex functions can sum to a convex one even though each has an empty subdifferential.
- **Affine composition:** if $$g(x)=f(Ax+b)$$, then

$$
\partial g(x)=A^T\partial f(Ax+b),
$$

the chain rule for subgradients. _Q: general compositions?_ With the usual conditions making the composition convex (e.g. outer convex and monotone) and staying in the interior of domains, it's what you'd expect from the chain rule.

- **Finite pointwise maximum:** if $$f(x)=\max_{i=1,\dots,m}f_i(x)$$, then

$$
\partial f(x)=\operatorname{conv}\Big(\bigcup_{i:\ f_i(x)=f(x)}\partial f_i(x)\Big).
$$

Find the **active** functions (those achieving the max), take all their subgradients, then the convex hull (it must be convex anyway). With two differentiable active functions, this is exactly the segment between their gradients from §6.5.

- **General pointwise maximum** over an arbitrary index set, $$f(x)=\max_{s\in S}f_s(x)$$:

$$
\partial f(x)\ \supseteq\ \operatorname{cl}\Big\{\operatorname{conv}\Big(\bigcup_{s:\ f_s(x)=f(x)}\partial f_s(x)\Big)\Big\}.
$$

The closure is needed for infinite unions. In general these are valid subgradients but not necessarily all of them. Equality holds under conditions, e.g. $$S$$ compact and $$f_s$$ continuous in $$s$$. For an algorithm we usually just need **one** subgradient, so the inclusion suffices.

**Important case: norms via dual representation.** For $$p\ge1$$ and $$q$$ with $$1/p+1/q=1$$,

$$
\Vert x\Vert_p=\max_{\Vert z\Vert_q\le 1}z^Tx.
$$

(For intuition try $$p=1,q=\infty$$ or $$p=q=2$$.) This is a max of linear functions $$f_z(x)=z^Tx$$ over a compact set, so equality holds and

$$
\partial\Vert x\Vert_p=\arg\max_{\Vert z\Vert_q\le1}z^Tx.
$$

---

### 6.9 Why subgradients matter (54:00–55:30)

1. **Optimality conditions**: characterize solutions (this lecture), and later the KKT conditions.
2. **Algorithms**: if you can compute **one** subgradient, you can minimize the function with the **subgradient method** (next lecture). It may be slow, but it is the "biggest hammer," the most general way to minimize a convex function.

---

### 6.10 Subgradient optimality condition (55:30–1:02:40)

> **Theorem.** For **any** function $$f$$ (convex or not),
>
> $$f(x^\star)=\min_xf(x)\iff 0\in\partial f(x^\star).$$

_Proof (one line)._ $$g=0$$ is a subgradient at $$x^\star$$ iff $$f(y)\ge f(x^\star)+0^T(y-x^\star)=f(x^\star)$$ for all $$y$$. ∎ "It looks like sleight of hand," but checking $$0\in\partial f$$ is tractable for convex $$f$$ via the calculus. For differentiable convex $$f$$ it reduces to $$\nabla f(x^\star)=0$$.

**Derivation of first-order optimality.** For $$\min f(x)$$ s.t. $$x\in C$$ with $$f$$ convex and differentiable and $$C$$ convex:

**Step 1.** Rewrite it as the unconstrained problem $$\min_x f(x)+I_C(x)$$.

**Step 2.** Apply subgradient optimality and the sum rule:

$$
0\in\partial\big(f+I_C\big)(x)=\{\nabla f(x)\}+\mathcal{N}_C(x)\iff -\nabla f(x)\in\mathcal{N}_C(x).
$$

**Step 3.** By the definition of the normal cone, $$-\nabla f(x)^Tx\ge-\nabla f(x)^Ty$$ for all $$y\in C$$, i.e.

$$
\nabla f(x)^T(y-x)\ge0\quad\text{for all } y\in C.
$$

This recovers the first-order condition from Lecture 3. Dropping differentiability, $$0\in\partial f(x)+\mathcal{N}_C(x)$$ is a **fully general** optimality condition for convex problems (any convex problem is "convex $$f$$ over convex $$C$$"). It isn't the end of the story because normal cones are hard to work with directly. The **KKT conditions** are an equivalent but more usable reformulation.

---

### 6.11 Example: lasso optimality conditions (1:02:40–1:07:10)

Penalized lasso:

$$
\min_\beta\ \frac12\Vert y-X\beta\Vert_2^2+\lambda\Vert\beta\Vert_1,\qquad\lambda\ge0.
$$

The first term is differentiable with gradient $$-X^T(y-X\beta)$$. Using the scaling and sum rules and the $$\ell_1$$ subdifferential, subgradient optimality reads

$$
X^T(y-X\beta)=\lambda v,\qquad v_i\in\begin{cases}\{1\}&\beta_i>0\\ \{-1\}&\beta_i<0\\ [-1,1]&\beta_i=0\end{cases}
$$

Componentwise, with $$X_i$$ the $$i$$th column:

$$
\begin{cases}X_i^T(y-X\beta)=\lambda\operatorname{sign}(\beta_i) & \beta_i\ne0\\ \lvert X_i^T(y-X\beta)\rvert\le\lambda & \beta_i=0\end{cases}
$$

**Interpretation:** active variables have correlation with the residual exactly $$\pm\lambda$$, and excluded variables have correlation at most $$\lambda$$ in absolute value. Uses:

- **No closed form**, but a way to **check** a proposed solution.
- A route to **support recovery** theory (Lecture 1).
- **Screening rules:** if you can certify $$\lvert X_i^T(y-X\hat\beta)\rvert<\lambda$$ at the solution, then $$\hat\beta_i=0$$, so variables can be discarded **before** solving.

---

### 6.12 Example: soft-thresholding (1:07:10–1:12:00)

Lasso with $$X=I$$:

$$
\min_\beta\ \frac12\Vert y-\beta\Vert_2^2+\lambda\Vert\beta\Vert_1.
$$

**Claim:** the solution is $$\hat\beta=S_\lambda(y)$$, the **soft-thresholding** operator, applied componentwise:

$$
[S_\lambda(y)]_i=\begin{cases}y_i-\lambda & y_i>\lambda\\ 0 & -\lambda\le y_i\le\lambda\\ y_i+\lambda & y_i<-\lambda\end{cases}
$$

Entries with $$\lvert y_i\rvert\le\lambda$$ are set to zero; the others are moved toward zero by $$\lambda$$.

{% include figure.liquid loading="eager" path="assets/img/convex-optimization/lecture-06/soft-threshold.svg" class="img-fluid rounded" zoomable=true %}

<div class="caption">The soft-thresholding operator: inputs with magnitude at most λ are set exactly to zero (sparsity), and larger inputs are shrunk toward zero by λ.</div>

**Proof via subgradient optimality.** With $$X=I$$ the conditions **decouple** across coordinates:

$$
y_i-\beta_i=\lambda\operatorname{sign}(\beta_i)\ \text{if }\beta_i\ne0,\qquad\lvert y_i-\beta_i\rvert\le\lambda\ \text{if }\beta_i=0.
$$

Check $$\beta_i=[S_\lambda(y)]_i$$ case by case:

- $$y_i>\lambda$$: $$\beta_i=y_i-\lambda>0$$, and $$y_i-\beta_i=\lambda=\lambda\operatorname{sign}(\beta_i)$$. ✓
- $$y_i<-\lambda$$: $$\beta_i=y_i+\lambda<0$$, and $$y_i-\beta_i=-\lambda=\lambda\operatorname{sign}(\beta_i)$$. ✓
- $$\lvert y_i\rvert\le\lambda$$: $$\beta_i=0$$ and $$\lvert y_i-0\rvert\le\lambda$$. ✓

Reversing the argument (casework on $$y_i$$) **derives** soft-thresholding from the conditions.

**Skipped example: distance to a convex set.** For closed convex $$C$$, $$\operatorname{dist}(x,C)=\min_{y\in C}\Vert y-x\Vert_2$$. For $$x\notin C$$ its subdifferential is the single point

$$
\frac{x-P_C(x)}{\Vert x-P_C(x)\Vert_2},
$$

where $$P_C(x)$$ is the projection of $$x$$ onto $$C$$. Since the subgradient is unique, the function is **differentiable** there, which would be hard to prove from first principles. Details on the slides.

---

### 6.13 Lecture 6 takeaways

- Rate proofs: **quadratic bounds, then sufficient descent, then iterate**. Contractions give linear rates; otherwise sublinear.
- Gradient descent on smooth nonconvex functions almost never converges to saddles or local maxima from random starts.
- **Subgradient:** $$f(y)\ge f(x)+g^T(y-x)$$ for all $$y$$. It exists for convex $$f$$ (supporting hyperplane), equals the gradient when differentiable, and may not exist for nonconvex $$f$$ ($$x^3$$).
- Key examples: $$\partial\lvert x\rvert$$ at 0 is $$[-1,1]$$; $$\partial\Vert x\Vert_2$$ at 0 is the unit ball; the $$\ell_1$$ subdifferential is componentwise; the max of functions gives the convex hull of active gradients.
- $$\partial I_C(x)=\mathcal{N}_C(x)$$, the **normal cone**.
- Calculus: scaling, sums, affine composition $$A^T\partial f(Ax+b)$$, max rules; norms via the dual representation $$\partial\Vert x\Vert_p=\arg\max_{\Vert z\Vert_q\le1}z^Tx$$.
- **$$0\in\partial f(x^\star)$$ iff $$x^\star$$ minimizes $$f$$.** It recovers first-order optimality via normal cones, gives the lasso conditions (correlations $$\pm\lambda$$), and soft-thresholding.

**Coming next (Lecture 7):** the subgradient method and its convergence rate.
