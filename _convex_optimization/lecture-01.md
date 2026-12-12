---
layout: page
title: "Lecture 1: Introduction, Why Optimization?"
description: "Logistics, why optimization matters, TV denoising and lasso examples, convex sets, functions and problems, local = global optimality."
lecture: 1
video: https://www.youtube.com/watch?v=Di9f47LAzHQ
slides: https://www.stat.cmu.edu/~ryantibs/convexopt/lectures/intro.pdf
---

[&larr; All lectures]({{ '/convex-optimization/' | relative_url }}) · [Video](https://www.youtube.com/watch?v=Di9f47LAzHQ) (~76 min) · [Slides](https://www.stat.cmu.edu/~ryantibs/convexopt/lectures/intro.pdf)

### 1.1 Course logistics (0:00–12:30)

| Item                     | Details                                                                                                                                                                                                                                      |
| ------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Prerequisites (informal) | Real analysis, calculus, linear algebra (gradients, Hessians, chain rule); programming (Python / MATLAB / R supported); familiarity with core ML/stats problems (SVM, lasso); basic data structures & complexity; comfort with rigorous math |
| Homeworks                | 5 total, ~one every two weeks; typically 3 written (mathematical) questions + 1 programming question                                                                                                                                         |
| Little tests             | 2, replacing midterm/final; 30 true/false & multiple-choice questions; "bread and butter" material, no tricks                                                                                                                                |
| Quizzes                  | Due midnight after each lecture; easy T/F & MC; retries allowed for half credit                                                                                                                                                              |
| Project                  | Groups of 2–3; "do something useful/interesting with optimization"; milestones ~early Oct, ~early Nov, final at semester end                                                                                                                 |
| Scribing                 | Optional (LaTeX template on site); helps in borderline grade cases                                                                                                                                                                           |

Heads-up from Ryan: the class is not easy, but optimization is everywhere in ML/stats, so it's worth it.

---

### 1.2 Optimization is everywhere in ML and statistics (12:40–22:45)

Other courses teach you to **translate an idea into an optimization problem**:

$$\text{Conceptual idea} \;\longrightarrow\; P:\ \min_{x \in D} f(x)$$

_Example:_ "fit the best line through these points" → least squares:
$$\min_\beta \Vert y - X\beta\Vert _2^2$$

**This course focuses on the right-hand side:** how to _solve_ $$P$$, how to _understand_ its solutions, and why that matters.

**Examples of optimization problems (from the class discussion):**

- Max flow / min cut → linear programming
- Maximum likelihood estimation (includes least squares and logistic regression)
- Optimal power flow
- Catenary (physics, Lagrangian mechanics)
- Compressed sensing
- Support vector machines, regularized likelihood, the lasso
- Motion planning (often **nonconvex**, hard)

**Examples of methods that are _not_ (one) optimization problem:**

- **Bootstrap**: a procedure for estimating standard errors; not the optimum of any criterion.
- **Random forests**: an average of greedy trees fit to resamples; not defined by a single criterion.
- **Kernel smoothing**: local weighted averaging; makes sense from first principles.
- **MCMC**: depends on how it's used.
- **Neural nets**: borderline. SGD on a loss is optimization, but tricks like dropout aren't (as currently understood) tied to a clear criterion.
- Note: some nonparametric estimators _are_ optimization problems (smoothing splines, RKHS estimators).

---

### 1.3 Why bother learning optimization if CVX exists? (22:45–28:00)

Tools like **CVX** (disciplined convex programming, Boyd et al.) can solve a huge range of convex problems, and you'll use one in Homework 1. Ryan gives three reasons to still learn the theory:

1. **Different algorithms perform very differently on different problems.** A QP solver based on interior-point methods can be great for some QPs and terrible for others, where coordinate descent might shine. Knowing the algorithms gives you ground rules for picking software.
2. **An optimization view gives deeper statistical understanding.** Much modern theory (e.g., high-dimensional estimators) is built on **optimality conditions**.
3. **Knowing what's easy vs. hard lets you design better problems.** For example, a convex relaxation of a nonconvex problem, or swapping a penalty for one whose structure algorithms can exploit, with a bound relating the two.

Editorial points:

- Optimization moves fast (distributed optimization → nonconvex → …), which means **lots of open problems**, especially at the intersection with ML/stats.
- Even if you want to work on **nonconvex** optimization, you need convex analysis first.

---

### 1.4 Example 1 — Algorithms matter: Total-variation image denoising (28:15–41:30)

**Setup.** An image is unravelled into a vector $$y \in \mathbb{R}^n$$ (one real value per pixel; e.g. a 300×100 image gives $$n = 30{,}000$$). We observe a **blocky (piecewise-constant) image plus noise** (from compression, MRI acquisition, etc.) and want to recover the underlying image.

**The 2D fused lasso / total-variation denoising** (Rudin–Osher–Fatemi, "ROF", 1992):
$$\min_{\theta \in \mathbb{R}^n}\ \frac{1}{2}\sum_{i=1}^n (y_i - \theta_i)^2 \;+\; \lambda \sum_{(i,j) \in E} \lvert \theta_i - \theta_j\rvert $$

- $$\theta_i$$ estimates pixel $$i$$.
- $$E$$ = pairs of pixels that are **horizontally or vertically adjacent**.
- First term: fit the data. Second term: penalize differences between neighbors, which encourages **piecewise-constant (blocky)** solutions.
- $$\lambda \ge 0$$ is a tuning parameter.
- The problem is **convex**.

**Three algorithms, roughly equal cost per iteration (each ~linear in $$n$$):**

| Algorithm                                   | Iterations run | Result                                                                     |
| ------------------------------------------- | -------------- | -------------------------------------------------------------------------- |
| **Specialized ADMM**                        | 20             | Essentially the exact solution, clean blocky image                         |
| **Proximal gradient descent** (on the dual) | 1000           | Not piecewise constant, strange curved regions, criterion far from optimal |
| **Coordinate descent** (on the dual)        | 10,000 cycles  | Nowhere near the solution                                                  |

(Proximal gradient and coordinate descent can't be applied directly to this primal problem, so they were run on the **dual**, a topic covered later.)

**Why the difference? The conclusion is _not_ "ADMM is always best."**

- **ADMM** was fast here because the problem was decomposed so that its **subproblems were highly structured** and cheap to solve.
- **Proximal gradient** was slow because the smooth part of the dual criterion is **poorly conditioned** (very flat near the optimum), and first-order methods suffer from poor conditioning.
- **Coordinate descent** was slow because on the dual the **active set is very large**. Coordinate descent thrives when active sets are small.

Q&A points:

- _"Convex means a single optimum, so why do the answers differ?"_ Convexity does **not** imply a unique solution, but all solutions share the **same optimal criterion value**. The pictures differ because the algorithms were stopped before converging.
- _What if we used a squared penalty $$(\theta_i - \theta_j)^2$$ instead of $$\lvert \theta_i - \theta_j\rvert $$?_ The solution becomes **smooth, never piecewise constant**. The KKT conditions show why: the absolute-value penalty produces exact equalities $$\theta_i = \theta_j$$, and the squared one never does. Compare **ridge vs. lasso** in regression.

---

### 1.5 Example 2 — Statistical insight from optimality: the lasso (42:18–50:45)

**Setup (sparse linear modeling).** We have a response $$y \in \mathbb{R}^n$$ and a feature matrix $$X \in \mathbb{R}^{n \times p}$$ with $$p \gg n$$, and $$y \approx X\beta^*$$.

- Solving $$y = X\beta$$ is **badly underdetermined**, with no unique solution in general.
- But if $$\beta^*$$ is **sparse** (only a few features matter), recovering it becomes possible.

**The lasso:**
$$\min_{\beta \in \mathbb{R}^p}\ \frac{1}{2}\Vert y - X\beta\Vert _2^2 \;+\; \lambda\Vert \beta\Vert _1, \qquad \Vert \beta\Vert _1 = \sum_{i=1}^p \lvert \beta_i\rvert $$

- It can be cast as a **quadratic program** (generic QP solvers work, though better methods exist).
- The $$\ell_1$$ penalty **induces sparsity**: many $$\hat\beta_i = 0$$, and more of them as $$\lambda$$ grows.
- The lasso and SVMs will be recurring examples throughout the course.

**KKT conditions** (they generalize "set the derivative to zero", and work for constrained or nondifferentiable convex problems):

$$
X^T(y - X\beta) = \lambda s, \qquad
s_i \in \begin{cases} \{+1\} & \beta_i > 0 \\ \{-1\} & \beta_i < 0 \\ [-1, 1] & \beta_i = 0 \end{cases}
$$

If you can find a pair $$(\beta, s)$$ satisfying both conditions, then $$\beta$$ is a lasso solution.

**Key result (support recovery).** Under favorable conditions:

- the columns of $$X$$ are not too correlated,
- $$\beta^*$$ has few nonzeros,
- the nonzeros are large enough in magnitude (well separated from 0),

the lasso solution has **exactly the same support as $$\beta^*$$** with high probability, so it finds exactly the relevant features.

**Proof idea, the primal–dual witness method:** plug (a shrunken version of) $$\beta^*$$ into the KKT conditions and show they hold with high probability. Then it _is_ a solution, so it has the right support. This result was only possible through the optimization lens.

---

### 1.6 Jerry Friedman's warning (50:45–53:45)

In 1985 Peter Huber wrote an influential review of **projection pursuit** (essentially a **one-hidden-layer neural net**), a hard nonconvex problem. In his discussion, Jerry Friedman (known for gradient boosting and CART) argued, in paraphrase:

- A good idea that's implemented badly won't work well, and will likely be judged a bad idea.
- As data-analytic algorithms get more complex, this problem gets worse. The best protection is to be as literate as possible in algorithms, numerical methods and software.
- He suspected that good ideas had been discarded because their implementations performed badly.

**Is this less true today, given CVX?** Ryan argues it still largely holds: generic solvers are great, but you still need working knowledge of optimization.

---

### 1.7 The central concept: convexity (53:48–57:00)

- Historically, optimization in operations research focused on **linear programs**, and the dividing line was thought to be **linear vs. nonlinear**.
- But some nonlinear problems turned out to be far harder than others.
- **Modern view:** the right dividing line is **convex vs. nonconvex** (R. T. Rockafellar was central to this).

---

### 1.8 Definitions (57:00–1:03:40)

**Convex set.** $$C \subseteq \mathbb{R}^n$$ is convex if
$$x, y \in C \;\Longrightarrow\; tx + (1-t)y \in C \quad \text{for all } 0 \le t \le 1.$$
The whole line segment between any two points stays in the set.

- _Example:_ a polyhedron is convex.
- _Non-example:_ a kidney/crescent-shaped set, where some segments leave the set.
- Convex sets are in some sense **more fundamental** than convex functions: all key properties of convex functions derive from properties of convex sets.

**Domain of a function.** $$\operatorname{dom}(f) = \{x : f(x) \text{ is defined and finite}\}$$.
_Example:_ $$f(x) = \log x$$ has $$\operatorname{dom}(f) = \mathbb{R}_{++} = \{x : x > 0\}$$. (Notation: $$\mathbb{R}_+ = \{x \ge 0\}$$, $$\mathbb{R}_{++} = \{x > 0\}$$.)

**Convex function.** $$f: \mathbb{R}^n \to \mathbb{R}$$ is convex if $$\operatorname{dom}(f)$$ is convex **and**
$$f(tx + (1-t)y) \;\le\; t f(x) + (1-t) f(y) \quad \text{for all } 0 \le t \le 1,\ x, y \in \operatorname{dom}(f).$$
Geometrically, the function lies **below the chord** joining $$(x, f(x))$$ and $$(y, f(y))$$.

**Optimization problem (generic form).**

$$
\begin{aligned}
\min_{x \in D}\quad & f(x) \\
\text{subject to}\quad & g_i(x) \le 0,\quad i = 1,\dots,m \\
& h_j(x) = 0,\quad j = 1,\dots,r
\end{aligned}
$$

- $$f$$ is the **criterion** (objective), the $$g_i$$ are **inequality constraint functions**, and the $$h_j$$ are **equality constraint functions**.
- $$D = \operatorname{dom}(f) \cap \bigcap_i \operatorname{dom}(g_i) \cap \bigcap_j \operatorname{dom}(h_j)$$ is the common domain. It's usually left implicit from here on.

**Convex optimization problem:** the generic form above with

- $$f$$ convex,
- each $$g_i$$ convex,
- each $$h_j$$ **affine**: $$h_j(x) = a_j^T x + b_j$$.

---

### 1.9 Key theorem: local minima are global (1:03:40–1:15:10)

**Definitions.**

- $$x$$ is **feasible** if $$x \in D$$, $$g_i(x) \le 0$$ for all $$i$$, and $$h_j(x) = 0$$ for all $$j$$.
- $$x$$ is **locally optimal** if it's feasible and, for some $$\rho > 0$$,
  $$f(x) \le f(y) \quad \text{for all feasible } y \text{ with } \Vert x - y\Vert _2 \le \rho.$$
- $$x$$ is **globally optimal** if $$f(x) \le f(y)$$ for **all** feasible $$y$$.

> **Theorem.** For a convex optimization problem, every locally optimal point is globally optimal.

Nonconvex problems can have strictly separated local minima, where a point looks best within a small ball but the global optimum is elsewhere. This **cannot happen** in convex problems.

**Proof (by contradiction).**
Let $$x$$ be locally optimal with radius $$\rho$$, and suppose some feasible $$z$$ has $$f(z) < f(x)$$. Then $$z$$ must lie _outside_ the $$\rho$$-ball around $$x$$.

For $$t \in [0, 1]$$, define the point on the segment
$$y = tx + (1-t)z.$$

1. **$$y \in D$$.** $$D$$ is an intersection of convex sets, hence convex, and $$x, z \in D$$.
2. **$$y$$ satisfies the inequality constraints.** By convexity of each $$g_i$$:
   $$g_i(y) \le t\,g_i(x) + (1-t)\,g_i(z) \le 0,$$
   since $$g_i(x) \le 0$$ and $$g_i(z) \le 0$$.
3. **$$y$$ satisfies the equality constraints.** Each $$h_j$$ is affine:
   $$h_j(y) = t\,h_j(x) + (1-t)\,h_j(z) = 0$$ (left as an exercise in the lecture).

   So **$$y$$ is feasible** for every $$t \in [0, 1]$$.

4. **$$y$$ can be placed inside the ball.**
   $$\Vert y - x\Vert _2 = \Vert tx + (1-t)z - x\Vert _2 = (1-t)\,\Vert z - x\Vert _2.$$
   $$\Vert z - x\Vert _2$$ is a fixed number, so choosing $$t < 1$$ close enough to 1 gives $$\Vert y - x\Vert _2 \le \rho$$.
5. **$$y$$ beats $$x$$.** By convexity of $$f$$, and with $$t < 1$$:
   $$f(y) \le t f(x) + (1-t) f(z) \;<\; t f(x) + (1-t) f(x) = f(x).$$

So $$y$$ is feasible, lies inside the $$\rho$$-ball, and has $$f(y) < f(x)$$. This **contradicts** local optimality of $$x$$, so no such $$z$$ exists, and $$x$$ is globally optimal. ∎

**Why convex problems are so attractive:** they are (1) an **expressive** class that can model many phenomena, and (2) free of spurious local minima, so a local solution is a global one.

---

### 1.10 Quiz example (1:16:00)

> **Q:** If $$f$$ is convex, then $$\min_x f(x)$$ subject to $$f(x) = 0$$ is a convex optimization problem. **True or false?**
>
> **A: False.** Equality constraints must be **affine**. A convex function set equal to zero generally gives a nonconvex feasible set. (E.g., $$f(x) = x^2 - 1$$ gives $$\{x : f(x) = 0\} = \{-1, +1\}$$, which is not convex.)

---

### 1.11 Lecture 1 takeaways

- Optimization underlies most of ML and statistics, though not everything (bootstrap, random forests, kernel smoothing).
- **The choice of algorithm matters enormously**, and the best choice depends on problem structure (conditioning, active-set size, decomposability).
- **Optimality (KKT) conditions** explain solution structure (sparsity, piecewise constancy) and power statistical theory (lasso support recovery).
- The key divide is **convex vs. nonconvex**.
- **Convex problem** = convex objective + convex inequality constraints + affine equality constraints.
- **In convex problems, local optimality implies global optimality.**

**Coming next (Lecture 2):** convex sets in depth, including operations that preserve convexity (e.g., intersection).
