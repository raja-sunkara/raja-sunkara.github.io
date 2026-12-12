---
layout: page
permalink: /convex-optimization/
title: convex optimization
description: Lecture-by-lecture notes on Ryan Tibshirani's Convex Optimization course (CMU 10-725), with definitions, proofs and worked examples.
nav: true
nav_order: 6
---

These are my reading notes for Ryan Tibshirani's **Convex Optimization** course at CMU (10-725), written lecture by lecture from the
[video lectures](https://www.youtube.com/playlist?list=PLRPU00LaonXQ27RBcq6jFJnyIbGw5azOI).
Each page follows the lecture in order and includes the definitions, proofs and worked examples, with timestamps so you can jump to that part of the video.

Official course materials (slides, scribe notes, homeworks) are on the [course website](https://www.stat.cmu.edu/~ryantibs/convexopt/).
Supplementary books: Boyd & Vandenberghe, _Convex Optimization_, and Rockafellar, _Convex Analysis_.

## Lectures

{% assign lectures = site.convex_optimization | sort: "lecture" %}

<ol>
{% for l in lectures %}
  <li value="{{ l.lecture }}">
    <a href="{{ l.url | relative_url }}"><strong>{{ l.title }}</strong></a>
    {% if l.description %}<br><span class="text-muted">{{ l.description }}</span>{% endif %}
  </li>
{% endfor %}
</ol>
