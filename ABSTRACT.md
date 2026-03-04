# Abstract

**PDE-Aware Adaptive Architecture Selection for Physics-Informed Neural Networks: A Mechanistic Study on Burgers’ Equation**

Choosing network capacity for physics-informed neural networks (PINNs) is costly when every candidate must be fully trained. We ask whether short “probe” runs can reliably predict which architecture will achieve the best physics fidelity after full training, and whether emphasizing the PDE residual in that probe improves ranking consistency.

Using Burgers’ equation with L-BFGS-B and a fixed seed, we compare three architectures (small, medium, large) under identical data and physics. We establish a baseline by fully training each for 5,000 iterations. We then implement adaptive selection: for each probe budget (100, 300, 600 iterations) and PDE weight α ∈ {1, 5, 10}, we (i) train all three for the probe budget only, (ii) decompose loss into PDE residual, initial-condition, and boundary-condition terms, (iii) form probe score as α·loss_eqn + loss_ini + loss_bnd, (iv) select the architecture with minimum score, and (v) retrain it from scratch for 5,000 iterations without reusing weights. We quantify ranking consistency via Spearman correlation between early and final PDE losses across architectures, per (α, probe_budget), with results and charts written to CSV and figures.

The pipeline shows how loss decomposition explains probe-dependent selection instability (e.g., IC/BC dominance at low budgets) and tests whether PDE-upweighting restores a monotonic link between early and final physics quality. The work delivers a reproducible, statistically grounded framework for data-driven architecture selection in PINNs.
