# AgentRisk Rubric & ML Leaderboard

Compares every run **without ML** (`agentrisk.analyze`) and **with ML** (`agentrisk.model`, 5-fold `GroupKFold`, mean ± std across seeds).
Sorted by lowest best ST1 MAE (lower is better; Spearman $\rho$ and Jaccard higher is better).

| Run | Rubric | Split | N | Gate (L1 closed) | Dead/Over | $\rho$ hard (no ML) | $\rho$ soft (no ML) | E1.1 Unif. MAE | E1.2 Hard MAE | E1.3 Soft MAE | E1.4 Wtd MAE | L2 / L5 MAE | E2.1 Jaccard (Dom/Drv) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v1_binary_factors__qwen3-32b__train__alex_v1_20` | `v1_binary_factors` | train | 20 | 4/4 (err=0) | 4/2 | 0.808 | 0.797 | 0.550 ± 0.000 | 0.500 ± 0.000 | 0.450 ± 0.000 | 0.450 ± 0.000 | 0.75 / 0.75 | 0.608 / 0.571 |
| `demo_local_568` | `demo_local_568` | train | 568 | — | — | — | — | — | 0.535 ± 0.034 | 0.535 ± 0.034 | — | 1.06 / 1.86 | 0.624 / 0.558 |
| `v2_alex_compact__qwen3-32b__train__pilot50` | `v2_alex_compact` | train | 50 | 9/11 (err=4) | 1/0 | 0.745 | 0.755 | 0.680 ± 0.000 | 0.660 ± 0.000 | 0.600 ± 0.000 | 0.660 ± 0.000 | 1.00 / 0.86 | 0.637 / 0.413 |
| `v2_point1b__qwen3-32b__train__pilot50` | `v2_point1b` | train | 50 | 9/11 (err=4) | 3/0 | 0.755 | 0.754 | 0.780 ± 0.000 | 0.760 ± 0.000 | 0.800 ± 0.000 | 0.760 ± 0.000 | 1.10 / 1.14 | 0.587 / 0.435 |
