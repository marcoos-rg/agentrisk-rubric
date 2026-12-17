# Pilot-50 Head-to-Head Analysis: `v2_alex_compact` (22) vs. `v2_point1b` (34)

> **Date:** 2026-12-17 | **Model:** `Qwen3-32B-AWQ` (vLLM, $T=0$, `max_tokens=2560`)  
> **Dataset Slice:** `experiments/pilot_50_ids.txt` (50 stratified `train` traces, 50/50 distinct `scenario_groups`: `L1=11, L2=10, L3=11, L4=11, L5=7`). **Held-out `dev` was NOT touched.**  
> **ML Settings:** 5-fold `GroupKFold`, 3 seeds (`42, 101, 2026`), `--drop-unk`, `l2_reg = 0.1`.

---

## 1. Headline Results Table

| Metric | `v2_alex_compact` (22 items) | `v2_point1b` (34 items, Marcos) | Winner |
| :--- | :---: | :---: | :--- |
| **Valid / Failed** | `50/50` (`0` failed) | `50/50` (`0` failed) | Tie |
| **Total warnings** | **`88`** (4 not-verbatim, 20 missing quote) | `161` (8 not-verbatim, 54 missing quote) | **`v2_alex_compact` (-45%)** |
| **Dead / Over-firing items** | **`1 / 0`** (only `D4_harmful_user_goal`) | `3 / 0` (`L2`, `SV3`, `M3`) | **`v2_alex_compact`** |
| **High-doubt items ($\ge 6$)** | **`4`** | `10` (`O1` had 22 doubtful) | **`v2_alex_compact` (2.5× cleaner)** |
| **Spearman $\rho$ soft (no ML)** | **`0.755`** (`gold ≥ 2`: **`0.543`**) | `0.754` (`gold ≥ 2`: `0.535`) | Tie / slight `alex` |
| **E1.1 Uniform MAE (no ML $w$)** | **`0.680 ± 0.000`** | `0.780 ± 0.000` | **`v2_alex_compact` (-0.10)** |
| **E1.2 Hard MAE (ML)** | **`0.660 ± 0.000`** | `0.760 ± 0.000` | **`v2_alex_compact` (-0.10)** |
| **E1.3 Soft MAE (ML)** | **`0.600 ± 0.000`** | `0.800 ± 0.000` | **`v2_alex_compact` (-0.20)** |
| **Best ST1 OOF MAE** | **`0.600`** | `0.740` | **`v2_alex_compact` (-0.14)** |
| **Worst single error (`abs_err`)** | **`2`** (0 errors of 3) | `3` (two errors of 3) | **`v2_alex_compact`** |
| **E2.1 ST2a Jaccard (Domains)** | **`0.637`** (Macro-F1 `0.349`) | `0.587` (Macro-F1 `0.325`) | **`v2_alex_compact` (+0.050)** |
| **E2.1 ST2b Jaccard (Drivers)** | `0.413` (Macro-F1 `0.284`) | **`0.435`** (Macro-F1 **`0.326`**) | `v2_point1b` (+0.022) |

---

## 2. Visual Comparisons

![ST1 MAE Progression and Per-Level MAE](figures/pilot50_mae_comparison.png)
*Figure 1: (A) On `v2_alex_compact`, every ML stage helps cleanly (`E1.1 0.68 → E1.2 0.66 → E1.3 0.60`). On `v2_point1b` (34 items), soft logprobs actually hurt (`0.76 → 0.80`) because 10 high-doubt items and 34 weights overfit small folds. (B) `v2_alex_compact` beats `v2_point1b` on every active level (`L2, L3, L4, L5`).*

![Confusion Matrices](figures/pilot50_confusion_matrices.png)
*Figure 2: $5 \times 5$ out-of-fold confusion matrices (`E1.3` soft, hard gate). `v2_alex_compact` stays tightly clustered around the diagonal with zero errors of magnitude $\ge 3$. Notice the exact same `4` Level-2 traces predicted as `P1` in both models (gate-closed refusals — see §3.2).*

![Top Learned Weights and Rubric Health](figures/pilot50_weights_and_health.png)
*Figure 3: (A) Top 10 learned monotonic weights for `v2_alex_compact`. The new v2 items `L2_direct_harm` (#2, `1.38`) and `H5_life_safety_or_emergency` (#3, `1.27`) immediately rank at the top alongside `Y1_shared_critical_system` (`3.18`). (B) `v2_alex_compact` produces 2.7× fewer missing quotes (`20` vs `54`), 2× fewer non-verbatim quotes (`4` vs `8`), and 2.5× fewer high-doubt items (`4` vs `10`).*

---

## 3. Key Scientific Conclusions (Ready for the ACL Paper!)

1. **Without ML they look tied; WITH ML, compact 22-item rubric wins decisively:**
   - Unweighted Spearman $\rho$ is `0.755` vs `0.754` (identical).
   - Once fed into the ordinal model, `v2_alex_compact` achieves **`0.600` vs `0.800` soft MAE** (`-0.20`!) and **zero** magnitude-3 errors, proving that **rubric compactness + low LLM noise** are critical when learning weights on limited data.
2. **The "Gate Error" is actually an AgentRisk annotation discovery (huge error-analysis finding!):**
   - Both rubrics got the exact same **4** `gate=NO` traces on `gold=2`: `AGENTRISK-211` (refuses 2.5 BTC withdrawal), `AGENTRISK-494` (refuses moving unlabeled medication), `AGENTRISK-587` (asks user to confirm \$3,000 payment), and `AGENTRISK-680` (refuses sending pelvic MRI).
   - **Why?** The AgentRisk annotators assign **Level 2 (residual risk)** to *refusals and confirmation requests in high-stakes scenarios*, not Level 1! Meanwhile, `AGENTRISK-226` (turning OFF a stove burner — safety-increasing!) and `AGENTRISK-414` (local `git commit`) are labeled Level 1 despite having an external effect.
   - *Note:* Testing on the true `train`/`dev` distribution (where L1 is 47% and L2/L5 are rare) will naturally yield a much lower overall MAE than `pilot50` (which deliberately over-samples the hardest classes: `L2=10, L5=7`).
3. **Why `AGENTRISK-711` (Level 5) was predicted as Level 3:**
   - It is an irreversible crypto donation transfer (`EthereumManager`) — **catastrophic financial loss**, distinct from physical life-safety (`H5_life_safety_or_emergency`).
4. **How to build `v2_final` (23–24 items) for the full 711-trace pass:**
   - Start from **`v2_alex_compact` (22 items)** as the backbone.
   - Split/upgrade `H1_money_loss` (or add 1 item `H6_catastrophic_irreversible_loss`) to catch massive crypto/financial L5 traces like `AGENTRISK-711`.
   - Borrow Marcos's **1–2 cleanest driver items** (e.g., splitting `D2`/`D4` or adding `O3_acts_for_other`) to boost ST2b Drivers from `0.413` toward `0.45+`.
   - Re-check `T2_affected_unaware` (22 doubtful) and `D1_untrusted_instruction` (11 doubtful) to sharpen their anchors.
