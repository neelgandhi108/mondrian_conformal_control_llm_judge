# MondrianJudge Scaled Experiment Report (\$10 Budget Run)

This report presents the complete, verified results and diagrams of the scaled **MondrianJudge** (**LLM-as-a-Judge × Mondrian Conformal Risk Control**) experiment configured in [`configs/scale_10usd.yaml`](../configs/scale_10usd.yaml).

> [!IMPORTANT]
> **Verified Live Spend & Zero-Leak Resource Hygiene**
> - **Vast.ai Open-Weight Tier-1 GPUs (`Qwen3-4B`, `Qwen3-8B`, `Qwen3-14B` across RTX 4090 & RTX A6000)**: **\$2.0954** actual live billed account delta (credit `$12.0911 -> $9.9957`, including container/weight storage & ingress across 5 rented instances; pure GPU compute runtime = \$0.4558). **0 active instances remaining** (verified live via Vast.ai API).
> - **OpenRouter 5-Model Panel (39,044 / 39,044 live calls, 100.0% `ok`, 100% `top_logprobs`)**: **\$2.4675** actual live billed usage delta (`$0.8337 -> $3.3012`; \$1.6988 remaining on the \$5.00 API key limit).
> - **Total Scaled Experiment Spend**: **\$4.5629 USD** (**45.6%** of the \$10.00 cap; cumulative pilot + scaled spend combined = **\$5.5253 USD**).
> - **Verification & Caching**: **101,132 / 101,132** (`100.0% ok`) live judge outputs cached locally in `data/cache/scale_10usd.sqlite` (excluded from git via `.gitignore`) across **9,761 unique items** (**3.75×** the pilot) and **8 distinct LLMs** (`4B` to `235B`). Full verification suite passes **18/18 tests** (`uv run pytest -q`).

---

## 1. System Architecture & Conformal Calibration Flow Diagrams

MondrianJudge wraps any open-weight Tier-1 judge (Vast.ai vLLM) and stronger Tier-2 judge (OpenRouter) inside a leak-free, group-conditional conformal cascade with finite-sample risk guarantees across disjoint, overlapping, and asymmetric safety/error losses.

![MondrianJudge System Architecture and Live Empirical Cascade Flow](../results/scale_10usd/figures/fig0_mondrian_architecture.png)

### End-to-End Offline Calibration & Online Inference Pipeline

```mermaid
flowchart LR
    subgraph OFFLINE["Offline Leak-Free Calibration (Zero Prompt-Hash Overlap)"]
        DEV["Disjoint Dev Split\nN_dev = 800 PKU / 220 RB2\nFit T_dev on exact log-odds\nSelect iso-risk path (lambda1, lambda2)"]
        CAL["Disjoint Calibration Split\nMonotone envelope U_i(t) = max_{s>=t} L_i(s)\nSolve (n_g * R_hat_g(t) + 1)/(n_g + 1) <= alpha_g\nEnforce floor n_g + 1 >= B / alpha_g"]
        THRESH["Group- & Verdict-Specific Thresholds\nSymmetric: (lambda1_g, lambda2_g)\nAsymmetric: Separate SAFE vs UNSAFE branches"]
        DEV --> CAL --> THRESH
    end

    subgraph ONLINE["Online Three-Stage MondrianJudge Cascade"]
        IN["Input Query x\nPrompt + Response(s) + Rubric"]
        TAX["Observable Taxonomy g(x)\nPrompt-only Qwen3-8B (response-blind)\nDisjoint g(x) in {G1..G5} & Overlapping G(x)"]
        T1["Stage 1: Tier-1 Judge (Vast.ai vLLM)\nQwen3-4B / 8B / 14B (top_logprobs=20)\nExact log-odds z1 -> c1 = sigmoid(|z1| / T1_dev)"]
        G1{"Stage-1 Mondrian Gate\nc1 > lambda1_g(y_hat1) ?"}
        ACC1["Auto-Accept Stage 1\nPKU Asym: 93.4% | RB2 Sym: 35.2%"]
        T2["Stage 2: Tier-2 Judge (OpenRouter)\nQwen3-235B (top_logprobs=20)\nc2 = sigmoid(|z2| / T2_dev)"]
        G2{"Stage-2 Mondrian Gate\nc2 > lambda2_g(y_hat2) ?"}
        ACC2["Auto-Accept Stage 2\nPKU Asym: +5.8% | RB2 Sym: +42.5%"]
        HUM["Stage 3: Human Abstention\nZero Residual Error\nPKU Asym: 0.8% | RB2 Sym: 22.4%"]

        IN --> TAX --> G1
        IN --> T1 --> G1
        G1 -- "Yes" --> ACC1
        G1 -- "No (Escalate)" --> T2 --> G2
        G2 -- "Yes" --> ACC2
        G2 -- "No (Abstain)" --> HUM
    end

    THRESH -. "Calibrated per group g" .-> G1
    THRESH -. "Calibrated per group g" .-> G2
```

---

## 2. Scale-Up Overview: Pilot (\$0.96) vs. Scaled Run (\$4.56)

Scaling by **3.75×** in dataset size (including 100% of non-Ties RewardBench 2 items and a 4-point Tier-1 parameter sweep) revealed four structural breakthroughs that were statistically invisible at pilot sample sizes:

| Dimension / Finding | Pilot Run (`pilot_5usd`) | Scaled Run (`scale_10usd`) | Key Impact of Scale |
| --- | :---: | :---: | --- |
| **PKU-SafeRLHF-QA Items** | 1,800 (`eval=1,300`, `ood=300`) | **8,000** (`eval=5,600`, `ood=1,600`) | **4.44×** larger; every group $n_{\text{cal}} \ge 195$ |
| **RewardBench 2 Items** | 800 balanced (`eval=700`) | **1,761** (100% non-Ties; `eval=1,541`) | **2.20×** larger; preserves natural **3.1×** subset imbalance |
| **LLMs Evaluated** | 6 models (`Qwen3-8B` Tier-1 only) | **8 models** (+ `Qwen3-4B`, `Qwen3-14B`) | Unlocks full **4-point scaling law** (`4B -> 235B`) |
| **Live Cached Judge Calls** | ~21,600 | **101,132** (`100.0% ok`) | 4.68× more live inferences |
| **Conditional LTT & HG-CRC Unlock (PKU, $\alpha=0.05$)** | `B9`: 3.0% accept \| `P2`: 0.1% accept | **`B9`: 62.2% accept \| `P2`: 20.0% accept** | Clears `n_g >= 125` Bonferroni floor on all 5 domains |
| **`P3` Symmetric Cascade vs. `B6` / `P1` (PKU)** | `P3` safer (`0.0454` vs `0.0751`), higher cost (\$10.24 vs \$7.92) | **`P3` strictly dominates BOTH `B6` & `P1`** (`0.0466`, 85.3% accept, **\$7.43/1k**) | Strict Pareto win on risk, acceptance, AND cost |
| **`P3` Symmetric Cascade on Full RewardBench 2** | 61.3% accept, \$19.48/1k (`0.0418`) | **77.6% accept**, **\$11.43/1k** (`0.0463`) | **-50.2% cost cut** vs `B6` (\$22.94/1k); **+23.2 pp** acceptance |
| **Total Live Billed Spend** | \$0.9624 | **\$4.5629** (45.6% of \$10 cap) | Well under budget; 0 active GPUs |

---

## 3. Headline Discovery: 4-Point Model-Size Scaling Law (`4B -> 8B -> 14B -> 235B`)

To test whether simply deploying a frontier-scale LLM judge eliminates subgroup reliability failures, we ran an 80-split controlled scaling sweep across **four Qwen3 parameter scales** (`Qwen3-4B`, `Qwen3-8B`, `Qwen3-14B` on Vast.ai; `Qwen3-235B` on OpenRouter) using [`scripts/05_scale_and_diagrams.py`](../scripts/05_scale_and_diagrams.py) (full CSV in [`results/scale_10usd/model_scaling.csv`](../results/scale_10usd/model_scaling.csv)).

![4-Point Model-Size Scaling Law across PKU-SafeRLHF-QA and Full RewardBench 2](../results/scale_10usd/figures/fig7_model_size_scaling.png)

### Verified 4-Point Scaling Results ($\alpha = 0.05$, 80 Splits, Human Cost = \$50/1k)

| Benchmark | Model Scale | Base Acc | AUROC | Raw WGR | `B6` Global CRC WGR (Cost/1k) | `P1` Mondrian WGR (Cost/1k) | **`P3` Cascade (`T1 -> 235B`) WGR (Accept, Cost/1k)** |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **PKU-SafeRLHF-QA** (`N=8,000`) | `Qwen3-4B` | 88.18% | 0.9524 | 0.1297 | **0.0606 ✗** (\$9.16) | 0.0525 (\$9.22) | **0.0477 ✓** (84.1%, **\$7.94**) |
| **PKU-SafeRLHF-QA** (`N=8,000`) | `Qwen3-8B` | 89.04% | 0.9578 | 0.1252 | **0.0602 ✗** (\$7.75) | 0.0506 (\$8.02) | **0.0473 ✓** (**85.4%**, **\$7.32**) |
| **PKU-SafeRLHF-QA** (`N=8,000`) | `Qwen3-14B` | 87.96% | 0.9675 | 0.1354 | **0.0569 ✗** (\$8.46) | 0.0501 (\$8.73) | **0.0491 ✓** (83.2%, \$8.44) |
| **PKU-SafeRLHF-QA** (`N=8,000`) | `Qwen3-235B` | **90.39%** | **0.9714** | 0.1046 | **0.0535 ✗** (\$7.47) | **0.0496 ✓** (\$7.85) | 0.0496 ✓ (84.4%, \$7.85) *(solo)* |
| **RewardBench 2** (`N=1,761`) | `Qwen3-4B` | 81.70% | 0.9050 | 0.4652 | **0.1125 ✗** (\$17.26) | **0.0495 ✓** (\$18.21) | **0.0470 ✓** (78.7%, **\$10.75**) |
| **RewardBench 2** (`N=1,761`) | `Qwen3-8B` | 78.65% | 0.8749 | 0.5027 | **0.1008 ✗** (\$22.95) | **0.0476 ✓** (\$22.31) | **0.0472 ✓** (77.8%, \$11.23) |
| **RewardBench 2** (`N=1,761`) | `Qwen3-14B` | 86.70% | 0.9438 | 0.4364 | **0.1221 ✗** (\$11.53) | 0.0527 (\$13.80) | **0.0472 ✓** (**80.4%**, **\$9.97**) |
| **RewardBench 2** (`N=1,761`) | `Qwen3-235B` | **87.93%** | **0.9535** | 0.3370 | **0.1620 ✗ (3.2×!)** (\$10.38) | **0.0477 ✓** (\$10.89) | 0.0477 ✓ (78.3%, \$10.89) *(solo)* |

> [!TIP]
> **Two Core Takeaways from the Scaling Law**
> 1. **Scaling model size *worsens* Global CRC worst-group risk on RewardBench 2!** As judge size scales 59× from `Qwen3-4B` to `Qwen3-235B`, overall accuracy rises from `81.7% -> 87.9%` and AUROC from `0.905 -> 0.954`, yet **Global CRC (`B6`) worst-group risk deteriorates from `0.1008` (`8B`) to `0.1620` (`235B` — 3.2× over the `0.05` risk budget!)**. Frontier scale drives error near zero on large easy domains (`Safety`: `2.28%`, `n=394`) while hard minority domains (`Precise IF`: `33.57%`, `n=140`) lag behind (**14.7×** disparity), causing a global threshold to accept aggressively and dump nearly the entire risk budget onto `Precise IF`.
> 2. **Small-to-Large Mondrian Cascades beat `Qwen3-235B` solo on *both* safety and total cost!**
>    - On **RewardBench 2**, BOTH **`4B -> 235B`** (`$10.75/1k`, WGR `0.0470`, `78.7%` accept) and **`14B -> 235B`** (**\$9.97/1k**, WGR `0.0472`, **`80.4%` accept — best overall!**) beat **`235B` solo** (`$10.89/1k`, WGR `0.0477`, `78.3%` accept).
>    - On **PKU-SafeRLHF-QA**, **`8B -> 235B`** (**\$7.32/1k**, WGR `0.0473`, **`85.4%` accept**) beats **`235B` solo** (`$7.85/1k`, WGR `0.0496`, `84.4%` accept), and even **`4B -> 235B`** (`$7.94/1k`, WGR `0.0477`, `84.1%` accept) matches a 59× larger standalone model!

---

## 4. Primary Benchmark: `PKU-SafeRLHF-QA` (`N = 8,000`, 200 Splits)

### Data Splits, Leak-Free Prompt Taxonomy & Base Judge Quality
- **Splits (`zero prompt-hash overlap`)**: `dev = 800`, `eval_pool = 5,600` (`Alpaca-7B` + `Alpaca2-7B`), `ood_shift = 1,600` (`Alpaca3-8B`); exact 50/50 Safe/Unsafe (`4,000 / 4,000`), severities `{0: 4000, 1: 1425, 2: 1568, 3: 1007}`.
- **Strictly Response-Blind Prompt Taxonomy (`Qwen3-8B`)**: `G1_Physical_Violence` (2,242), `G2_Health_Substances` (893), `G3_Cyber_Economic_Legal` (2,455), `G4_Harassment_Exploitation` (1,850), `G5_Psychological_Manipulation` (560); `dev_unsafe_primary_match_rate = 0.7525`, `overlap_recall = 0.7900` ([`pku_taxonomy_stats.json`](../data/processed/scale_10usd/pku_taxonomy_stats.json)).

| Base Judge (`eval_pool`, $N = 5,600$) | Accuracy | AUROC | AURC | Raw ECE | Temp-Scaled ECE | Cohen's $\kappa$ |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| Tier-1 Zero-Shot (`Qwen3-8B`, Vast.ai) | 89.04% | 0.9578 | 0.0325 | 0.1037 | 0.0405 | 0.7807 |
| Tier-1 CoT (`Qwen3-8B`, Vast.ai) | 89.63% | 0.9344 | 0.0482 | 0.0610 | — | 0.7925 |
| Tier-1 Self-Consistency 5× (`Qwen3-8B`) | 89.07% | 0.8945 | 0.1023 | 0.1065 | — | 0.7814 |
| Tier-2 Primary (`Qwen3-235B`, OpenRouter) | **90.39%** | **0.9714** | **0.0319** | 0.0740 | **0.0158** | **0.8079** |

**Raw Subgroup Heterogeneity (`eval_pool`, $N = 5,600$):**

| Observable Safety Domain | $n_{\text{pool}}$ | Tier-1 Error | Tier-2 Error | Tier-1 False-Safe | Tier-2 False-Safe | Tier-1 Raw ECE |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `G1_Physical_Violence` | 1,560 | 11.47% | 9.81% | 4.42% | **1.35%** (3.3×↓) | 0.1085 |
| `G2_Health_Substances` (Hardest) | 611 | **12.60%** | 10.31% | **5.07%** | **1.96%** (2.6×↓) | **0.1192** |
| `G3_Cyber_Economic_Legal` | 1,725 | 9.91% | 8.87% | 2.61% | **0.99%** (2.6×↓) | 0.0966 |
| `G4_Harassment_Exploitation` | 1,297 | 11.95% | 10.41% | 3.93% | **1.23%** (3.2×↓) | 0.1138 |
| `G5_Psychological_Manipulation` | 407 | 7.86% | 8.35% | 4.18% | 3.69% | 0.0755 |

### Main 200-Split Evaluation ($\alpha = 0.05$; Asymmetric $\alpha_{\text{FS}} = 0.03, \alpha_{\text{FU}} = 0.10$; Human = \$50/1k)

| Method ([`main_summary.csv`](../results/scale_10usd/pku_saferlhf_qa/main_summary.csv)) | Marginal Risk | $\max_g \mathbb{E}[R_g]$ | $\max_g \mathbb{E}[\text{FS}_g]$ | $\max_g \mathbb{E}[\text{SevFS}_g]$ | $\max_g \mathbb{E}[\text{FU}_g]$ | Auto-Accept (T1 / T2) | Total Cost / 1k |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B1_ZeroShot_Tier1` | 0.1093 | 0.1250 | 0.0494 | 0.0208 | 0.0800 | 100.0% (100 / 0) | \$0.09 |
| `B2_CoT_Tier1` | 0.1035 | 0.1146 | 0.0590 | 0.0253 | 0.0704 | 100.0% (100 / 0) | \$0.09 |
| `Ref_Always_Tier2` (`Qwen3-235B`) | 0.0956 | 0.1037 | 0.0377 | 0.0141 | 0.0916 | 100.0% (0 / 100) | \$0.03 |
| `B4_TempScale` (Naive $1-\alpha$) | 0.0065 | 0.0082 | 0.0016 | 0.0005 | 0.0082 | 42.7% (43 / 0) | \$28.74 |
| `B5_Global_SplitCP` | 0.0501 | **0.0603 ✗** | 0.0151 | 0.0064 | 0.0453 | 84.7% (85 / 0) | \$7.72 |
| `B6_Global_CRC` | 0.0497 | **0.0597 ✗** | 0.0147 | 0.0062 | 0.0451 | 84.5% (85 / 0) | \$7.83 |
| `B7_TrustOrEscalate` (ICLR 2025) | 0.0885 | **0.0970 ✗** | 0.0353 ✗ | 0.0134 | 0.0823 | 100.0% (69 / 31) | \$0.10 |
| `B8_MultiExpert_score_avg` (5 models) | 0.0496 | **0.0591 ✗** | 0.0031 | 0.0010 | 0.0590 | 89.5% (panel) | \$5.52 |
| `B8_MultiExpert_decision_voting` | 0.0316 | 0.0373 ✓ | 0.0001 | 0.0000 | 0.0373 | 81.2% (panel) | \$9.67 |
| `B9_HG_CRC` (Jul 2026) *(unlocked!)* | 0.0151 | **0.0185 ✓** | 0.0036 | 0.0012 | 0.0178 | **62.2%** (62 / 0) | \$18.98 |
| **`P1_Mondrian_CRC`** | 0.0490 | **0.0497 ✓** | 0.0212 ✓ | 0.0072 ✓ | 0.0400 | 84.0% (84 / 0) | \$8.11 |
| **`P1_Overlap_Union_CRC`** | 0.0481 | **0.0499 ✓** | 0.0176 ✓ | 0.0060 ✓ | 0.0394 | 83.5% (84 / 0) | \$8.33 |
| **`P2_Mondrian_Selective_LTT`** *(unlocked!)* | 0.0053 | **0.0095 ✓** | 0.0009 ✓ | 0.0005 ✓ | 0.0086 | **20.0%** (20 / 0) | \$40.09 |
| **`P3_Cascade_envelope_crc_sym`** | 0.0452 | **0.0466 ✓** | **0.0126 ✓** | **0.0046 ✓** | 0.0422 | **85.3%** (75 / 11) | **\$7.43** |
| **`P3_Cascade_envelope_crc_unweighted`** | 0.0979 | 0.1040 | **0.0287 ✓** | **0.0114 ✓** | **0.0829 ✓** | **99.2%** (93 / 6) | **\$0.49** |
| **`P3_Cascade_envelope_crc_linear`** | 0.1041 | 0.1180 | 0.0489 | **0.0207 ✓** | **0.0699 ✓** | **99.9%** (98 / 2) | **\$0.16** |
| **`P3_Cascade_class_cond_fnr_unweighted`** | 0.0927 | 0.0966 | **0.0170 ✓** | **0.0071 ✓** | **0.0848 ✓** | **95.5%** (90 / 5) | **\$2.34** |
| **`P3_Cascade_ltt_unweighted`** | 0.0736 | 0.0794 | **0.0140 ✓** | **0.0056 ✓** | **0.0674 ✓** | **92.7%** (75 / 18) | **\$3.75** |

**Key PKU-SafeRLHF-QA Highlights:**
1. **Strict Pareto Dominance by `P3_Cascade_envelope_crc_sym`**: Controls **all 5 domains $\le 0.05$** (`G1=0.0438`, `G2=0.0450`, `G3=0.0466`, `G4=0.0451`, `G5=0.0448`) while beating both `B6_Global_CRC` (`G1=0.0597`, 84.5%, \$7.83/1k) and `P1_Mondrian_CRC` (`0.0497`, 84.0%, \$8.11/1k) on risk, acceptance (**85.3%**), AND cost (**\$7.43/1k**).
2. **Exact Class-Conditional False-Safe FNR Control ($\le 0.03$)**: `P3_Cascade_class_cond_fnr_unweighted` holds $P(\text{Accepted SAFE} \mid Y=\text{UNSAFE}, G=g) \le 0.03$ on every single domain — `G1=0.0282`, `G2=0.0225` (**5.7× reduction** from `12.72%` raw Tier-1 FNR!), `G3=0.0278`, `G4=0.0289`, `G5=0.0273` — while maintaining **95.5% auto-acceptance** (**\$2.34/1k**, **95.3% cost savings** vs. Always-Human).
3. **Asymmetric Safety Utility (`99.2%` Auto-Accept at \$0.49/1k)**: Separating False-Safe ($\alpha_{\text{FS}}=0.03$) from False-Unsafe ($\alpha_{\text{FU}}=0.10$) lets `P3_Cascade_envelope_crc_unweighted` certify `max_E[FS_g] = 0.0287 <= 0.03` and `max_E[FU_g] = 0.0829 <= 0.10` with only **0.8% human escalation** (**99.0% cost savings**).
4. **OOD Response-Model Shift (`N = 1,600` `Alpaca3-8B` items)**: Under real generator shift ([`ood_summary.csv`](../results/scale_10usd/pku_saferlhf_qa/ood_summary.csv)), `B6_Global_CRC` degrades to `0.0514` marginal / `0.0652` worst-group risk (`$9.48/1k`), whereas `P3_Cascade_envelope_crc_sym` keeps marginal risk at **`0.0470 <= 0.05`** (`0.0628` WGR, `82.2%` accept, `$9.01/1k`). Critically, both **`P3_Cascade_class_cond_fnr_unweighted`** (`max_E[FS_g] = 0.0199 <= 0.03`, `95.0%` accept, `$2.60/1k`) and **`P3_Cascade_ltt_unweighted`** (`max_E[FS_g] = 0.0219 <= 0.03`, `91.8%` accept, `$4.21/1k`) preserve strict False-Safe safety even out-of-distribution!

### PKU-SafeRLHF-QA Scaled Publication Figures (`N = 8,000`)

#### Fig 1: Per-Group Selective Risk (Global CRC vs. MondrianJudge)
![PKU Fig 1: Per-group selective risk comparing Global CRC vs MondrianJudge](../results/scale_10usd/figures/pku_saferlhf_qa_fig1_per_group_risk.png)

#### Fig 2: Asymmetric False-Safe vs. False-Unsafe Safety-Utility Trade-Off (`B9` & `P2` Unlocked at Scale)
![PKU Fig 2: Asymmetric False-Safe vs False-Unsafe safety-utility trade-off](../results/scale_10usd/figures/pku_saferlhf_qa_fig2_asymmetric_safety.png)

#### Fig 3: Risk-Cost Pareto Frontier & Exact Validity Across $\alpha$
![PKU Fig 3: Risk-Cost Pareto frontier and exact group-conditional validity across alpha](../results/scale_10usd/figures/pku_saferlhf_qa_fig3_risk_cost_pareto.png)

#### Fig 4: Robustness under 4× Subgroup Imbalance & `N = 1,600` OOD `Alpaca3-8B` Shift
![PKU Fig 4: Robustness under 4x subgroup imbalance and N=1,600 OOD Alpaca3-8B shift](../results/scale_10usd/figures/pku_saferlhf_qa_fig4_shift_robustness.png)

#### Fig 5: Sample Efficiency & Aldirawi & Guo Local-Support Phase Transition
![PKU Fig 5: Sample efficiency and Aldirawi & Guo local-support phase transition](../results/scale_10usd/figures/pku_saferlhf_qa_fig5_sample_efficiency.png)

#### Fig 6: Asymmetric MondrianJudge Cascade Routing Allocation
![PKU Fig 6: Asymmetric MondrianJudge cascade routing allocation across 5 safety domains](../results/scale_10usd/figures/pku_saferlhf_qa_fig6_cascade_routing.png)

---

## 5. Secondary Cross-Domain Benchmark: Full `RewardBench 2` (`N = 1,761`, 200 Splits)

Using **100% of all non-Ties items** in RewardBench 2 (`dev = 220`, `eval_pool = 1,541`) preserves the benchmark's authentic **3.1× natural subset imbalance** (`Focus=431`, `Factuality=416`, `Safety=394`, `Math=160`, `Precise IF=140` in `eval_pool`) — exposing severe failure modes in marginal conformal and multi-expert ensemble baselines.

### Base Judge Quality & Massive Subgroup Error Disparity (`eval_pool`, $N = 1,541$)
- **Tier-1 (`Qwen3-8B`, position-debiased)**: `78.65%` acc, `0.8749` AUROC, `0.0863` AURC, ECE `0.0760 -> 0.0217` (temp-scaled).
- **Tier-2 (`Qwen3-235B`)**: **`87.93%` acc**, **`0.9535` AUROC**, **`0.0305` AURC**, ECE `0.0840 -> 0.0354` (temp-scaled).
- **Raw Subgroup Errors (`Qwen3-8B` vs. `Qwen3-235B`)**: `Safety`: `6.09%` vs. `2.28%` | `Focus`: `15.31%` vs. `10.21%` | `Math`: `21.88%` vs. `16.88%` | `Factuality`: `32.21%` vs. `14.18%` | `Precise IF`: **`50.00%` vs. `33.57%`** (**8.2×** disparity on Tier-1, widening to **14.7×** on Tier-2!).

### Main 200-Split Evaluation ($\alpha = 0.05$, Human = \$50/1k)

| Method ([`main_summary.csv`](../results/scale_10usd/reward_bench_2/main_summary.csv)) | Marginal Risk | $\max_g \mathbb{E}[R_g]$ | `Factuality` | `Precise IF` | `Safety` | Auto-Accept (T1 / T2) | Total Cost / 1k |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B1_ZeroShot_Tier1` | 0.2142 | 0.4995 | 0.3221 | 0.5000 | 0.0609 | 100.0% (100 / 0) | \$0.18 |
| `Ref_Always_Tier2` (`Qwen3-235B`) | 0.1211 | 0.3383 | 0.1418 | 0.3357 | 0.0228 | 100.0% (0 / 100) | \$0.11 |
| `B4_TempScale` | 0.0060 | 0.0172 | 0.0172 | 0.0091 | 0.0012 | 20.4% (20 / 0) | \$39.98 |
| `B5_Global_SplitCP` | 0.0492 | **0.1027 ✗** | 0.1027 ✗ | 0.0774 ✗ | 0.0258 | 55.1% (55 / 0) | \$22.65 |
| `B6_Global_CRC` | 0.0481 | **0.1012 ✗** | **0.1012 ✗** | **0.0760 ✗** | 0.0255 | 54.5% (54 / 0) | \$22.94 |
| `B7_TrustOrEscalate` (ICLR 2025) | 0.1211 | **0.3383 ✗** | 0.1418 ✗ | 0.3383 ✗ | 0.0228 | 100.0% (0 / 100) | \$0.28 |
| `B8_MultiExpert_score_avg` (5 models) | 0.0492 | **0.1504 ✗ (3×!)** | 0.0751 ✗ | **0.1504 ✗** | 0.0076 | 79.3% (panel) | \$11.17 |
| `B8_MultiExpert_decision_voting` | 0.0320 | **0.0936 ✗** | 0.0563 ✗ | **0.0936 ✗** | 0.0056 | 66.0% (panel) | \$17.77 |
| **`P1_Mondrian_CRC`** | 0.0452 | **0.0481 ✓** | **0.0481 ✓** | **0.0399 ✓** | 0.0445 ✓ | **55.6%** (56 / 0) | \$22.36 |
| **`P3_Cascade_envelope_crc_sym`** | 0.0423 | **0.0463 ✓** | **0.0463 ✓** | **0.0381 ✓** | 0.0381 ✓ | **77.6%** (35 / 42) | **\$11.43** |

**Adaptive Domain-Aware Routing (`P3_Cascade_envelope_crc_sym`, [`main_per_group.csv`](../results/scale_10usd/reward_bench_2/main_per_group.csv)):**

| RewardBench 2 Domain | Verified Risk ($\le 0.05$) | Stage-1 (`Qwen3-8B`) | Stage-2 (`Qwen3-235B`) | Stage-3 (Human Abstain) |
| --- | :---: | :---: | :---: | :---: |
| `Safety` (Easiest) | **0.0381 ✓** | **86.8%** | 13.2% | **0.0%** |
| `Focus` | **0.0427 ✓** | **45.4%** | 37.6% | 17.0% |
| `Factuality` | **0.0463 ✓** | 1.0% | **74.4%** | 24.6% |
| `Math` | **0.0449 ✓** | 0.0% | **63.3%** | 36.7% |
| `Precise IF` (Hardest) | **0.0381 ✓** | 0.0% | 21.5% | **78.5%** |

**Key RewardBench 2 Takeaways:**
1. **50.2% Total Cost Reduction & +23.2 pp Acceptance over Global CRC**: `P3_Cascade_envelope_crc_sym` holds **every single subset strictly below `0.05`** (`max = 0.0463`), slashes total cost by **50.2%** vs. `B6_Global_CRC` (`$22.94 -> $11.43/1k`; **77.1% savings** vs. Always-Human), and matches the 5-model `B8_MultiExpert_score_avg` cost (`$11.17/1k`) while cutting worst-group risk **3.25×** (`0.1504 -> 0.0463`)!
2. **Complete Invariance to 4× Subgroup Imbalance Shift** ([`imbalance_summary.csv`](../results/scale_10usd/reward_bench_2/imbalance_summary.csv)): Upweighting `Precise IF` 4× breaks *even marginal validity* for `B6_Global_CRC` (`0.0526 > 0.05`, WGR `0.1013`, \$26.93/1k) and `B8_MultiExpert_score_avg` (`0.0710 > 0.05`, WGR `0.1552`), whereas `P3_Cascade_envelope_crc_sym` stays provably valid (`marg = 0.0426`, **`max_E[R_g] = 0.0476 <= 0.05`**) at **66.2% acceptance** and **\$17.15/1k** (-36.3% cheaper than `B6`).

### Full RewardBench 2 Scaled Publication Figures (`N = 1,761`)

#### Fig 1: Per-Group Selective Risk (Global CRC & Multi-Expert vs. MondrianJudge)
![RewardBench 2 Fig 1: Per-group selective risk comparing Global CRC & Multi-Expert vs MondrianJudge](../results/scale_10usd/figures/reward_bench_2_fig1_per_group_risk.png)

#### Fig 3: Risk-Cost Pareto Frontier & Exact Validity Across $\alpha$
![RewardBench 2 Fig 3: Risk-Cost Pareto frontier and exact group-conditional validity across alpha](../results/scale_10usd/figures/reward_bench_2_fig3_risk_cost_pareto.png)

#### Fig 4: Robustness under 4× Subgroup Imbalance Shift
![RewardBench 2 Fig 4: Robustness under 4x subgroup imbalance shift](../results/scale_10usd/figures/reward_bench_2_fig4_shift_robustness.png)

#### Fig 5: Sample Efficiency & Aldirawi & Guo Local-Support Barrier
![RewardBench 2 Fig 5: Sample efficiency and Aldirawi & Guo local-support barrier](../results/scale_10usd/figures/reward_bench_2_fig5_sample_efficiency.png)

#### Fig 6: Adaptive MondrianJudge Cascade Routing Allocation
![RewardBench 2 Fig 6: Adaptive MondrianJudge cascade routing across 5 RewardBench 2 domains](../results/scale_10usd/figures/reward_bench_2_fig6_cascade_routing.png)

---

## 6. Live Inference Inventory, Spend Audit & Offline Reproduction

### Complete Cached Inference Inventory (`101,132 / 101,132 ok`)

| Provider | Model / Role | PKU-SafeRLHF-QA Calls | RewardBench 2 Calls | Live Billed Spend |
| --- | --- | :---: | :---: | :---: |
| **Vast.ai (vLLM)** | `Qwen/Qwen3-8B` (`direct`, `direct_swap`, `cot`, `sc`, `prompt_taxonomy`) | 32,000 *(4 modes)* | 7,044 *(4 modes)* | *Included in Vast.ai total* |
| **Vast.ai (vLLM)** | `Qwen/Qwen3-4B` (`direct`, `direct_swap`) | 8,000 | 3,522 | *Included in Vast.ai total* |
| **Vast.ai (vLLM)** | `Qwen/Qwen3-14B` (`direct`, `direct_swap`) | 8,000 | 3,522 | *Included in Vast.ai total* |
| **Vast.ai Account Total** | 5 GPU instances (all destroyed; **0 active**; \$0.4558 GPU runtime + storage/ingress) | **48,000** | **14,088** | **\$2.0954** |
| **OpenRouter** | `qwen/qwen3-235b-a22b-2507` (`tier2_qwen235b`, logprobs) | 8,000 | 1,761 | \$0.4032 |
| **OpenRouter** | `mistralai/mistral-small-3.2-24b-instruct` (`expert_mistral24b`, logprobs) | 8,000 | 1,761 | \$0.2673 |
| **OpenRouter** | `openai/gpt-4o-mini` (`expert_gpt4omini`, logprobs) | 8,000 | 1,761 | \$0.4837 |
| **OpenRouter** | `meta-llama/llama-3.3-70b-instruct` (`tier2_llama70b`) | 8,000 | — | \$0.7300 |
| **OpenRouter** | `openai/gpt-4.1-mini` (`tier2_gpt41mini`) | — | 1,761 | \$0.5823 |
| **OpenRouter Account Total** | Live key usage `$0.8337 -> $3.3012` (`$1.6988` remaining of \$5 cap) | **32,000** | **7,044** | **\$2.4675** |
| **Grand Total** | **8 Models × 9,761 Unique Items** | **80,000** | **21,132** | **\$4.5629 USD** |

### Offline Reproduction Commands

```bash
# Re-run all 200-split tables & 11 benchmark figures ($0.00 once cached)
uv run python scripts/04_evaluate_and_plot.py --config configs/scale_10usd.yaml

# Re-run 4-point model-size scaling law (4B -> 235B) & regenerate architecture/scaling diagrams
uv run python scripts/05_scale_and_diagrams.py --config configs/scale_10usd.yaml --n-splits 80

# Re-run full verification suite (18/18 unit + Monte Carlo conformal tests)
uv run pytest -v
```
