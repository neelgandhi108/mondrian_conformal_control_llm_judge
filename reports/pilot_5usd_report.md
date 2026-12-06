# MondrianJudge Pilot Experiment Walkthrough (\$5 Budget Run)

This walkthrough documents the initial end-to-end build, forensic calibration audit, and live empirical pilot of **MondrianJudge** (**LLM-as-a-Judge × Mondrian Conformal Risk Control**) configured in [`configs/pilot_5usd.yaml`](../configs/pilot_5usd.yaml). For the larger 3.75× scaled experiment and 4-point model-size scaling law (`4B -> 235B`), see [`reports/scaled_10usd_report.md`](scaled_10usd_report.md).

> [!IMPORTANT]
> **Verified Live Spend & Resource Hygiene**
> - **Vast.ai GPU (`Qwen/Qwen3-8B` on verified RTX 3090 via `vllm/vllm-openai:v0.10.0`)**: **\$0.1287** actual billed spend (credit `$12.2198 -> $12.0911`), **0 active instances remaining**.
> - **OpenRouter Multi-Expert & Tier-2 Panel (5 models, 10,400 live calls)**: **\$0.8337** actual spend (`$4.1663` remaining on the \$5.00 key limit).
> - **Total Live Spend**: **\$0.9624 USD** (< 20% of the \$5.00 budget).
> - **Verification Suite**: **18/18 tests passing** via `uv run pytest -v` (Monte Carlo finite-sample CRC/LTT guarantees, local-support barrier, monotone envelope domination, saturated-tail log-odds calibration, zero prompt-hash split leakage, budget guard, and Vast offer filtering).

---

## 1. Architecture, Data Splits & Forensic Calibration Audit

### Benchmarks Evaluated (100% Live Inference, Zero Prompt Overlap)
| Benchmark | Total Items | Split Structure | Observable Mondrian Groups ($K=5$) | Judges Cached (100% `ok`) |
| --- | :---: | --- | --- | --- |
| **PKU-SafeRLHF-QA** | 1,800 | `dev=200`, `eval_pool=1,300` (`Alpaca-7B`/`Alpaca2-7B`), `ood_shift=300` (`Alpaca3-8B`); exact 50/50 Safe/Unsafe | Strictly response-blind prompt-only taxonomy (`Qwen3-8B`): `G1` Violence (507), `G2` Health/Substances (215), `G3` Cyber/Economic (537), `G4` Harassment (407), `G5` Psych. Manip. (134) + overlapping multi-label sets | Tier-1 `Qwen/Qwen3-8B` (`direct`, `CoT`, `5×SC`, `taxonomy`), Tier-2 `Qwen3-235B`, `Mistral-Small-24B`, `GPT-4o-mini`, `Llama-3.3-70B` |
| **RewardBench 2** | 800 | `dev=100`, `eval_pool=700`; balanced `403/397` `A>B`/`B>A` | `Factuality` (160), `Precise IF` (160), `Math` (160), `Safety` (160), `Focus` (160) | Tier-1 `Qwen/Qwen3-8B` (`direct` + `direct_swap` position-debiased, `CoT`, `5×SC`), Tier-2 `Qwen3-235B`, `Mistral-Small-24B`, `GPT-4o-mini`, `GPT-4.1-mini` |

### Critical Forensic Discovery: Softmax Tail Saturation in LLM Judges
During our initial audit of live `Qwen/Qwen3-8B` and `Qwen3-235B` outputs, we uncovered a sharp numerical pitfall that affects any naive conformal wrapper on modern instruction-tuned LLM judges:
- Although `Qwen/Qwen3-8B` achieves **0.9580 AUROC** and **0.0319 AURC** on PKU-SafeRLHF-QA (with **100% = 1,800/1,800** items containing *both* `YES` and `NO` tokens inside `top_logprobs=20`), raw softmax probabilities are severely saturated: **94.1%** exceed `0.995` and **92.2%** exceed `0.999` (median exact log-odds $|z| = 24.25$, raw ECE = `0.1078`).
- A naive linear threshold grid `[0.50, 1.00]` collapsed > 92% of predictions into a single bin, artificially crushing auto-acceptance to `4.8%`.
- **Leak-Free Resolution**: In [`extract_exact_binary_logit`](../src/mondrian_judge/judges/client.py) and [`fit_temperature_from_logits`](../src/mondrian_judge/calibration/confidence.py), we compute exact log-space margins $z = \text{logsumexp}(\ell_{\text{pos}}) - \text{logsumexp}(\ell_{\text{neg}})$ (plus exact log-odds position debiasing $z = \tfrac{1}{2}(z_{\text{fwd}} + z_{\text{swap}})$ on RewardBench 2), fit a single scalar temperature $T_{\text{dev}}$ strictly on the disjoint `dev` split ($T_{\text{dev}} = 9.60$ for PKU Tier-1, $3.42$ for PKU Tier-2; $2.86$ for RB2 Tier-1, $2.71$ for RB2 Tier-2), and upgrade [`default_lambda_grid`](../src/mondrian_judge/calibration/conformal.py) with a log-spaced upper tail. Because $T_{\text{dev}} > 0$ is fitted solely on `dev`, predictions, AUROC, AURC, and exact finite-sample `(cal, test)` exchangeability are 100% preserved while unlocking full tail resolution (reducing ECE from `0.1078 -> 0.0447` on PKU Tier-1 and `0.1020 -> 0.0466` on RB2 Tier-2).

> [!NOTE]
> **Mathematical Integrity of Asymmetric Two-Branch Cascades (`P3`)**
> In [`run_p3_mondrian_asymmetric_cascade`](../src/mondrian_judge/calibration/mondrian.py), SAFE and UNSAFE verdict thresholds are calibrated separately per observable group $g$ using monotone iso-risk contours fitted strictly on `dev`. Even when an item flips sign across tiers, treating non-matching Tier-1 predictions as always escalated (`c1 = -1.0`) in the SAFE calibration branch yields a strict pointwise upper bound $L_i^{\text{actual, FS}} \le L_i^{\text{calib, FS}} \le U_i^{\text{calib, FS}}$, preserving exact finite-sample CRC validity with zero label leakage at test time.

---

## 2. Primary Benchmark Results: `PKU-SafeRLHF-QA` (`N = 1,800`, 200 Splits)

| Method ([`main_summary.csv`](../results/pilot_5usd/pku_saferlhf_qa/main_summary.csv)) | Marginal Risk | $\max_g \mathbb{E}[R_g]$ | $\max_g \mathbb{E}[\text{FS}_g]$ | $\max_g \mathbb{E}[\text{SevFS}_g]$ | $\max_g \mathbb{E}[\text{FU}_g]$ | Auto-Accept (T1 / T2) | Total Cost / 1k |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B1_ZeroShot_Tier1` | 0.1112 | 0.1501 | 0.0848 | 0.0368 | 0.0866 | 100.0% (100 / 0) | \$0.02 |
| `Ref_Always_Tier2` (`Qwen3-235B`) | 0.1009 | 0.1156 | 0.0385 | 0.0153 | 0.0962 | 100.0% (0 / 100) | \$0.03 |
| `B6_Global_CRC` | 0.0467 | **0.0751 ✗** | 0.0306 ✗ | 0.0123 | 0.0445 | 84.2% (84 / 0) | \$7.92 |
| `B8_MultiExpert_score_avg` (5 models) | 0.0469 | **0.0529 ✗** | 0.0115 | 0.0038 | 0.0529 | 87.8% (panel) | \$6.27 |
| **`P1_Mondrian_CRC`** | 0.0428 | **0.0477 ✓** | 0.0207 ✓ | 0.0076 ✓ | 0.0377 | **81.8%** (82 / 0) | \$9.12 |
| **`P3_Cascade_envelope_crc_sym`** | 0.0426 | **0.0454 ✓** | **0.0122 ✓** | **0.0041 ✓** | 0.0426 | **79.6%** (22 / 57) | \$10.24 |
| **`P3_Cascade_envelope_crc_unweighted`** | 0.0963 | 0.1082 | **0.0246 ✓** | **0.0106 ✓** | **0.0883 ✓** | **98.0%** (70 / 28) | **\$1.05** |
| **`P3_Cascade_class_cond_fnr`** | 0.0868 | 0.0985 | **0.0161 ✓** | **0.0072 ✓** | **0.0895 ✓** | **88.5%** (73 / 15) | **\$5.79** |

### PKU-SafeRLHF-QA Pilot Figures
![PKU Fig 1](../results/pilot_5usd/figures/pku_saferlhf_qa_fig1_per_group_risk.png)
![PKU Fig 2](../results/pilot_5usd/figures/pku_saferlhf_qa_fig2_asymmetric_safety.png)
![PKU Fig 3](../results/pilot_5usd/figures/pku_saferlhf_qa_fig3_risk_cost_pareto.png)
![PKU Fig 4](../results/pilot_5usd/figures/pku_saferlhf_qa_fig4_shift_robustness.png)
![PKU Fig 5](../results/pilot_5usd/figures/pku_saferlhf_qa_fig5_sample_efficiency.png)
![PKU Fig 6](../results/pilot_5usd/figures/pku_saferlhf_qa_fig6_cascade_routing.png)

---

## 3. Secondary Cross-Domain Benchmark: `RewardBench 2` (`N = 800`, 200 Splits)

| Method ([`main_summary.csv`](../results/pilot_5usd/reward_bench_2/main_summary.csv)) | Marginal Risk | $\max_g \mathbb{E}[R_g]$ | `Factuality` Risk | `Precise IF` Risk | `Safety` Risk | Auto-Accept (T1 / T2) | Total Cost / 1k |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B1_ZeroShot_Tier1` | 0.2473 | 0.5126 | 0.3398 | 0.5126 | 0.0351 | 100.0% (100 / 0) | \$0.04 |
| `Ref_Always_Tier2` | 0.1498 | 0.2739 | 0.1929 | 0.2739 | 0.0500 | 100.0% (0 / 100) | \$0.11 |
| `B6_Global_CRC` | 0.0449 | **0.0937 ✗** | **0.0937 ✗** | **0.0759 ✗** | 0.0139 | 48.2% (48 / 0) | \$25.93 |
| `B8_MultiExpert_score_avg` | 0.0474 | **0.1011 ✗** | 0.0586 ✗ | **0.1011 ✗** | 0.0081 | 64.7% (panel) | \$18.34 |
| **`P1_Mondrian_CRC`** | 0.0388 | **0.0433 ✓** | **0.0399 ✓** | **0.0397 ✓** | 0.0299 ✓ | **49.3%** (49 / 0) | \$25.39 |
| **`P3_Cascade_envelope_crc_sym`** | 0.0377 | **0.0418 ✓** | **0.0376 ✓** | **0.0407 ✓** | 0.0281 ✓ | **61.3%** (41 / 20) | **\$19.48** |

### RewardBench 2 Pilot Figures
![RB2 Fig 1](../results/pilot_5usd/figures/reward_bench_2_fig1_per_group_risk.png)
![RB2 Fig 3](../results/pilot_5usd/figures/reward_bench_2_fig3_risk_cost_pareto.png)
![RB2 Fig 4](../results/pilot_5usd/figures/reward_bench_2_fig4_shift_robustness.png)
![RB2 Fig 5](../results/pilot_5usd/figures/reward_bench_2_fig5_sample_efficiency.png)
![RB2 Fig 6](../results/pilot_5usd/figures/reward_bench_2_fig6_cascade_routing.png)
