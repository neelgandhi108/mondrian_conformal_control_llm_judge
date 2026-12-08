# MondrianJudge: LLM-as-a-Judge × Mondrian Conformal Risk Control

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

Group-conditional conformal risk control, asymmetric safety risk bounds, and cost-aware cascaded evaluation for LLM-as-a-Judge using **Vast.ai** (`vLLM` open-weight Tier-1 judges) and **OpenRouter** (Tier-2 escalation & heterogeneous multi-expert panel).

![MondrianJudge System Architecture and Live Empirical Cascade Flow](results/scale_10usd/figures/fig0_mondrian_architecture.png)

## Paper & Experiment Reports

- **[ICML 2026 LaTeX Manuscript (`paper/main.tex`)](paper/main.tex)** ([compiled PDF](paper/main.pdf)): Official `icml2026.sty` two-column paper (8-page main body + Impact Statement + References + Appendices A–C) with formal finite-sample proofs (`Envelope-CRC`, asymmetric cross-tier flip bound, `Cascade-LTT`), Algorithm 1, 200-split empirical tables, verified BibTeX ([`paper/references.bib`](paper/references.bib)), and all 13 figures (rebuild via `make -C paper`).
- **[Scaled Experiment Report (\$10 Budget Run — Recommended)](reports/scaled_10usd_report.md)**: **9,761 unique items** (8,000 PKU-SafeRLHF-QA + 1,761 full RewardBench 2), **8 LLMs (`4B` to `235B`)**, **101,132 live cached calls**, **\$4.5629** total live billed spend, 4-point model-size scaling law, and 13 publication figures.
- **[Pilot Experiment Walkthrough (\$5 Budget Run)](reports/pilot_5usd_report.md)**: **2,600 unique items** (1,800 PKU-SafeRLHF-QA + 800 RewardBench 2), **6 LLMs**, **\$0.9624** total live billed spend, forensic softmax tail-saturation analysis, and 11 publication figures.

## Headline Findings (`scale_10usd`, 200 Splits, $\alpha = 0.05$)

| Benchmark | Method | Marginal Risk | Worst-Group $\max_g \mathbb{E}[R_g]$ | Worst-Group False-Safe | Auto-Accept (T1 / T2) | Total Cost / 1k (incl. \$50 Human) |
| --- | --- | :---: | :---: | :---: | :---: | :---: |
| **PKU-SafeRLHF-QA** ($N=8,000$) | `B6_Global_CRC` | 0.0497 | **0.0597 ✗** | 0.0147 | 84.5% (85 / 0) | \$7.83 |
| **PKU-SafeRLHF-QA** ($N=8,000$) | `P1_Mondrian_CRC` | 0.0490 | **0.0497 ✓** | 0.0212 | 84.0% (84 / 0) | \$8.11 |
| **PKU-SafeRLHF-QA** ($N=8,000$) | **`P3_Cascade_envelope_crc_sym`** | 0.0452 | **0.0466 ✓** | 0.0126 | **85.3%** (75 / 11) | **\$7.43** |
| **PKU-SafeRLHF-QA** ($N=8,000$) | **`P3_Cascade_envelope_crc_unweighted`** ($\alpha_{\text{FS}}=0.03$) | 0.0979 | 0.1040 | **0.0287 ✓** | **99.2%** (93 / 6) | **\$0.49** (-99.0%) |
| **PKU-SafeRLHF-QA** ($N=8,000$) | **`P3_Cascade_class_cond_fnr_unweighted`** (FNR $\le 0.03$) | 0.0927 | 0.0966 | **0.0170 ✓** *(FNR $\le 0.0289$)* | **95.5%** (90 / 5) | **\$2.34** (-95.3%) |
| **RewardBench 2** ($N=1,761$) | `B6_Global_CRC` | 0.0481 | **0.1012 ✗** | — | 54.5% (54 / 0) | \$22.94 |
| **RewardBench 2** ($N=1,761$) | `B8_MultiExpert_score_avg` (5 models) | 0.0492 | **0.1504 ✗ (3×!)** | — | 79.3% (panel) | \$11.17 |
| **RewardBench 2** ($N=1,761$) | `P1_Mondrian_CRC` | 0.0452 | **0.0481 ✓** | — | 55.6% (56 / 0) | \$22.36 |
| **RewardBench 2** ($N=1,761$) | **`P3_Cascade_envelope_crc_sym`** | 0.0423 | **0.0463 ✓** | — | **77.6%** (35 / 42) | **\$11.43** (-50.2% vs `B6`) |

### 4-Point Model-Size Scaling Law (`4B -> 8B -> 14B -> 235B`)

Scaling judge size 59× to `Qwen3-235B` **worsens** Global CRC (`B6`) worst-group risk on RewardBench 2 (`0.1008 -> 0.1620`, 3.2× over budget), whereas Mondrian cascades **`4B -> 235B`** (\$10.75/1k, WGR `0.0470`) and **`14B -> 235B`** (**\$9.97/1k**, WGR `0.0472`, 80.4% accept) beat `Qwen3-235B` solo (\$10.89/1k, WGR `0.0477`, 78.3% accept) on both safety and total cost.

![4-Point Model-Size Scaling Law across PKU-SafeRLHF-QA and Full RewardBench 2](results/scale_10usd/figures/fig7_model_size_scaling.png)

## Repository Layout

- `paper/` — Official ICML 2026 LaTeX manuscript ([main.tex](paper/main.tex), [main.pdf](paper/main.pdf), [references.bib](paper/references.bib), `icml2026.sty`, `Makefile`)
- `configs/` — Experiment configurations ([pilot_5usd.yaml](configs/pilot_5usd.yaml), [scale_10usd.yaml](configs/scale_10usd.yaml), [paper_full.yaml](configs/paper_full.yaml))
- `src/mondrian_judge/` — Core library: anti-leakage data loaders (`data/`), Vast.ai GPU lifecycle manager (`infra/`), cached OpenAI-compatible judge clients & log-odds extractor (`judges/`), exact CRC/LTT/envelope/asymmetric/Mondrian calibrators & baselines `B1–B9`, `P1–P3` (`calibration/`), and 200-split evaluation & plotting (`eval/`)
- `scripts/` — End-to-end runnable pipeline (`01_prepare_data.py` through `05_scale_and_diagrams.py`)
- `tests/` — 18 unit + 500-trial Monte Carlo finite-sample guarantee verification tests
- `reports/` — Full verified experiment reports ([scaled_10usd_report.md](reports/scaled_10usd_report.md), [pilot_5usd_report.md](reports/pilot_5usd_report.md))
- `results/` — Complete 200-split CSV/JSON tables and publication-grade PNG figures (`pilot_5usd/`, `scale_10usd/`)

## Quickstart & Reproduction

```bash
# 1. Install dependencies
uv sync --extra dev

# 2. Run automated unit + 500-trial Monte Carlo guarantee tests (18/18 passing)
uv run pytest -v

# 3. Configure API keys in .env (never committed)
#    OPENROUTER_API_KEY=...
#    VAST_API_KEY=...

# 4. Prepare anti-leakage prompt-grouped datasets (PKU-SafeRLHF-QA + RewardBench 2)
uv run python scripts/01_prepare_data.py --config configs/scale_10usd.yaml

# 5. Run Tier-1 open-weight judges on Vast.ai vLLM (auto-provisions & auto-destroys)
uv run python scripts/02_run_vast_judges.py --config configs/scale_10usd.yaml
uv run python scripts/02_run_vast_judges.py --config configs/scale_10usd.yaml \
  --model Qwen/Qwen3-4B --judge-prefix vast_tier1_qwen3_4b --modes direct
uv run python scripts/02_run_vast_judges.py --config configs/scale_10usd.yaml \
  --model Qwen/Qwen3-14B --judge-prefix vast_tier1_qwen3_14b --modes direct --min-vram-mb 40000

# 6. Run Tier-2 escalation & multi-expert panel on OpenRouter (SQLite cached + USD capped)
uv run python scripts/03_run_openrouter_judges.py --config configs/scale_10usd.yaml

# 7. Evaluate B1-B9 & P1-P3 across 200 splits and generate all benchmark figures
uv run python scripts/04_evaluate_and_plot.py --config configs/scale_10usd.yaml

# 8. Evaluate 4-point model-size scaling law (4B -> 235B) & render architecture/scaling diagrams
uv run python scripts/05_scale_and_diagrams.py --config configs/scale_10usd.yaml --n-splits 80
```

## License

This repository is licensed under the **Apache License 2.0** — see [LICENSE](LICENSE) and [NOTICE](NOTICE) for details.

- **Code & Framework (`src/`, `scripts/`, `configs/`, `tests/`)**: [Apache-2.0](LICENSE) (permissive open-source license with explicit patent grant and attribution preservation).
- **Third-Party Benchmarks & Style Files**: External evaluation datasets (`PKU-SafeRLHF-QA`, `RewardBench 2`) and official ICML 2026 LaTeX style files (`paper/icml2026.sty`, `icml2026.bst`) remain governed by their respective upstream licenses.

