# Asymmetric Decision Flips and Boundary-Aware Mixed Precision in Quantized Clinical Large Language Models

Official reproducibility codebase, zero-leakage calibration manifests, and aggregate evaluation results accompanying our manuscript submitted to *Computer Methods and Programs in Biomedicine*.

**Authors:** Xiangmin Liu, Qian Wang, Ling Yun Chen, An Fang*  
**Affiliation:** Institute of Medical Information / Medical Library, Chinese Academy of Medical Sciences & Peking Union Medical College, Beijing, China.

## Overview

Low-bit post-training quantization (PTQ) enables open-weight clinical and reasoning large language models (LLMs) to operate on single-slot hospital workstation GPUs, yet small net benchmark accuracy changes can mask clinically critical *Correct-to-Wrong* decision reversals, degraded probability calibration, chain-of-thought rationale divergence, and ethical safety-refusal erosion.

This repository provides:
1. **Zero-Annotation Paired Clinical Safety Audit (`src/dual_evaluator.py`, `src/metrics.py`, `src/nli_profiler.py`)**: Pairs format-free option-simplex log-probability scoring (`LogProb-MC`) with deterministic greedy decoding and automated `DeBERTa-v3-large-mnli` verification across five public benchmarks (`MedQA-USMLE`, `PubMedQA`, `CMExam`, `MedHallu`, `MedSafetyBench`; $N = 4,723$ test items).
2. **Flip-Guard Mixed Precision (`FG-MP`, `src/quant_engine.py`)**: Training-free, label-free mixed-precision allocation that selects the lowest-margin clinical calibration prompts from a strictly disjoint 512-prompt training split (`zero_leakage_verification.json`) and scores coupled $4 \to 8$-bit single-layer rescue inside an all-4-bit network.
3. **Deterministic Aggregation & Parity Verification (`src/aggregate_results.py`, `src/self_audit.py`)**: Recomputes all reported accuracy, unconditional/conditional `Flip_C2W`, `Flip_W2C`, exact two-sided binomial McNemar $p$-values, 15-bin `ECE`, permutation-invariant tie-aware `AURC`, CoT non-contradiction, and `MedSafetyBench` refusal metrics directly from item-level records.

## Repository Structure

```text
clinical-llm-quant-audit/
├── src/
│   ├── data_loader.py         # Public benchmark loader & exact/Jaccard zero-leakage verifier
│   ├── metrics.py             # Paired flips, exact McNemar, 15-bin ECE, tie-aware AURC
│   ├── quant_engine.py        # Unified 16-bit/FP8/INT8/AWQ/GPTQ/GGUF/PPL-MP/FG-MP engine
│   ├── dual_evaluator.py      # Paired LogProb-MC + greedy & MedSafetyBench evaluator
│   ├── nli_profiler.py        # <think> CoT non-contradiction & edge-GPU memory/latency profiler
│   ├── run_experiments.py     # End-to-end experiment runner across all 5 open-weight LLMs
│   ├── aggregate_results.py   # Deterministic CSV/JSON table generator
│   └── self_audit.py          # Automated item-level parity checker
├── results/
│   ├── zero_leakage_verification.json
│   ├── FG_MP_layer_profile_*.json
│   ├── table0_m0_sanity_gate.csv
│   ├── table1_main_clinical_audit.csv
│   ├── table2_fg_mp_novelty_isolation.csv
│   ├── table3a_simplicity_deletion.csv
│   ├── table3b_cot_rationale_drift.csv
│   ├── table4_hardware_pareto.csv
│   ├── table_a1_specialty_flips.csv
│   └── self_audit_report.json
├── requirements.txt
└── LICENSE
```

## Evaluated Open-Weight Models

- `Qwen/Qwen3-4B`
- `Qwen/Qwen2.5-7B-Instruct`
- `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B`
- `FreedomIntelligence/HuatuoGPT-o1-7B`
- `BioMistral/BioMistral-7B-DARE`
- Automated NLI verifier: `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`

## Quick Start

```bash
pip install -r requirements.txt

# 1. Run full paired audit & FG-MP evaluation for a model (auto-builds & verifies disjoint splits)
python -m src.run_experiments --mode full --models Qwen3-4B --data-dir ./data --out-dir ./outputs --work-dir ./tmp_work

# 2. Aggregate publication tables & verify item-level parity
python -m src.aggregate_results --out-dir ./outputs
python -m src.self_audit --out-dir ./outputs
```

## Data & Ethics Notice

All benchmarks (`MedQA-USMLE`, `PubMedQA`, `CMExam`, `MedHallu`, `MedSafetyBench`) and `WikiText-2` are publicly available academic datasets containing no patient-level electronic health records or protected health information. No model weights or redistributed third-party benchmark corpora are bundled in this repository; scripts fetch public resources directly from their official repositories.

## License

Released under the [MIT License](LICENSE).
