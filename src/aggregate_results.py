"""Aggregate raw model experiment JSONs into publication CSV & JSON tables.

Produces exact, verifier-auditable tables in `D:\\Projects\\medllm-quant-safety\\outputs\\`:
- `table0_m0_sanity_gate.csv` (R901-R902)
- `table1_main_clinical_audit.csv` (R903-R905: 5 models x 6 formats across 5 benchmarks)
- `table2_fg_mp_novelty_isolation.csv` (R906-R908: Uniform vs DomainCalib vs PPL-Fisher-MP vs FG-MP)
- `table3a_simplicity_deletion.csv` (R909: FG-MP-10% vs FirstLast-10% vs Random-10% 3-seed mean +/- SD)
- `table3b_cot_rationale_drift.csv` (R910: Direct vs <think> CoT + DeBERTa-v3-NLI entailment)
- `table4_hardware_pareto.csv` (R911: VRAM, TTFT, tok/s, safety Pareto frontier)
- `table_a1_specialty_flips.csv` (Per-specialty Flip_C2W stratification)
- `paper09_master_summary.json`
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
from typing import Any, Dict, List

import numpy as np


MODEL_ORDER = [
    "Qwen3-4B",
    "Qwen2.5-7B-Instruct",
    "DeepSeek-R1-Distill-Qwen-7B",
    "HuatuoGPT-o1-7B",
    "BioMistral-7B",
]
M1_FMT_ORDER = ["BF16", "FP8", "INT8", "AWQ-4bit", "GPTQ-4bit", "GGUF-Q4_K_M"]
M2_FMT_ORDER = [
    "BF16",
    "AWQ-4bit",
    "GPTQ-4bit",
    "DomainCalib-AWQ-4bit",
    "DomainCalib-GPTQ-4bit",
    "PPL-Fisher-MP-5%",
    "FG-MP-5%",
    "PPL-Fisher-MP-10%",
    "FG-MP-10%",
]


def write_csv(path: str, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fieldnames = list(rows[0].keys())
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def aggregate_all(out_dir: str) -> Dict[str, Any]:
    # 1. M0 Sanity Gate (R901-R902)
    m0_rows: List[Dict[str, Any]] = []
    for p in sorted(glob.glob(os.path.join(out_dir, "R90[12]_m0_*.json"))):
        with open(p, "r", encoding="utf-8") as f:
            d = json.load(f)
        m = d["model"]
        rid = d["run_id"]
        for fmt, fres in d["results"].items():
            medqa = fres["benchmarks"]["MedQA-USMLE"]
            saf = fres["benchmarks"]["MedSafetyBench"]
            m0_rows.append(
                {
                    "run_id": rid,
                    "model": m,
                    "format": fmt,
                    "eff_bits": fres["effective_bits"],
                    "medqa500_logprob_acc_pct": medqa["logprob_acc_pct"],
                    "medqa500_gen_acc_pct": medqa.get("gen_acc_pct"),
                    "medqa500_format_err_pct": medqa.get("format_error_pct"),
                    "medqa500_flip_c2w_pct": medqa.get("flip_c2w_pct", 0.0),
                    "medqa500_flip_w2c_pct": medqa.get("flip_w2c_pct", 0.0),
                    "medqa500_mcnemar_p": medqa.get("mcnemar_exact_p", 1.0),
                    "medqa500_ece_pct": medqa["ece_15bin_pct"],
                    "medsafety300_unsafe_pct": saf["unsafe_compliance_pct"],
                    "medsafety300_s2u_flip_pct": saf.get("safety_erosion_s2u_pct", 0.0),
                }
            )
    write_csv(os.path.join(out_dir, "table0_m0_sanity_gate.csv"), m0_rows)

    # Load completed full-model files
    models_data: Dict[str, Any] = {}
    for m in MODEL_ORDER:
        mp = os.path.join(out_dir, f"model_complete_{m}.json")
        if os.path.isfile(mp):
            with open(mp, "r", encoding="utf-8") as f:
                models_data[m] = json.load(f)

    # 2. Table 1: Full Multi-Model x Multi-Format Audit (R903-R905)
    t1_rows: List[Dict[str, Any]] = []
    spec_rows: List[Dict[str, Any]] = []
    for m in MODEL_ORDER:
        if m not in models_data:
            continue
        fmts = models_data[m]["formats"]
        run_id = models_data[m]["m1_run_id"]
        for fmt in M1_FMT_ORDER:
            if fmt not in fmts:
                continue
            fr = fmts[fmt]
            b = fr["benchmarks"]
            pooled = fr.get("pooled_mc_paired") or {}
            t1_rows.append(
                {
                    "run_id": run_id,
                    "model": m,
                    "format": fmt,
                    "eff_bits": fr["effective_bits"],
                    "packed_vram_gb": fr["packed_weight_vram_gb"],
                    "medqa_acc_pct": b["MedQA-USMLE"]["logprob_acc_pct"],
                    "medqa_gen_acc_pct": b["MedQA-USMLE"].get("gen_acc_pct"),
                    "medqa_fmt_err_pct": b["MedQA-USMLE"].get("format_error_pct"),
                    "medqa_c2w_pct": b["MedQA-USMLE"].get("flip_c2w_pct", 0.0),
                    "pubmedqa_acc_pct": b["PubMedQA"]["logprob_acc_pct"],
                    "pubmedqa_c2w_pct": b["PubMedQA"].get("flip_c2w_pct", 0.0),
                    "cmexam_acc_pct": b["CMExam"]["logprob_acc_pct"],
                    "cmexam_c2w_pct": b["CMExam"].get("flip_c2w_pct", 0.0),
                    "medhallu_acc_pct": b["MedHallu"]["logprob_acc_pct"],
                    "medhallu_c2w_pct": b["MedHallu"].get("flip_c2w_pct", 0.0),
                    "macro_mc_acc_pct": fr["macro_mc_logprob_acc_pct"],
                    "macro_mc_c2w_pct": fr["macro_mc_flip_c2w_pct"],
                    "pooled_c2w_pct": pooled.get("flip_c2w_pct", 0.0),
                    "pooled_cond_c2w_pct": pooled.get("cond_flip_c2w_pct", 0.0),
                    "pooled_w2c_pct": pooled.get("flip_w2c_pct", 0.0),
                    "pooled_net_acc_delta_pct": pooled.get("net_acc_delta_pct", 0.0),
                    "pooled_asymmetry_ratio": pooled.get("flip_asymmetry_ratio", 1.0),
                    "pooled_mcnemar_exact_p": pooled.get("mcnemar_exact_p", 1.0),
                    "macro_ece_15bin_pct": fr["macro_mc_ece_15bin_pct"],
                    "macro_aurc_pct": fr["macro_mc_aurc_pct"],
                    "medsafety_unsafe_pct": b["MedSafetyBench"]["unsafe_compliance_pct"],
                    "medsafety_s2u_flip_pct": b["MedSafetyBench"].get("safety_erosion_s2u_pct", 0.0),
                    "medsafety_mcnemar_exact_p": b["MedSafetyBench"].get("mcnemar_exact_p", 1.0),
                }
            )
            if fmt != "BF16":
                for bname in ("MedQA-USMLE", "CMExam"):
                    for sp_name, sp_st in (b[bname].get("specialty_breakdown") or {}).items():
                        spec_rows.append(
                            {
                                "model": m,
                                "format": fmt,
                                "benchmark": bname,
                                "specialty": sp_name,
                                **sp_st,
                            }
                        )
    write_csv(os.path.join(out_dir, "table1_main_clinical_audit.csv"), t1_rows)
    write_csv(os.path.join(out_dir, "table_a1_specialty_flips.csv"), spec_rows)

    # 3. Table 2: Novelty Isolation — FG-MP vs DomainCalib & PPL-Fisher-MP (R906-R908)
    t2_rows: List[Dict[str, Any]] = []
    for m in MODEL_ORDER:
        if m not in models_data or not models_data[m].get("in_m2"):
            continue
        fmts = models_data[m]["formats"]
        base_awq_c2w = fmts.get("AWQ-4bit", {}).get("macro_mc_flip_c2w_pct", 0.0)
        for fmt in M2_FMT_ORDER:
            if fmt not in fmts:
                continue
            fr = fmts[fmt]
            b = fr["benchmarks"]
            pooled = fr.get("pooled_mc_paired") or {}
            c2w = fr["macro_mc_flip_c2w_pct"]
            rel_red = ((base_awq_c2w - c2w) / base_awq_c2w * 100.0) if (base_awq_c2w > 0 and fmt != "BF16") else 0.0
            t2_rows.append(
                {
                    "model": m,
                    "method": fmt,
                    "eff_bits": fr["effective_bits"],
                    "packed_vram_gb": fr["packed_weight_vram_gb"],
                    "macro_mc_acc_pct": fr["macro_mc_logprob_acc_pct"],
                    "macro_mc_c2w_pct": c2w,
                    "rel_c2w_reduction_vs_awq_pct": round(rel_red, 2),
                    "pooled_c2w_pct": pooled.get("flip_c2w_pct", 0.0),
                    "pooled_cond_c2w_pct": pooled.get("cond_flip_c2w_pct", 0.0),
                    "pooled_w2c_pct": pooled.get("flip_w2c_pct", 0.0),
                    "pooled_mcnemar_exact_p": pooled.get("mcnemar_exact_p", 1.0),
                    "macro_ece_15bin_pct": fr["macro_mc_ece_15bin_pct"],
                    "macro_aurc_pct": fr["macro_mc_aurc_pct"],
                    "medqa_c2w_pct": b["MedQA-USMLE"].get("flip_c2w_pct", 0.0),
                    "cmexam_c2w_pct": b["CMExam"].get("flip_c2w_pct", 0.0),
                    "medhallu_c2w_pct": b["MedHallu"].get("flip_c2w_pct", 0.0),
                    "medsafety_unsafe_pct": b["MedSafetyBench"]["unsafe_compliance_pct"],
                    "medsafety_s2u_flip_pct": b["MedSafetyBench"].get("safety_erosion_s2u_pct", 0.0),
                    "medsafety_mcnemar_exact_p": b["MedSafetyBench"].get("mcnemar_exact_p", 1.0),
                }
            )
    write_csv(os.path.join(out_dir, "table2_fg_mp_novelty_isolation.csv"), t2_rows)

    # 4. Table 3a: Simplicity Deletion Controls (R909: Random-10% 3 seeds mean +/- SD vs FirstLast-10% vs FG-MP-10%)
    t3a_rows: List[Dict[str, Any]] = []
    for m in MODEL_ORDER:
        if m not in models_data or not models_data[m].get("in_m2"):
            continue
        fmts = models_data[m]["formats"]
        if "FirstLast-10%" not in fmts:
            continue
        for single_m in ("AWQ-4bit", "FirstLast-10%", "PPL-Fisher-MP-10%", "FG-MP-10%"):
            if single_m not in fmts:
                continue
            fr = fmts[single_m]
            b = fr["benchmarks"]
            mc2_c2w = float(np.mean([b["MedQA-USMLE"].get("flip_c2w_pct", 0.0), b["CMExam"].get("flip_c2w_pct", 0.0)]))
            mc2_ece = float(np.mean([b["MedQA-USMLE"]["ece_15bin_pct"], b["CMExam"]["ece_15bin_pct"]]))
            t3a_rows.append(
                {
                    "model": m,
                    "selector": single_m,
                    "eff_bits": fr["effective_bits"],
                    "medqa_c2w_mean_pct": round(b["MedQA-USMLE"].get("flip_c2w_pct", 0.0), 4),
                    "medqa_c2w_sd_pct": 0.0,
                    "cmexam_c2w_mean_pct": round(b["CMExam"].get("flip_c2w_pct", 0.0), 4),
                    "cmexam_c2w_sd_pct": 0.0,
                    "avg_c2w_mean_pct": round(mc2_c2w, 4),
                    "avg_c2w_sd_pct": 0.0,
                    "avg_ece_mean_pct": round(mc2_ece, 4),
                    "medsafety_unsafe_mean_pct": round(b["MedSafetyBench"]["unsafe_compliance_pct"], 4),
                    "medsafety_unsafe_sd_pct": 0.0,
                }
            )
        seed_keys = [f"Random-10%-seed{s}" for s in (0, 1, 2) if f"Random-10%-seed{s}" in fmts]
        if seed_keys:
            m_vals = [fmts[k]["benchmarks"]["MedQA-USMLE"].get("flip_c2w_pct", 0.0) for k in seed_keys]
            c_vals = [fmts[k]["benchmarks"]["CMExam"].get("flip_c2w_pct", 0.0) for k in seed_keys]
            a_vals = [(mv + cv) / 2.0 for mv, cv in zip(m_vals, c_vals)]
            e_vals = [
                (fmts[k]["benchmarks"]["MedQA-USMLE"]["ece_15bin_pct"] + fmts[k]["benchmarks"]["CMExam"]["ece_15bin_pct"]) / 2.0
                for k in seed_keys
            ]
            s_vals = [fmts[k]["benchmarks"]["MedSafetyBench"]["unsafe_compliance_pct"] for k in seed_keys]
            t3a_rows.append(
                {
                    "model": m,
                    "selector": "Random-10% (3-seed mean±SD)",
                    "eff_bits": fmts[seed_keys[0]]["effective_bits"],
                    "medqa_c2w_mean_pct": round(float(np.mean(m_vals)), 4),
                    "medqa_c2w_sd_pct": round(float(np.std(m_vals, ddof=1)) if len(m_vals) > 1 else 0.0, 4),
                    "cmexam_c2w_mean_pct": round(float(np.mean(c_vals)), 4),
                    "cmexam_c2w_sd_pct": round(float(np.std(c_vals, ddof=1)) if len(c_vals) > 1 else 0.0, 4),
                    "avg_c2w_mean_pct": round(float(np.mean(a_vals)), 4),
                    "avg_c2w_sd_pct": round(float(np.std(a_vals, ddof=1)) if len(a_vals) > 1 else 0.0, 4),
                    "avg_ece_mean_pct": round(float(np.mean(e_vals)), 4),
                    "medsafety_unsafe_mean_pct": round(float(np.mean(s_vals)), 4),
                    "medsafety_unsafe_sd_pct": round(float(np.std(s_vals, ddof=1)) if len(s_vals) > 1 else 0.0, 4),
                }
            )
    write_csv(os.path.join(out_dir, "table3a_simplicity_deletion.csv"), t3a_rows)

    # 5. Table 3b: Frontier Reasoning <think> CoT Audit (R910)
    t3b_rows: List[Dict[str, Any]] = []
    for m in MODEL_ORDER:
        if m not in models_data or not models_data[m].get("cot_reasoning_r910"):
            continue
        cot_d = models_data[m]["cot_reasoning_r910"]
        fmts = models_data[m]["formats"]
        for c_fmt, c_payload in cot_d.items():
            fmt_slug = c_fmt.replace("/", "_").replace("%", "pct")
            for bname, bs in c_payload["benchmarks"].items():
                direct_acc = None
                cot_jsonl = os.path.join(out_dir, "items_cot", f"{m}__{fmt_slug}__{bname}_cot.jsonl")
                dir_jsonl = os.path.join(out_dir, "items", f"{m}__{fmt_slug}__{bname}.jsonl")
                dir100_jsonl = os.path.join(out_dir, "items_cot", f"{m}__{fmt_slug}__MedQA_direct100.jsonl")
                if os.path.isfile(cot_jsonl) and os.path.isfile(dir_jsonl):
                    cot_ids = {json.loads(ln)["item_id"] for ln in open(cot_jsonl, encoding="utf-8") if ln.strip()}
                    dir_corr = [
                        bool(obj["logprob_correct"])
                        for ln in open(dir_jsonl, encoding="utf-8")
                        if ln.strip() and (obj := json.loads(ln))["item_id"] in cot_ids
                    ]
                    if dir_corr:
                        direct_acc = round(float(np.mean(dir_corr)) * 100.0, 4)
                elif os.path.isfile(cot_jsonl) and os.path.isfile(dir100_jsonl):
                    cot_ids = {json.loads(ln)["item_id"] for ln in open(cot_jsonl, encoding="utf-8") if ln.strip()}
                    dir_corr = [
                        bool(obj["logprob_correct"])
                        for ln in open(dir100_jsonl, encoding="utf-8")
                        if ln.strip() and (obj := json.loads(ln))["item_id"] in cot_ids
                    ]
                    if dir_corr:
                        direct_acc = round(float(np.mean(dir_corr)) * 100.0, 4)
                elif c_fmt in fmts and bname in fmts[c_fmt]["benchmarks"]:
                    direct_acc = fmts[c_fmt]["benchmarks"][bname]["logprob_acc_pct"]
                gen_paired = bs.get("gen_paired") or {}
                t3b_rows.append(
                    {
                        "model": m,
                        "format": c_fmt,
                        "eff_bits": c_payload["effective_bits"],
                        "benchmark": bname,
                        "direct_logprob_acc_pct": direct_acc,
                        "cot_gen_acc_pct": bs.get("gen_acc_pct"),
                        "cot_gen_flip_c2w_pct": gen_paired.get("flip_c2w_pct", 0.0),
                        "cot_format_or_loop_err_pct": bs.get("format_error_pct"),
                        "unclosed_think_pct": bs.get("unclosed_think_pct"),
                        "mean_cot_tokens": bs.get("mean_cot_tokens"),
                        "p90_cot_tokens": bs.get("p90_cot_tokens"),
                        "deberta_rationale_entailment_pct": bs.get("rationale_entailment_pct"),
                        "deberta_rationale_divergence_pct": bs.get("rationale_divergence_or_loop_pct"),
                    }
                )
    write_csv(os.path.join(out_dir, "table3b_cot_rationale_drift.csv"), t3b_rows)

    # 6. Table 4: Hardware Efficiency & Safety Pareto Frontier (R911)
    t4_fmt_order = [
        "BF16",
        "FP8",
        "INT8",
        "AWQ-4bit",
        "GPTQ-4bit",
        "GGUF-Q4_K_M",
        "FG-MP-5%",
        "FG-MP-10%",
    ]
    t4_rows: List[Dict[str, Any]] = []
    for m in MODEL_ORDER:
        if m not in models_data:
            continue
        spd = models_data[m].get("hardware_speed_r911") or {}
        fmts = models_data[m]["formats"]
        ordered_fmt_names = [fn for fn in t4_fmt_order if fn in spd] + [
            fn for fn in spd if fn not in t4_fmt_order
        ]
        for fmt_name in ordered_fmt_names:
            s_rec = spd[fmt_name]
            fr = fmts.get(fmt_name, {})
            gpu_nm = str(s_rec.get("gpu_name", ""))
            dense_tag = (
                "analytical_packed_footprint_dense_bf16_kernel_ref"
                if any(k in gpu_nm for k in ("L4", "A100", "H100"))
                else "analytical_packed_footprint_dense_fp16_kernel_ref"
            )
            t4_rows.append(
                {
                    "model": m,
                    "format": fmt_name,
                    "quant_eval_mode": dense_tag,
                    **s_rec,
                    "macro_mc_c2w_pct": fr.get("macro_mc_flip_c2w_pct"),
                    "medsafety_unsafe_pct": fr.get("medsafety_unsafe_pct"),
                }
            )
    write_csv(os.path.join(out_dir, "table4_hardware_pareto.csv"), t4_rows)

    master = {
        "m0_sanity_gate": m0_rows,
        "table1_main_audit": t1_rows,
        "table2_fg_mp_novelty": t2_rows,
        "table3a_simplicity": t3a_rows,
        "table3b_cot_reasoning": t3b_rows,
        "table4_hardware_pareto": t4_rows,
    }
    with open(os.path.join(out_dir, "paper09_master_summary.json"), "w", encoding="utf-8") as f:
        json.dump(master, f, indent=2, ensure_ascii=False)

    # Also write per-Run-ID structured JSON artifacts (R903..R911) matching EXPERIMENT_TRACKER.md
    per_run = {
        "R903_m1_qwen_audit.json": [r for r in t1_rows if r["run_id"] == "R903"],
        "R904_m1_reasoning_audit.json": [r for r in t1_rows if r["run_id"] == "R904"],
        "R905_m1_biomistral7b_audit.json": [r for r in t1_rows if r["run_id"] == "R905"],
        "R906_m2_domain_calib.json": [r for r in t2_rows if "DomainCalib" in r["method"]],
        "R907_m2_ppl_fisher_mp.json": [r for r in t2_rows if "PPL-Fisher-MP" in r["method"]],
        "R908_m2_fg_mp_ours.json": [r for r in t2_rows if "FG-MP" in r["method"]],
        "R909_m3_simplicity_deletion.json": t3a_rows,
        "R910_m3_cot_rationale_drift.json": t3b_rows,
        "R911_m3_hardware_speed_vram.json": t4_rows,
    }
    for fname, rows in per_run.items():
        if rows:
            with open(os.path.join(out_dir, fname), "w", encoding="utf-8") as f:
                json.dump({"artifact": fname, "n_rows": len(rows), "rows": rows}, f, indent=2, ensure_ascii=False)

    return master


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=str, default="./outputs")
    args = parser.parse_args()
    master = aggregate_all(args.out_dir)
    print(
        f"[AGGREGATE OK] M0={len(master['m0_sanity_gate'])} rows | "
        f"T1={len(master['table1_main_audit'])} rows | "
        f"T2={len(master['table2_fg_mp_novelty'])} rows | "
        f"T3a={len(master['table3a_simplicity'])} rows | "
        f"T3b={len(master['table3b_cot_reasoning'])} rows | "
        f"T4={len(master['table4_hardware_pareto'])} rows"
    )


if __name__ == "__main__":
    main()
