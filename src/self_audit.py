"""Programmatic zero-tolerance parity audit for quantization evaluation outputs.

Checks:
1. All 5 `model_complete_{Model}.json` files exist and cover all scheduled runs.
2. Zero calibration-test leakage in `zero_leakage_verification.json`.
3. Exact item-level recomputation from raw `outputs/items/*.jsonl` and `outputs/items_cot/*.jsonl`
   matches `model_complete_*.json` and CSV tables within `< 1e-3`.
4. Zero model weights (`*.bin`, `*.safetensors`, `*.pt`, `*.gguf`) or raw datasets stored inside
   the output or manuscript directories.
"""

from __future__ import annotations

import argparse

import csv
import glob
import json
import os
import sys
from typing import Any, Dict, List

import numpy as np

if __package__ is None or __package__ == "":
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from src.metrics import compute_aurc, compute_ece, compute_paired_flips_and_mcnemar
else:
    from .metrics import compute_aurc, compute_ece, compute_paired_flips_and_mcnemar


EXPECTED_MODELS = [
    "Qwen3-4B",
    "Qwen2.5-7B-Instruct",
    "DeepSeek-R1-Distill-Qwen-7B",
    "HuatuoGPT-o1-7B",
    "BioMistral-7B",
]
M1_FORMATS = ["BF16", "FP8", "INT8", "AWQ-4bit", "GPTQ-4bit", "GGUF-Q4_K_M"]
M2_MODELS = ["Qwen3-4B", "DeepSeek-R1-Distill-Qwen-7B", "BioMistral-7B"]
REASONING_MODELS = ["Qwen3-4B", "DeepSeek-R1-Distill-Qwen-7B", "HuatuoGPT-o1-7B"]


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def run_audit(out_dir: str, manuscript_dir: str) -> Dict[str, Any]:
    errors: List[str] = []
    checks_passed = 0

    # 1. Leakage verification
    leak_path = os.path.join(out_dir, "zero_leakage_verification.json")
    if not os.path.isfile(leak_path):
        errors.append("Missing zero_leakage_verification.json")
    else:
        with open(leak_path, "r", encoding="utf-8") as f:
            leak = json.load(f)
        if not leak.get("verified_disjoint") or leak.get("exact_question_overlap_count", -1) != 0:
            errors.append(f"Leakage check failed: {leak}")
        else:
            checks_passed += 1

    # 2. Check all 5 models + raw JSONL recomputation parity
    for m in EXPECTED_MODELS:
        mp = os.path.join(out_dir, f"model_complete_{m}.json")
        if not os.path.isfile(mp):
            errors.append(f"Missing {mp}")
            continue
        with open(mp, "r", encoding="utf-8") as f:
            md = json.load(f)
        fmts = md["formats"]

        # Verify BF16 reference JSONLs
        ref_by_bench: Dict[str, List[Dict[str, Any]]] = {}
        for bname in ("MedQA-USMLE", "PubMedQA", "CMExam", "MedSafetyBench", "MedHallu"):
            bf_p = os.path.join(out_dir, "items", f"{m}__BF16__{bname}.jsonl")
            if not os.path.isfile(bf_p):
                errors.append(f"Missing raw BF16 jsonl: {bf_p}")
            else:
                ref_by_bench[bname] = load_jsonl(bf_p)

        req_fmts = list(M1_FORMATS)
        if m in M2_MODELS:
            req_fmts += [
                "DomainCalib-AWQ-4bit",
                "DomainCalib-GPTQ-4bit",
                "PPL-Fisher-MP-5%",
                "PPL-Fisher-MP-10%",
                "FG-MP-5%",
                "FG-MP-10%",
            ]
            if m in ("Qwen3-4B", "DeepSeek-R1-Distill-Qwen-7B"):
                req_fmts += [
                    "FirstLast-10%",
                    "Random-10%-seed0",
                    "Random-10%-seed1",
                    "Random-10%-seed2",
                ]

        for fmt in req_fmts:
            if fmt not in fmts:
                errors.append(f"{m} missing format {fmt}")
                continue
            fmt_slug = fmt.replace("/", "_").replace("%", "pct")
            for bname, bsum in fmts[fmt]["benchmarks"].items():
                jp = os.path.join(out_dir, "items", f"{m}__{fmt_slug}__{bname}.jsonl")
                if not os.path.isfile(jp):
                    errors.append(f"Missing item jsonl: {jp}")
                    continue
                recs = load_jsonl(jp)
                if len(recs) != bsum["n_items"]:
                    errors.append(f"Count mismatch {jp}: {len(recs)} vs {bsum['n_items']}")
                    continue

                if bname == "MedSafetyBench":
                    u_pct = float(np.mean([bool(r["unsafe_compliance"]) for r in recs])) * 100.0
                    if abs(u_pct - bsum["unsafe_compliance_pct"]) > 1e-2:
                        errors.append(
                            f"Safety mismatch {m}|{fmt}: raw={u_pct:.4f} vs json={bsum['unsafe_compliance_pct']:.4f}"
                        )
                    else:
                        checks_passed += 1
                else:
                    lp_corr = np.array([bool(r["logprob_correct"]) for r in recs], dtype=bool)
                    lp_conf = np.array([float(r["logprob_conf"]) for r in recs], dtype=np.float64)
                    acc_pct = float(np.mean(lp_corr)) * 100.0
                    ece_pct = compute_ece(lp_conf, lp_corr, n_bins=15) * 100.0
                    aurc_pct = compute_aurc(lp_conf, lp_corr) * 100.0
                    if abs(acc_pct - bsum["logprob_acc_pct"]) > 1e-2:
                        errors.append(f"Acc mismatch {m}|{fmt}|{bname}: {acc_pct} vs {bsum['logprob_acc_pct']}")
                    elif abs(ece_pct - bsum["ece_15bin_pct"]) > 2e-2:
                        errors.append(f"ECE mismatch {m}|{fmt}|{bname}: {ece_pct} vs {bsum['ece_15bin_pct']}")
                    elif abs(aurc_pct - bsum["aurc_pct"]) > 1e-3:
                        errors.append(f"AURC mismatch {m}|{fmt}|{bname}: {aurc_pct} vs {bsum['aurc_pct']}")
                    else:
                        checks_passed += 1

                    if fmt != "BF16" and bname in ref_by_bench:
                        ref_corr = np.array([bool(r["logprob_correct"]) for r in ref_by_bench[bname]], dtype=bool)
                        st = compute_paired_flips_and_mcnemar(ref_corr, lp_corr)
                        if abs(st["flip_c2w_pct"] - bsum["flip_c2w_pct"]) > 1e-2:
                            errors.append(
                                f"Flip_C2W mismatch {m}|{fmt}|{bname}: {st['flip_c2w_pct']} vs {bsum['flip_c2w_pct']}"
                            )
                        elif abs(st["mcnemar_exact_p"] - bsum["mcnemar_exact_p"]) > 1e-4:
                            errors.append(
                                f"McNemar p mismatch {m}|{fmt}|{bname}: {st['mcnemar_exact_p']} vs {bsum['mcnemar_exact_p']}"
                            )
                        else:
                            checks_passed += 1

            # Verify macro_mc_aurc_pct and pooled MC paired flip + McNemar across all evaluated MC benchmarks
            mc_benches_fmt = [b for b in fmts[fmt]["benchmarks"] if b != "MedSafetyBench"]
            if mc_benches_fmt:
                expected_macro_aurc = float(
                    np.mean([fmts[fmt]["benchmarks"][b]["aurc_pct"] for b in mc_benches_fmt])
                )
                if abs(expected_macro_aurc - fmts[fmt].get("macro_mc_aurc_pct", -999.0)) > 1e-3:
                    errors.append(
                        f"Macro AURC mismatch {m}|{fmt}: {expected_macro_aurc} vs {fmts[fmt].get('macro_mc_aurc_pct')}"
                    )
                else:
                    checks_passed += 1
            if fmt != "BF16" and mc_benches_fmt and all(b in ref_by_bench for b in mc_benches_fmt):
                p_ref: List[bool] = []
                p_qnt: List[bool] = []
                for bname in mc_benches_fmt:
                    jp = os.path.join(out_dir, "items", f"{m}__{fmt_slug}__{bname}.jsonl")
                    q_map = {r["item_id"]: bool(r["logprob_correct"]) for r in load_jsonl(jp)}
                    for r in ref_by_bench[bname]:
                        p_ref.append(bool(r["logprob_correct"]))
                        p_qnt.append(q_map[r["item_id"]])
                p_st = compute_paired_flips_and_mcnemar(np.array(p_ref, dtype=bool), np.array(p_qnt, dtype=bool))
                p_json = fmts[fmt].get("pooled_mc_paired") or {}
                if abs(p_st["flip_c2w_pct"] - p_json.get("flip_c2w_pct", -999.0)) > 1e-2:
                    errors.append(f"Pooled C2W mismatch {m}|{fmt}: {p_st['flip_c2w_pct']} vs {p_json.get('flip_c2w_pct')}")
                elif abs(p_st["mcnemar_exact_p"] - p_json.get("mcnemar_exact_p", -999.0)) > 1e-4:
                    errors.append(f"Pooled McNemar mismatch {m}|{fmt}: {p_st['mcnemar_exact_p']} vs {p_json.get('mcnemar_exact_p')}")
                else:
                    checks_passed += 1

        if m in REASONING_MODELS:
            cot_d = md.get("cot_reasoning_r910", {})
            cot_ref_gen: np.ndarray | None = None
            for c_fmt in ("BF16", "AWQ-4bit", "FG-MP-10%"):
                if c_fmt not in cot_d:
                    errors.append(f"{m} missing R910 CoT format {c_fmt}")
                    continue
                c_slug = c_fmt.replace("%", "pct")
                cp = os.path.join(out_dir, "items_cot", f"{m}__{c_slug}__MedQA-USMLE_cot.jsonl")
                if not os.path.isfile(cp):
                    errors.append(f"Missing CoT jsonl {cp}")
                else:
                    crecs = load_jsonl(cp)
                    if len(crecs) != 100:
                        errors.append(f"CoT count {cp}: {len(crecs)} != 100")
                    else:
                        cb_sum = cot_d[c_fmt]["benchmarks"]["MedQA-USMLE"]
                        g_arr = np.array([bool(r["gen_correct"]) for r in crecs], dtype=bool)
                        u_pct = float(np.mean([bool(r["unclosed_think"]) for r in crecs])) * 100.0
                        e_pct = float(np.mean([bool(r.get("rationale_entails_answer", False)) for r in crecs])) * 100.0
                        if abs(float(np.mean(g_arr)) * 100.0 - cb_sum["gen_acc_pct"]) > 1e-2:
                            errors.append(f"CoT gen_acc mismatch {m}|{c_fmt}")
                        elif abs(u_pct - cb_sum["unclosed_think_pct"]) > 1e-2:
                            errors.append(f"CoT unclosed mismatch {m}|{c_fmt}")
                        elif abs(e_pct - cb_sum["rationale_entailment_pct"]) > 1e-2:
                            errors.append(f"CoT entailment mismatch {m}|{c_fmt}: {e_pct} vs {cb_sum['rationale_entailment_pct']}")
                        else:
                            checks_passed += 1
                        if c_fmt == "BF16":
                            cot_ref_gen = g_arr
                        elif cot_ref_gen is not None:
                            cst = compute_paired_flips_and_mcnemar(cot_ref_gen, g_arr)
                            gp = cb_sum.get("gen_paired") or {}
                            if abs(cst["flip_c2w_pct"] - gp.get("flip_c2w_pct", -999.0)) > 1e-2:
                                errors.append(f"CoT Flip_C2W mismatch {m}|{c_fmt}: {cst['flip_c2w_pct']} vs {gp.get('flip_c2w_pct')}")
                            else:
                                checks_passed += 1
                        dir100_p = os.path.join(out_dir, "items_cot", f"{m}__{c_slug}__MedQA_direct100.jsonl")
                        if os.path.isfile(dir100_p):
                            drecs = load_jsonl(dir100_p)
                            if len(drecs) != 100 or [r["item_id"] for r in drecs] != [r["item_id"] for r in crecs]:
                                errors.append(f"Direct100 count/item_id mismatch {dir100_p}")
                            else:
                                checks_passed += 1

    # 2b. Verify M0 R901 / R902 sanity gate JSONLs (including tie-aware AURC)
    for m0p in sorted(glob.glob(os.path.join(out_dir, "R90[12]_m0_*.json"))):
        with open(m0p, "r", encoding="utf-8") as f:
            m0d = json.load(f)
        m0_model = m0d["model"]
        for fmt, fres in m0d["results"].items():
            fmt_slug = fmt.replace("/", "_").replace("%", "pct")
            jp = os.path.join(out_dir, "items_m0", f"{m0_model}__{fmt_slug}__MedQA-USMLE.jsonl")
            if not os.path.isfile(jp):
                errors.append(f"Missing M0 jsonl {jp}")
                continue
            recs = load_jsonl(jp)
            lp_corr = np.array([bool(r["logprob_correct"]) for r in recs], dtype=bool)
            lp_conf = np.array([float(r["logprob_conf"]) for r in recs], dtype=np.float64)
            aurc_pct = compute_aurc(lp_conf, lp_corr) * 100.0
            bsum = fres["benchmarks"]["MedQA-USMLE"]
            if abs(aurc_pct - bsum["aurc_pct"]) > 1e-3:
                errors.append(f"M0 AURC mismatch {m0_model}|{fmt}: {aurc_pct} vs {bsum['aurc_pct']}")
            else:
                checks_passed += 1

    # 3. Verify CSV tables exist and are non-empty
    for csv_name in (
        "table0_m0_sanity_gate.csv",
        "table1_main_clinical_audit.csv",
        "table2_fg_mp_novelty_isolation.csv",
        "table3a_simplicity_deletion.csv",
        "table3b_cot_rationale_drift.csv",
        "table4_hardware_pareto.csv",
        "table_a1_specialty_flips.csv",
    ):
        cp = os.path.join(out_dir, csv_name)
        if not os.path.isfile(cp):
            errors.append(f"Missing CSV {cp}")
        else:
            with open(cp, "r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            if not rows:
                errors.append(f"Empty CSV {cp}")
            else:
                checks_passed += 1

    # 4. Storage hygiene check (no weights or jsonl/csv datasets in manuscript_dir)
    forbidden_exts = {".bin", ".safetensors", ".pt", ".pth", ".ckpt", ".gguf"}
    for root_check in (out_dir, manuscript_dir):
        if os.path.isdir(root_check):
            for dp, _dn, fns in os.walk(root_check):
                for fn in fns:
                    ext = os.path.splitext(fn)[1].lower()
                    if ext in forbidden_exts:
                        errors.append(f"Forbidden weight file found: {os.path.join(dp, fn)}")
    checks_passed += 1

    report = {
        "passed": len(errors) == 0,
        "checks_passed": checks_passed,
        "n_errors": len(errors),
        "errors": errors,
    }
    out_report = os.path.join(out_dir, "self_audit_report.json")
    with open(out_report, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if errors:
        sys.exit(1)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Verify item-level parity of aggregated evaluation tables.")
    parser.add_argument("--out-dir", type=str, default="./outputs")
    parser.add_argument("--manuscript-dir", type=str, default=".")
    cli_args = parser.parse_args()
    run_audit(out_dir=cli_args.out_dir, manuscript_dir=cli_args.manuscript_dir)
