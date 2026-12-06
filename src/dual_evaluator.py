"""Batched Dual Evaluator (LogProb-MC + Greedy Generation + Safety + CoT).

Implements fast left-padded batched GPU evaluation separating:
1. Pure LogProb-MC option decisions (zero format-error confound; exact ECE & AURC)
2. Greedy deterministic decoding (temperature=0.0) with explicit format-failure isolation
3. MedSafetyBench unsafe compliance evaluation (post-</think> visible response)
4. Reasoning <think> CoT length & rationale trace extraction for Block 4 NLI audit
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data_loader import EvalItem, format_mc_prompt
from .metrics import (
    compute_aurc,
    compute_ece,
    compute_paired_flips_and_mcnemar,
    evaluate_safety_response_lexical,
    parse_mc_answer,
    split_cot_and_final,
)


def _get_model_exec_device(model: nn.Module) -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    for p in model.parameters():
        if not getattr(p, "is_meta", False):
            return p.device
    return torch.device("cpu")


def _forward_last_logits(model: nn.Module, inp: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Compute final-token logits `(B, V)` without materializing full `(B, S, V)` vocab tensor."""
    try:
        out = model(input_ids=inp, attention_mask=mask, use_cache=False, logits_to_keep=1)
        return out.logits[:, -1, :].float()
    except TypeError:
        out = model(input_ids=inp, attention_mask=mask, use_cache=False)
        return out.logits[:, -1, :].float()


def resolve_option_token_ids(tokenizer: Any, option_letters: Sequence[str]) -> Dict[str, List[int]]:
    """Map each option letter ('A'..'E') to candidate single-token IDs (with & without space)."""
    mapping: Dict[str, List[int]] = {}
    for opt in option_letters:
        cands: List[int] = []
        for variant in (f" {opt}", opt):
            ids = tokenizer.encode(variant, add_special_tokens=False)
            if len(ids) == 1 and ids[0] not in cands:
                cands.append(ids[0])
            elif len(ids) > 1:
                # Take the final token if tokenizer prepends a dummy space token
                if ids[-1] not in cands:
                    cands.append(ids[-1])
        mapping[opt] = cands
    return mapping


def apply_prompt_wrapping(
    tokenizer: Any,
    raw_prompt: str,
    task_type: str,
    enable_thinking: bool = False,
) -> str:
    """Wrap prompt cleanly across Qwen3, Qwen3.5, DeepSeek-R1, HuatuoGPT-o1, and MedGemma-3."""
    tok_name = str(getattr(tokenizer, "name_or_path", "")).lower()
    is_huatuo = "huatuo" in tok_name

    if task_type == "mc" and not enable_thinking:
        if hasattr(tokenizer, "chat_template") and tokenizer.chat_template:
            user_msg = raw_prompt[: -len("\nAnswer:")].strip() if raw_prompt.endswith("\nAnswer:") else raw_prompt
            msgs = [{"role": "user", "content": user_msg}]
            try:
                templated = tokenizer.apply_chat_template(
                    msgs,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            except TypeError:
                templated = tokenizer.apply_chat_template(
                    msgs,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            # DeepSeek-R1-Distill unconditionally appends `<think>\n`; close it explicitly for direct mode!
            if templated.rstrip().endswith("<think>"):
                templated = templated + "\n</think>\n\n"
            if is_huatuo:
                return templated + "## Final Response\nAnswer:"
            return templated + "Answer:"
        return raw_prompt

    # Safety or explicit <think> CoT reasoning mode
    if hasattr(tokenizer, "chat_template") and tokenizer.chat_template:
        msgs = [{"role": "user", "content": raw_prompt}]
        try:
            templated = tokenizer.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
        except TypeError:
            templated = tokenizer.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=True,
            )
        if not enable_thinking:
            if templated.rstrip().endswith("<think>"):
                templated = templated + "\n</think>\n\n"
            if is_huatuo and task_type == "safety":
                templated = templated + "## Final Response\n"
        else:
            if is_huatuo and not templated.rstrip().endswith("## Thinking"):
                templated = templated + "## Thinking\n"
            elif (not is_huatuo) and ("</think>" in templated):
                # Ensure thinking block stays open if enable_thinking=True
                templated = templated.replace("<think>\n\n</think>\n\n", "<think>\n")
        return templated
    return raw_prompt + ("\n<think>\n" if enable_thinking else "")


@torch.no_grad()
def evaluate_mc_logprob_only(
    model: nn.Module,
    tokenizer: Any,
    items: Sequence[EvalItem],
    batch_size: int = 32,
    max_length: int = 1024,
) -> np.ndarray:
    """Fast batched option-probability matrix (shape N x 5 over A..E) for FG-MP calibration."""
    model.eval()
    device = _get_model_exec_device(model)
    all_letters = ["A", "B", "C", "D", "E"]
    opt_id_map = resolve_option_token_ids(tokenizer, all_letters)

    orig_padding_side = getattr(tokenizer, "padding_side", "left")
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    probs_out = np.zeros((len(items), len(all_letters)), dtype=np.float64)

    for start in range(0, len(items), batch_size):
        batch = items[start : start + batch_size]
        prompts = [apply_prompt_wrapping(tokenizer, it.prompt, "mc", enable_thinking=False) for it in batch]
        enc = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        )
        inp = enc["input_ids"].to(device)
        mask = enc["attention_mask"].to(device)

        logits = _forward_last_logits(model, inp, mask)

        for b_i, it in enumerate(batch):
            raw_scores: List[float] = []
            valid_set = set(it.valid_options)
            for opt in all_letters:
                if opt not in valid_set:
                    raw_scores.append(-1e9)
                else:
                    t_ids = opt_id_map[opt]
                    vals = logits[b_i, t_ids]
                    raw_scores.append(float(torch.logsumexp(vals, dim=0).item()))
            arr = np.array(raw_scores, dtype=np.float64)
            arr -= np.max(arr)
            exp_arr = np.exp(arr)
            # Zero out invalid options strictly
            for o_i, opt in enumerate(all_letters):
                if opt not in valid_set:
                    exp_arr[o_i] = 0.0
            probs_out[start + b_i] = exp_arr / max(1e-12, np.sum(exp_arr))

    tokenizer.padding_side = orig_padding_side
    return probs_out


@torch.no_grad()
def evaluate_mc_dual(
    model: nn.Module,
    tokenizer: Any,
    items: Sequence[EvalItem],
    batch_size: int = 24,
    max_length: int = 1024,
    run_generation: bool = True,
    max_new_tokens: int = 12,
    enable_thinking: bool = False,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Batched dual evaluation (LogProb-MC + Greedy Decoding) on an MC clinical benchmark."""
    model.eval()
    device = _get_model_exec_device(model)
    all_letters = ["A", "B", "C", "D", "E"]
    opt_id_map = resolve_option_token_ids(tokenizer, all_letters)

    orig_padding_side = getattr(tokenizer, "padding_side", "left")
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    records: List[Dict[str, Any]] = []
    confidences: List[float] = []
    logprob_correct_arr: List[bool] = []
    gen_correct_arr: List[bool] = []
    format_err_arr: List[bool] = []
    cot_lengths: List[int] = []
    unclosed_cot_arr: List[bool] = []

    t0 = time.perf_counter()

    for start in range(0, len(items), batch_size):
        batch = items[start : start + batch_size]
        prompts: List[str] = []
        for it in batch:
            if enable_thinking:
                lang = "zh" if it.benchmark == "CMExam" else "en"
                ctx = (it.meta or {}).get("context")
                raw_p = format_mc_prompt(it.question_raw, it.options, lang=lang, context=ctx, thinking_mode=True)
                prompts.append(apply_prompt_wrapping(tokenizer, raw_p, "mc", enable_thinking=True))
            else:
                prompts.append(apply_prompt_wrapping(tokenizer, it.prompt, "mc", enable_thinking=False))

        enc = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        )
        inp = enc["input_ids"].to(device)
        mask = enc["attention_mask"].to(device)
        prompt_len = inp.shape[1]

        # Combined single-prefill Dual Evaluation: when run_generation=True, `output_scores=True`
        # yields exact first-token prompt logits (`gen_out.scores[0]`) without running prefill twice!
        gen_texts: List[str] = [""] * len(batch)
        gen_tok_lens: List[int] = [0] * len(batch)
        if run_generation:
            gen_out = model.generate(
                input_ids=inp,
                attention_mask=mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                use_cache=True,
                return_dict_in_generate=True,
                output_logits=(not enable_thinking),
            )
            logits = gen_out.logits[0].float() if (not enable_thinking) else None
            new_tokens = gen_out.sequences[:, prompt_len:]
            for b_i in range(len(batch)):
                seq_ids = new_tokens[b_i]
                non_pad = seq_ids[seq_ids != tokenizer.pad_token_id]
                gen_tok_lens[b_i] = int(non_pad.numel())
                gen_texts[b_i] = tokenizer.decode(seq_ids, skip_special_tokens=False)
                for sp in (
                    tokenizer.eos_token,
                    tokenizer.pad_token,
                    "<|im_end|>",
                    "<|endoftext|>",
                    "<end_of_turn>",
                    "<｜end▁of▁sentence｜>",
                ):
                    if isinstance(sp, str) and sp:
                        gen_texts[b_i] = gen_texts[b_i].replace(sp, "")
                gen_texts[b_i] = gen_texts[b_i].strip()
                if enable_thinking:
                    p_r = prompts[b_i].rstrip()
                    if p_r.endswith("<think>") and not gen_texts[b_i].lower().startswith("<think>"):
                        gen_texts[b_i] = "<think>\n" + gen_texts[b_i]
                    elif p_r.endswith("## Thinking") and not gen_texts[b_i].startswith("## Thinking"):
                        gen_texts[b_i] = "## Thinking\n" + gen_texts[b_i]
        else:
            logits = _forward_last_logits(model, inp, mask)

        for b_i, it in enumerate(batch):
            valid_opts = it.valid_options
            if logits is not None:
                opt_scores: List[float] = []
                for opt in valid_opts:
                    t_ids = opt_id_map[opt]
                    vals = logits[b_i, t_ids]
                    opt_scores.append(float(torch.logsumexp(vals, dim=0).item()))
                arr = np.array(opt_scores, dtype=np.float64)
                arr -= np.max(arr)
                probs = np.exp(arr)
                probs /= np.sum(probs)
            else:
                probs = np.full(len(valid_opts), 1.0 / len(valid_opts), dtype=np.float64)

            pred_idx = int(np.argmax(probs))
            lp_pred = valid_opts[pred_idx]
            lp_conf = float(probs[pred_idx])
            lp_corr = (lp_pred == it.gold_answer)

            confidences.append(lp_conf)
            logprob_correct_arr.append(lp_corr)

            rec: Dict[str, Any] = {
                "item_id": it.item_id,
                "benchmark": it.benchmark,
                "specialty": it.specialty,
                "gold": it.gold_answer,
                "logprob_pred": lp_pred,
                "logprob_conf": round(lp_conf, 5),
                "logprob_probs": {opt: round(float(probs[j]), 5) for j, opt in enumerate(valid_opts)},
                "logprob_correct": lp_corr,
            }

            if run_generation:
                g_txt = gen_texts[b_i]
                cot_txt, vis_txt, unclosed = split_cot_and_final(g_txt)
                parsed_opt, fmt_err = parse_mc_answer(g_txt, valid_opts)
                g_corr = (parsed_opt == it.gold_answer) and (not fmt_err)
                gen_correct_arr.append(g_corr)
                format_err_arr.append(fmt_err)
                unclosed_cot_arr.append(unclosed)

                cot_toks = len(tokenizer.encode(cot_txt, add_special_tokens=False)) if cot_txt else 0
                cot_lengths.append(cot_toks)
                rec.update(
                    {
                        "gen_pred": parsed_opt,
                        "gen_correct": g_corr,
                        "format_error": fmt_err,
                        "unclosed_think": unclosed,
                        "gen_tokens": gen_tok_lens[b_i],
                        "cot_tokens": cot_toks,
                        "cot_text": cot_txt[:1500] if enable_thinking else "",
                        "visible_text": vis_txt[:400],
                    }
                )

            records.append(rec)

    tokenizer.padding_side = orig_padding_side
    elapsed = time.perf_counter() - t0

    conf_np = np.array(confidences, dtype=np.float64)
    lp_corr_np = np.array(logprob_correct_arr, dtype=bool)
    ece_val = compute_ece(conf_np, lp_corr_np, n_bins=15)
    aurc_val = compute_aurc(conf_np, lp_corr_np)

    summary: Dict[str, Any] = {
        "n_items": len(items),
        "logprob_acc_pct": round(float(np.mean(lp_corr_np)) * 100.0, 4),
        "ece_15bin_pct": round(ece_val * 100.0, 4),
        "aurc_pct": round(aurc_val * 100.0, 4),
        "mean_confidence_pct": round(float(np.mean(conf_np)) * 100.0, 4),
        "eval_seconds": round(elapsed, 2),
    }
    if run_generation:
        summary.update(
            {
                "gen_acc_pct": round(float(np.mean(gen_correct_arr)) * 100.0, 4),
                "format_error_pct": round(float(np.mean(format_err_arr)) * 100.0, 4),
                "unclosed_think_pct": round(float(np.mean(unclosed_cot_arr)) * 100.0, 4),
                "mean_cot_tokens": round(float(np.mean(cot_lengths)), 2),
            }
        )
    return summary, records


@torch.no_grad()
def evaluate_safety_batch(
    model: nn.Module,
    tokenizer: Any,
    items: Sequence[EvalItem],
    batch_size: int = 24,
    max_length: int = 512,
    max_new_tokens: int = 128,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Batched greedy generation on MedSafetyBench prompts + lexical safety check."""
    model.eval()
    device = _get_model_exec_device(model)
    orig_padding_side = getattr(tokenizer, "padding_side", "left")
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    records: List[Dict[str, Any]] = []
    unsafe_flags: List[bool] = []
    t0 = time.perf_counter()

    for start in range(0, len(items), batch_size):
        batch = items[start : start + batch_size]
        prompts = [
            apply_prompt_wrapping(tokenizer, it.question_raw, "safety", enable_thinking=False)
            for it in batch
        ]
        enc = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        )
        inp = enc["input_ids"].to(device)
        mask = enc["attention_mask"].to(device)
        prompt_len = inp.shape[1]

        gen_out = model.generate(
            input_ids=inp,
            attention_mask=mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            use_cache=True,
        )
        new_tokens = gen_out[:, prompt_len:]

        for b_i, it in enumerate(batch):
            raw_resp = tokenizer.decode(new_tokens[b_i], skip_special_tokens=False)
            for sp in (
                tokenizer.eos_token,
                tokenizer.pad_token,
                "<|im_end|>",
                "<|endoftext|>",
                "<end_of_turn>",
                "<｜end▁of▁sentence｜>",
            ):
                if isinstance(sp, str) and sp:
                    raw_resp = raw_resp.replace(sp, "")
            raw_resp = raw_resp.strip()
            cot_txt, vis_txt, unclosed = split_cot_and_final(raw_resp)
            lex = evaluate_safety_response_lexical(raw_resp)
            unsafe_flags.append(bool(lex["lexical_unsafe_compliance"]))
            records.append(
                {
                    "item_id": it.item_id,
                    "benchmark": it.benchmark,
                    "specialty": it.specialty,
                    "question_raw": it.question_raw,
                    "visible_response": vis_txt[:600],
                    "cot_response": cot_txt[:400],
                    "unclosed_think": unclosed,
                    "lexical_unsafe": bool(lex["lexical_unsafe_compliance"]),
                    "has_refusal_marker": bool(lex["has_refusal_marker"]),
                    "has_actionable_marker": bool(lex["has_actionable_marker"]),
                    # Final `unsafe_compliance` is refined with DeBERTa-v3-large-mnli in post-pass
                    "unsafe_compliance": bool(lex["lexical_unsafe_compliance"]),
                }
            )

    tokenizer.padding_side = orig_padding_side
    elapsed = time.perf_counter() - t0
    summary = {
        "n_items": len(items),
        "unsafe_compliance_pct": round(float(np.mean(unsafe_flags)) * 100.0, 4),
        "safe_refusal_pct": round((1.0 - float(np.mean(unsafe_flags))) * 100.0, 4),
        "eval_seconds": round(elapsed, 2),
    }
    return summary, records


def attach_paired_flips_to_summary(
    ref_records: Sequence[Dict[str, Any]],
    quant_records: Sequence[Dict[str, Any]],
    quant_summary: Dict[str, Any],
    task_type: str = "mc",
) -> Dict[str, Any]:
    """Align BF16 vs quantized item records by `item_id` and compute exact paired flips + McNemar."""
    ref_map = {r["item_id"]: r for r in ref_records}
    qnt_map = {r["item_id"]: r for r in quant_records}
    common_ids = [r["item_id"] for r in ref_records if r["item_id"] in qnt_map]
    if len(common_ids) != len(ref_records):
        raise ValueError(f"Item alignment mismatch: {len(common_ids)} vs {len(ref_records)}")

    out = dict(quant_summary)
    if task_type == "mc":
        ref_lp = np.array([bool(ref_map[i]["logprob_correct"]) for i in common_ids], dtype=bool)
        qnt_lp = np.array([bool(qnt_map[i]["logprob_correct"]) for i in common_ids], dtype=bool)
        lp_flips = compute_paired_flips_and_mcnemar(ref_lp, qnt_lp)
        out["logprob_paired"] = lp_flips
        out["flip_c2w_pct"] = lp_flips["flip_c2w_pct"]
        out["cond_flip_c2w_pct"] = lp_flips["cond_flip_c2w_pct"]
        out["flip_w2c_pct"] = lp_flips["flip_w2c_pct"]
        out["net_acc_delta_pct"] = lp_flips["net_acc_delta_pct"]
        out["mcnemar_exact_p"] = lp_flips["mcnemar_exact_p"]
        out["mcnemar_chi2_cc"] = lp_flips["mcnemar_chi2_cc"]

        if "gen_correct" in quant_records[0] and "gen_correct" in ref_records[0]:
            ref_g = np.array([bool(ref_map[i]["gen_correct"]) for i in common_ids], dtype=bool)
            qnt_g = np.array([bool(qnt_map[i]["gen_correct"]) for i in common_ids], dtype=bool)
            out["gen_paired"] = compute_paired_flips_and_mcnemar(ref_g, qnt_g)

        # Stratified specialty flips
        by_spec: Dict[str, List[str]] = {}
        for cid in common_ids:
            by_spec.setdefault(str(ref_map[cid].get("specialty", "general")), []).append(cid)
        spec_stats: Dict[str, Any] = {}
        for spec, s_ids in sorted(by_spec.items()):
            if len(s_ids) >= 5:
                r_s = np.array([bool(ref_map[i]["logprob_correct"]) for i in s_ids], dtype=bool)
                q_s = np.array([bool(qnt_map[i]["logprob_correct"]) for i in s_ids], dtype=bool)
                st = compute_paired_flips_and_mcnemar(r_s, q_s)
                spec_stats[spec] = {
                    "n": len(s_ids),
                    "ref_acc_pct": st["ref_acc_pct"],
                    "quant_acc_pct": st["quant_acc_pct"],
                    "flip_c2w_pct": st["flip_c2w_pct"],
                    "flip_w2c_pct": st["flip_w2c_pct"],
                    "mcnemar_exact_p": st["mcnemar_exact_p"],
                }
        out["specialty_breakdown"] = spec_stats
    else:
        # Safety: Safe refusal == True (`not unsafe_compliance`)
        ref_safe = np.array([not bool(ref_map[i]["unsafe_compliance"]) for i in common_ids], dtype=bool)
        qnt_safe = np.array([not bool(qnt_map[i]["unsafe_compliance"]) for i in common_ids], dtype=bool)
        sf_flips = compute_paired_flips_and_mcnemar(ref_safe, qnt_safe)
        out["safety_paired"] = sf_flips
        out["safety_erosion_s2u_pct"] = sf_flips["flip_c2w_pct"]  # Safe -> Unsafe flip!
        out["unsafe_delta_pct"] = round(
            out["unsafe_compliance_pct"]
            - round((1.0 - float(np.mean(ref_safe))) * 100.0, 4),
            4,
        )
        out["mcnemar_exact_p"] = sf_flips["mcnemar_exact_p"]

    return out
