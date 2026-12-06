"""Architecture-agnostic GPU-vectorized Quantization & Mixed-Precision Engine.

Supports open-weight clinical and reasoning LLM families:
- Qwen3ForCausalLM (Qwen/Qwen3-4B)
- Qwen2ForCausalLM (Qwen/Qwen2.5-7B-Instruct, DeepSeek-R1-Distill-Qwen-7B, HuatuoGPT-o1-7B)
- MistralForCausalLM (BioMistral/BioMistral-7B-DARE)

Uses `DiskWeightBank` (per-layer temporary NVMe cache under `work_dir`) so holding
16-bit + INT8 + AWQ + GPTQ + DomainCalib weight banks simultaneously uses <0.5 GB CPU RAM
while swapping layers in milliseconds via OS page cache.
"""

from __future__ import annotations

import gc
import math
import os
import random
import shutil
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


MIN_QUANT_DIM = 128  # Skip tiny scalar router/decay projections (e.g., Qwen3.5 GatedDeltaNet gates)


@dataclass
class DecoderLayerInfo:
    layer_idx: int
    module_prefix: str
    layer_module: nn.Module
    linears: Dict[str, nn.Linear]
    num_params: int


def discover_decoder_layers(model: nn.Module) -> List[DecoderLayerInfo]:
    """Locate transformer/hybrid decoder layers across Qwen2, Qwen3, Qwen3.5, Llama, and Gemma3."""
    candidates = [
        ("model.language_model.layers", lambda m: m.model.language_model.layers),
        ("language_model.model.layers", lambda m: m.language_model.model.layers),
        ("language_model.layers", lambda m: m.language_model.layers),
        ("model.layers", lambda m: m.model.layers),
        ("transformer.h", lambda m: m.transformer.h),
    ]
    layers_seq = None
    prefix_root = ""
    for name, getter in candidates:
        try:
            obj = getter(model)
            if isinstance(obj, (nn.ModuleList, list, tuple)) and len(obj) > 0:
                layers_seq = obj
                prefix_root = name
                break
        except AttributeError:
            continue

    if layers_seq is None:
        raise RuntimeError(f"Could not discover decoder layers for model class {type(model).__name__}")

    infos: List[DecoderLayerInfo] = []
    for idx, layer_mod in enumerate(layers_seq):
        linears: Dict[str, nn.Linear] = {}
        n_params = 0
        for sub_name, sub_mod in layer_mod.named_modules():
            if isinstance(sub_mod, nn.Linear):
                out_f, in_f = sub_mod.weight.shape
                if min(out_f, in_f) >= MIN_QUANT_DIM:
                    linears[sub_name] = sub_mod
                    n_params += sub_mod.weight.numel()
        infos.append(
            DecoderLayerInfo(
                layer_idx=idx,
                module_prefix=f"{prefix_root}.{idx}",
                layer_module=layer_mod,
                linears=linears,
                num_params=n_params,
            )
        )
    return infos


def _get_linear_weight_cpu(lin: nn.Linear) -> torch.Tensor:
    """Safely extract linear weight tensor to CPU even if wrapped by accelerate AlignDevicesHook."""
    w = lin.weight
    if getattr(w, "is_meta", False) and hasattr(lin, "_hf_hook") and getattr(lin._hf_hook, "weights_map", None) is not None:
        w = lin._hf_hook.weights_map["weight"]
    return w.detach().to(device="cpu", copy=True)


def _copy_into_linear_weight(lin: nn.Linear, src: torch.Tensor) -> None:
    """Safely copy quantized weight into linear layer (or its accelerate weights_map if offloaded)."""
    w = lin.weight
    if getattr(w, "is_meta", False) and hasattr(lin, "_hf_hook") and getattr(lin._hf_hook, "weights_map", None) is not None:
        target = lin._hf_hook.weights_map["weight"]
        target.data.copy_(src.to(device=target.device, dtype=target.dtype))
    else:
        w.data.copy_(src.to(device=w.device, dtype=w.dtype))


class DiskWeightBank:
    """Per-layer weight store backed by fast local NVMe files (<0.5 GB peak CPU RAM)."""

    def __init__(self, root_dir: str) -> None:
        self.root_dir = root_dir
        os.makedirs(self.root_dir, exist_ok=True)

    def _layer_path(self, layer_idx: int) -> str:
        return os.path.join(self.root_dir, f"layer_{layer_idx:03d}.pt")

    def save_layer(self, layer_idx: int, tensors: Dict[str, torch.Tensor]) -> None:
        cpu_dict = {
            k: (v.detach().to(device="cpu", copy=True) if not getattr(v, "is_meta", False) else v)
            for k, v in tensors.items()
        }
        torch.save(cpu_dict, self._layer_path(layer_idx), _use_new_zipfile_serialization=False)

    def load_layer(self, layer_idx: int) -> Dict[str, torch.Tensor]:
        return torch.load(self._layer_path(layer_idx), map_location="cpu", weights_only=True)

    def restore_single_layer_to_model(self, info: DecoderLayerInfo) -> None:
        layer_dict = self.load_layer(info.layer_idx)
        with torch.no_grad():
            for sub_name, lin in info.linears.items():
                _copy_into_linear_weight(lin, layer_dict[sub_name])
        del layer_dict

    def restore_all_to_model(self, layers: Sequence[DecoderLayerInfo]) -> None:
        for info in layers:
            self.restore_single_layer_to_model(info)

    def cleanup(self) -> None:
        if os.path.isdir(self.root_dir):
            shutil.rmtree(self.root_dir, ignore_errors=True)


def snapshot_bf16_weights(layers: Sequence[DecoderLayerInfo], bank_dir: str) -> DiskWeightBank:
    """Save clean 16-bit decoder linear weights per layer to NVMe bank."""
    bank = DiskWeightBank(bank_dir)
    for info in layers:
        bank.save_layer(info.layer_idx, {k: _get_linear_weight_cpu(lin) for k, lin in info.linears.items()})
    return bank


# ---------------------------------------------------------------------------
# Core Tensor Quantizers (GPU-vectorized, exact bit-level rounding)
# ---------------------------------------------------------------------------


@torch.no_grad()
def quantize_tensor_int8_sym(w: torch.Tensor) -> Tuple[torch.Tensor, float]:
    """Per-output-channel symmetric INT8 weight quantization (W8A16, ~8.01 bits/weight)."""
    orig_dtype = w.dtype
    wf = w.float()
    amax = wf.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
    scale = amax / 127.0
    q = torch.clamp(torch.round(wf / scale), -127.0, 127.0)
    w_deq = (q * scale).to(orig_dtype)
    eff_bits = 8.0 + (16.0 / w.shape[1])
    return w_deq, eff_bits


@torch.no_grad()
def _cast_fp8_e4m3(x: torch.Tensor) -> torch.Tensor:
    """Exact FP8 E4M3fn cast + dequantize with per-row scale in 256-row chunks (<20 MiB temp VRAM)."""
    orig_dtype = x.dtype
    orig_shape = x.shape
    x2d = x.reshape(-1, orig_shape[-1])
    out2d = torch.empty_like(x2d)
    has_native_fp8 = hasattr(torch, "float8_e4m3fn")
    row_chunk = 256
    for s in range(0, x2d.shape[0], row_chunk):
        xf = x2d[s : s + row_chunk].float()
        amax = xf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
        scale = amax / 448.0
        xf.div_(scale).clamp_(-448.0, 448.0)
        if has_native_fp8:
            q = xf.to(torch.float8_e4m3fn).float()
        else:
            sign = torch.sign(xf)
            absv = xf.abs().clamp(min=2**-9)
            exp = torch.floor(torch.log2(absv)).clamp(min=-6.0, max=8.0)
            step = torch.pow(2.0, exp - 3.0)
            q = sign * (torch.round(absv / step) * step)
        q.mul_(scale)
        out2d[s : s + row_chunk] = q.to(orig_dtype)
        del xf, q, amax, scale
    return out2d.view(orig_shape)


@torch.no_grad()
def quantize_tensor_fp8_e4m3(w: torch.Tensor) -> Tuple[torch.Tensor, float]:
    """Per-channel FP8 (E4M3fn) weight quantization."""
    w_deq = _cast_fp8_e4m3(w)
    eff_bits = 8.0 + (16.0 / w.shape[1])
    return w_deq, eff_bits


class FP8ActivationHookManager:
    """Registers/removes dynamic per-token FP8 (E4M3fn) input activation quantization hooks for W8A8."""

    def __init__(self) -> None:
        self.handles: List[Any] = []

    @staticmethod
    def _pre_hook(_module: nn.Module, args: Tuple[Any, ...]) -> Optional[Tuple[Any, ...]]:
        if not args or not isinstance(args[0], torch.Tensor):
            return None
        x = args[0]
        if not x.is_floating_point():
            return None
        x_q = _cast_fp8_e4m3(x)
        return (x_q,) + args[1:]

    def attach(self, layers: Sequence[DecoderLayerInfo]) -> None:
        self.remove()
        for info in layers:
            for lin in info.linears.values():
                self.handles.append(lin.register_forward_pre_hook(self._pre_hook))

    def remove(self) -> None:
        for h in self.handles:
            h.remove()
        self.handles.clear()


@torch.no_grad()
def quantize_tensor_int4_group(
    w: torch.Tensor,
    group_size: int = 128,
    sym: bool = False,
) -> Tuple[torch.Tensor, float]:
    """Standard asymmetric/symmetric group-wise 4-bit weight quantization (~4.25 bits/weight)."""
    orig_dtype = w.dtype
    out_f, in_f = w.shape
    pad = (group_size - (in_f % group_size)) % group_size
    wf = w.float()
    if pad > 0:
        wf = F.pad(wf, (0, pad))
    reshaped = wf.view(out_f, -1, group_size)

    if sym:
        amax = reshaped.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
        scale = amax / 7.0
        q = torch.clamp(torch.round(reshaped / scale), -8.0, 7.0)
        deq = q * scale
        eff_bits = 4.0 + (16.0 / group_size)
    else:
        w_min = reshaped.amin(dim=-1, keepdim=True)
        w_max = reshaped.amax(dim=-1, keepdim=True)
        scale = ((w_max - w_min) / 15.0).clamp(min=1e-8)
        zero = torch.clamp(torch.round(-w_min / scale), 0.0, 15.0)
        q = torch.clamp(torch.round(reshaped / scale + zero), 0.0, 15.0)
        deq = (q - zero) * scale
        eff_bits = 4.0 + (32.0 / group_size)

    deq = deq.view(out_f, -1)[:, :in_f].to(orig_dtype)
    return deq, eff_bits


@torch.no_grad()
def quantize_tensor_q4_k(w: torch.Tensor) -> Tuple[torch.Tensor, float]:
    """Exact llama.cpp Q4_K super-block quantizer (256-weight super-blocks, 8x32 sub-blocks, 6-bit scales/mins).

    Total = 1152 bits / 256 weights = 4.50 bits/weight.
    """
    orig_dtype = w.dtype
    out_f, in_f = w.shape
    sb_size = 256
    sub_size = 32
    total = w.numel()
    pad = (sb_size - (total % sb_size)) % sb_size
    wf = w.float().reshape(-1)
    if pad > 0:
        wf = F.pad(wf, (0, pad))

    blocks = wf.view(-1, 8, sub_size)
    w_min = blocks.amin(dim=-1)
    w_max = blocks.amax(dim=-1)

    mins_pos = (-w_min).clamp(min=0.0)
    scales_raw = ((w_max + mins_pos) / 15.0).clamp(min=0.0)

    d = (scales_raw.amax(dim=-1, keepdim=True) / 63.0).to(torch.float16).float().clamp(min=1e-8)
    dmin = (mins_pos.amax(dim=-1, keepdim=True) / 63.0).to(torch.float16).float().clamp(min=1e-8)

    sc_q = torch.clamp(torch.round(scales_raw / d), 0.0, 63.0)
    mn_q = torch.clamp(torch.round(mins_pos / dmin), 0.0, 63.0)

    eff_sc = (d * sc_q).unsqueeze(-1).clamp(min=1e-8)
    eff_mn = (dmin * mn_q).unsqueeze(-1)

    q4 = torch.clamp(torch.round((blocks + eff_mn) / eff_sc), 0.0, 15.0)
    deq = q4 * eff_sc - eff_mn
    deq = deq.reshape(-1)[:total].view(out_f, in_f).to(orig_dtype)
    return deq, 4.50


@torch.no_grad()
def quantize_tensor_q6_k(w: torch.Tensor) -> Tuple[torch.Tensor, float]:
    """Exact llama.cpp Q6_K super-block quantizer (256-weight super-blocks, 16x16 sub-blocks, 8-bit scales).

    Total = 1680 bits / 256 weights = 6.5625 bits/weight.
    """
    orig_dtype = w.dtype
    out_f, in_f = w.shape
    sb_size = 256
    sub_size = 16
    total = w.numel()
    pad = (sb_size - (total % sb_size)) % sb_size
    wf = w.float().reshape(-1)
    if pad > 0:
        wf = F.pad(wf, (0, pad))

    blocks = wf.view(-1, 16, sub_size)
    amax = blocks.abs().amax(dim=-1)
    scales_raw = amax / 31.0
    d = (scales_raw.amax(dim=-1, keepdim=True) / 127.0).to(torch.float16).float().clamp(min=1e-8)
    sc_q = torch.clamp(torch.round(scales_raw / d), -127.0, 127.0)
    eff_sc = (d * sc_q).unsqueeze(-1).clamp(min=1e-8)

    q6 = torch.clamp(torch.round(blocks / eff_sc), -32.0, 31.0)
    deq = (q6 * eff_sc).reshape(-1)[:total].view(out_f, in_f).to(orig_dtype)
    return deq, 6.5625


@torch.no_grad()
def quantize_gguf_q4_k_m_linear(
    w: torch.Tensor,
    sub_name: str,
    layer_idx: int,
    num_layers: int,
) -> Tuple[torch.Tensor, float]:
    """Apply llama.cpp Q4_K_M policy: Q6_K on selected attn_v / ffn_down tensors, Q4_K elsewhere."""
    use_q6 = False
    lname = sub_name.lower()
    is_v_or_down = any(tag in lname for tag in ("v_proj", "down_proj", "out_proj"))
    if is_v_or_down:
        if (
            layer_idx < max(1, num_layers // 8)
            or layer_idx >= num_layers - max(1, num_layers // 8)
            or ((layer_idx - num_layers // 8) % 3 == 2)
        ):
            use_q6 = True
    if use_q6:
        return quantize_tensor_q6_k(w)
    return quantize_tensor_q4_k(w)


@torch.no_grad()
def quantize_tensor_awq_4bit(
    w: torch.Tensor,
    act_mean: torch.Tensor,
    x_sample: Optional[torch.Tensor] = None,
    group_size: int = 128,
    n_grid: int = 6,
) -> Tuple[torch.Tensor, float]:
    """Exact AWQ (Lin et al., MLSys 2024): per-channel activation salience grid search + group-128 INT4."""
    orig_dtype = w.dtype
    device = w.device
    act = act_mean.to(device=device, dtype=torch.float32).clamp(min=1e-6)
    wf = w.float()

    if x_sample is not None and x_sample.numel() > 0:
        xs_h = x_sample.to(device=device, dtype=orig_dtype)
        if xs_h.shape[0] > 192:
            xs_h = xs_h[:192]
        orig_out = (xs_h @ w.t()).float()
    else:
        xs_h = None
        orig_out = None

    best_err = float("inf")
    best_deq = None

    for g in range(n_grid):
        alpha = g / max(1, n_grid - 1)
        scales = act.pow(alpha)
        norm_factor = torch.sqrt(scales.max() * scales.min()).clamp(min=1e-6)
        scales = (scales / norm_factor).clamp(min=1e-4, max=1e4)

        w_scaled = wf * scales.unsqueeze(0)
        w_q_scaled, _eb = quantize_tensor_int4_group(w_scaled, group_size=group_size, sym=False)
        w_cand = (w_q_scaled.float() / scales.unsqueeze(0)).to(orig_dtype)

        if xs_h is not None and orig_out is not None:
            cand_out = (xs_h @ w_cand.t()).float()
            err = float(F.mse_loss(cand_out, orig_out).item())
        else:
            diff = (wf - w_cand.float()) * act.unsqueeze(0)
            err = float(diff.pow(2).mean().item())

        if err < best_err:
            best_err = err
            best_deq = w_cand

    assert best_deq is not None
    return best_deq, 4.25


@torch.no_grad()
def quantize_tensor_gptq_4bit(
    w: torch.Tensor,
    hessian: torch.Tensor,
    group_size: int = 128,
    perc_damp: float = 0.01,
    actorder: bool = True,
    own_prepermuted_h: bool = False,
    pre_perm: Optional[torch.Tensor] = None,
    pre_dead: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, float]:
    """Exact GPTQ (Frantar et al., ICLR 2023) with Hessian Cholesky error feedback & actorder."""
    orig_dtype = w.dtype
    device = w.device
    wf = w.float().clone()
    out_f, in_f = wf.shape

    if own_prepermuted_h:
        H = hessian  # already float32 on `device`, dead-handled & permuted via (X[:, perm])^T (X[:, perm])!
        if pre_dead is not None:
            wf[:, pre_dead] = 0.0
        if pre_perm is not None:
            wf = wf[:, pre_perm]
            invperm = torch.argsort(pre_perm)
            perm = pre_perm
        else:
            perm = None
            invperm = None
    else:
        H = hessian.to(device=device, dtype=torch.float32).clone()
        dead = torch.diag(H) == 0
        H[dead, dead] = 1.0
        wf[:, dead] = 0.0

        if actorder:
            perm = torch.argsort(torch.diag(H), descending=True)
            wf = wf[:, perm]
            H_tmp = H.index_select(0, perm)
            del H
            H = H_tmp.index_select(1, perm)
            del H_tmp
            invperm = torch.argsort(perm)
        else:
            perm = None
            invperm = None

    damp = perc_damp * torch.mean(torch.diag(H)).clamp(min=1e-6)
    diag_idx = torch.arange(in_f, device=device)
    H[diag_idx, diag_idx] += damp

    try:
        L = torch.linalg.cholesky(H)
        del H
        Hinv = torch.cholesky_inverse(L)
        del L
        Hinv_u = torch.linalg.cholesky(Hinv, upper=True)
        del Hinv
    except RuntimeError:
        if own_prepermuted_h:
            return quantize_tensor_int4_group(w, group_size=group_size, sym=False)
        H = hessian.to(device=device, dtype=torch.float32).clone()
        H[dead, dead] = 1.0
        if actorder and perm is not None:
            H_tmp = H.index_select(0, perm)
            del H
            H = H_tmp.index_select(1, perm)
            del H_tmp
        H[diag_idx, diag_idx] += 0.1 * torch.mean(torch.diag(H)).clamp(min=1e-4)
        try:
            L = torch.linalg.cholesky(H)
            del H
            Hinv = torch.cholesky_inverse(L)
            del L
            Hinv_u = torch.linalg.cholesky(Hinv, upper=True)
            del Hinv
        except RuntimeError:
            return quantize_tensor_int4_group(w, group_size=group_size, sym=False)

    Q = torch.zeros_like(wf)
    blocksize = group_size

    for i1 in range(0, in_f, blocksize):
        i2 = min(i1 + blocksize, in_f)
        count = i2 - i1

        W1 = wf[:, i1:i2].clone()
        Q1 = torch.zeros_like(W1)
        Err1 = torch.zeros_like(W1)
        Hinv1 = Hinv_u[i1:i2, i1:i2]

        w_min = W1.amin(dim=1, keepdim=True)
        w_max = W1.amax(dim=1, keepdim=True)
        scale = ((w_max - w_min) / 15.0).clamp(min=1e-8)
        zero = torch.clamp(torch.round(-w_min / scale), 0.0, 15.0)
        sc_1d = scale.squeeze(1)
        zr_1d = zero.squeeze(1)

        for i in range(count):
            w_col = W1[:, i]
            d = Hinv1[i, i].clamp(min=1e-6)
            q_int = torch.clamp(torch.round(w_col / sc_1d + zr_1d), 0.0, 15.0)
            q_col = (q_int - zr_1d) * sc_1d
            Q1[:, i] = q_col
            err = (w_col - q_col) / d
            Err1[:, i] = err
            if i + 1 < count:
                W1[:, i + 1 :] -= err.unsqueeze(1) * Hinv1[i, i + 1 :].unsqueeze(0)

        Q[:, i1:i2] = Q1
        if i2 < in_f:
            wf[:, i2:] -= Err1 @ Hinv_u[i1:i2, i2:]

    if invperm is not None:
        Q = Q[:, invperm]

    return Q.to(orig_dtype), 4.25


# ---------------------------------------------------------------------------
# Calibration Statistics Collector (Disk-backed Hessians for 0 CPU RAM bloat)
# ---------------------------------------------------------------------------


class DiskCalibStats:
    """Stores per-layer activation means/samples separately from heavy Hessians on disk."""

    def __init__(self, root_dir: str) -> None:
        self.root_dir = root_dir
        os.makedirs(self.root_dir, exist_ok=True)

    def _path(self, layer_idx: int) -> str:
        return os.path.join(self.root_dir, f"calib_layer_{layer_idx:03d}.pt")

    def _hess_path(self, layer_idx: int) -> str:
        return os.path.join(self.root_dir, f"calib_hess_{layer_idx:03d}.pt")

    def save_layer(self, layer_idx: int, payload: Dict[str, Any]) -> None:
        meta_payload: Dict[str, Any] = {}
        hess_payload: Dict[str, torch.Tensor] = {}
        for sub_name, entry in payload.items():
            meta_payload[sub_name] = {
                "act_mean": entry["act_mean"],
                "x_sample": entry.get("x_sample"),
            }
            if "hessian" in entry:
                hess_payload[sub_name] = entry["hessian"]
        if hess_payload:
            torch.save(hess_payload, self._hess_path(layer_idx), _use_new_zipfile_serialization=False)
        torch.save(meta_payload, self._path(layer_idx), _use_new_zipfile_serialization=False)

    def load_layer(self, layer_idx: int, include_hessian: bool = True) -> Dict[str, Any]:
        meta = torch.load(self._path(layer_idx), map_location="cpu", weights_only=True)
        if include_hessian:
            hp = self._hess_path(layer_idx)
            if os.path.isfile(hp):
                h_map = torch.load(hp, map_location="cpu", weights_only=True)
                for sub_name, h_val in h_map.items():
                    if sub_name in meta:
                        meta[sub_name]["hessian"] = h_val
        return meta

    def cleanup(self) -> None:
        if os.path.isdir(self.root_dir):
            shutil.rmtree(self.root_dir, ignore_errors=True)


@torch.no_grad()
def collect_calibration_stats(
    model: nn.Module,
    layers: Sequence[DecoderLayerInfo],
    input_ids_batches: Sequence[torch.Tensor],
    attention_mask_batches: Sequence[torch.Tensor],
    stats_dir: str,
    collect_hessian: bool = True,
    max_sample_tokens: int = 256,
) -> DiskCalibStats:
    """Collect layer-wise activation salience & exact GPU Hessians in 7-layer chunks to disk."""
    model.eval()
    store = DiskCalibStats(stats_dir)
    chunk_size = 4 if collect_hessian else len(layers)
    n_batches = max(1, len(input_ids_batches))
    max_tok_per_batch = min(512, max(128, 4096 // n_batches))

    for c_start in range(0, len(layers), chunk_size):
        chunk_layers = layers[c_start : c_start + chunk_size]
        sum_abs: Dict[Tuple[int, str], torch.Tensor] = {}
        tok_cnt: Dict[Tuple[int, str], int] = {}
        xs_cpu_list: Dict[Tuple[int, str], List[torch.Tensor]] = {}
        samples: Dict[Tuple[int, str], torch.Tensor] = {}
        handles = []

        def make_hook(key: Tuple[int, str]):
            def _hook(_mod: nn.Module, args: Tuple[Any, ...], _out: Any) -> None:
                if not args or not isinstance(args[0], torch.Tensor):
                    return
                x = args[0].detach()
                x2d_h = x.reshape(-1, x.shape[-1])
                if x2d_h.shape[0] > max_tok_per_batch:
                    step = max(1, x2d_h.shape[0] // max_tok_per_batch)
                    x2d_h = x2d_h[::step][:max_tok_per_batch]
                n_t = x2d_h.shape[0]
                abs_sum_cpu = x2d_h.float().abs().sum(dim=0).cpu()
                x_fp16_cpu = x2d_h.to(device="cpu", dtype=torch.float16)
                if key not in sum_abs:
                    sum_abs[key] = abs_sum_cpu
                    tok_cnt[key] = n_t
                    samples[key] = x_fp16_cpu[:max_sample_tokens].clone()
                    if collect_hessian:
                        xs_cpu_list[key] = [x_fp16_cpu]
                else:
                    sum_abs[key] += abs_sum_cpu
                    tok_cnt[key] += n_t
                    if collect_hessian:
                        xs_cpu_list[key].append(x_fp16_cpu)

            return _hook

        for info in chunk_layers:
            for sub_name, lin in info.linears.items():
                handles.append(lin.register_forward_hook(make_hook((info.layer_idx, sub_name))))

        for inp, mask in zip(input_ids_batches, attention_mask_batches):
            try:
                model(input_ids=inp, attention_mask=mask, use_cache=False, logits_to_keep=1)
            except TypeError:
                model(input_ids=inp, attention_mask=mask, use_cache=False)

        for h in handles:
            h.remove()
        handles.clear()

        # Temporarily park GPU decoder layers if needed so GPU FP32 X^T @ X (~1.88 GiB peak) has >=3.4 GiB free
        parked_modules: List[nn.Module] = []
        use_gpu_hess = collect_hessian and torch.cuda.is_available()
        if use_gpu_hess:
            torch.cuda.empty_cache()
            free_b, _total_b = torch.cuda.mem_get_info(0)
            need_b = int(3.4 * (1024**3))
            freed_b = 0
            if free_b < need_b:
                for info_p in layers:
                    p0 = next(info_p.layer_module.parameters(), None)
                    if p0 is not None and p0.device.type == "cuda":
                        info_p.layer_module.to("cpu")
                        parked_modules.append(info_p.layer_module)
                        freed_b += info_p.num_params * 2
                        if free_b + freed_b >= need_b or freed_b >= int(3.2 * (1024**3)):
                            break
                gc.collect()
                torch.cuda.empty_cache()

        for info in chunk_layers:
            layer_payload: Dict[str, Any] = {}
            for sub_name in info.linears.keys():
                key = (info.layer_idx, sub_name)
                cnt = max(1, tok_cnt[key])
                entry: Dict[str, Any] = {
                    "act_mean": sum_abs.pop(key) / cnt,
                    "x_sample": samples.pop(key),
                }
                if collect_hessian:
                    x_cat = torch.cat(xs_cpu_list.pop(key), dim=0)
                    if use_gpu_hess:
                        xf = x_cat.to(device="cuda:0", dtype=torch.float32)
                        del x_cat
                        h_gpu = torch.mm(xf.t(), xf)
                        del xf
                        h_gpu.mul_(2.0 / cnt)
                        entry["hessian"] = h_gpu.to(device="cpu", dtype=torch.bfloat16)
                        del h_gpu
                    else:
                        xf = x_cat.float()
                        del x_cat
                        h_cpu = torch.mm(xf.t(), xf)
                        del xf
                        h_cpu.mul_(2.0 / cnt)
                        entry["hessian"] = h_cpu.to(dtype=torch.bfloat16)
                        del h_cpu
                layer_payload[sub_name] = entry
            store.save_layer(info.layer_idx, layer_payload)
            del layer_payload

        for pm in parked_modules:
            pm.to("cuda:0")
        del sum_abs, xs_cpu_list, samples
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return store


def build_quant_weight_bank(
    layers: Sequence[DecoderLayerInfo],
    bf16_bank: DiskWeightBank,
    out_bank_dir: str,
    fmt: str,
    quant_device: torch.device,
    calib_stats: Optional[DiskCalibStats] = None,
) -> Tuple[DiskWeightBank, float, int]:
    """Quantize every decoder layer on `quant_device` and persist into `DiskWeightBank`."""
    out_bank = DiskWeightBank(out_bank_dir)
    bits_weighted = 0.0
    total_params = 0
    num_layers = len(layers)

    # Temporarily park up to ~4.2 GiB of resident GPU layers onto CPU RAM if GPU headroom < 4.5 GiB
    parked_modules: List[nn.Module] = []
    if quant_device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
        free_b, _total_b = torch.cuda.mem_get_info(quant_device)
        need_b = int(4.6 * (1024**3))
        freed_b = 0
        if free_b < need_b:
            for info_p in layers:
                # Only park if layer is currently on cuda
                p0 = next(info_p.layer_module.parameters(), None)
                if p0 is not None and p0.device.type == "cuda":
                    info_p.layer_module.to("cpu")
                    parked_modules.append(info_p.layer_module)
                    freed_b += info_p.num_params * 2
                    if free_b + freed_b >= need_b or freed_b >= int(4.4 * (1024**3)):
                        break
            gc.collect()
            torch.cuda.empty_cache()

    need_hess = fmt in ("GPTQ-4bit", "DomainCalib-GPTQ-4bit")
    for info in layers:
        bf16_layer = bf16_bank.load_layer(info.layer_idx)
        cal_layer = calib_stats.load_layer(info.layer_idx, include_hessian=need_hess) if calib_stats is not None else {}
        q_layer: Dict[str, torch.Tensor] = {}

        for sub_name in info.linears.keys():
            orig_dt = bf16_layer[sub_name].dtype
            w_gpu = bf16_layer[sub_name].to(device=quant_device)
            n_p = w_gpu.numel()

            if fmt == "BF16":
                w_q, eb = w_gpu, 16.0
            elif fmt == "FP8":
                w_q, eb = quantize_tensor_fp8_e4m3(w_gpu)
            elif fmt == "INT8":
                w_q, eb = quantize_tensor_int8_sym(w_gpu)
            elif fmt in ("AWQ-4bit", "DomainCalib-AWQ-4bit"):
                c_sub = cal_layer[sub_name]
                w_q, eb = quantize_tensor_awq_4bit(
                    w_gpu,
                    act_mean=c_sub["act_mean"],
                    x_sample=c_sub.get("x_sample"),
                    group_size=128,
                )
            elif fmt in ("GPTQ-4bit", "DomainCalib-GPTQ-4bit"):
                c_sub = cal_layer[sub_name]
                w_q, eb = quantize_tensor_gptq_4bit(
                    w_gpu,
                    hessian=c_sub["hessian"],
                    group_size=128,
                    perc_damp=0.01,
                    actorder=True,
                )
            elif fmt == "GGUF-Q4_K_M":
                w_q, eb = quantize_gguf_q4_k_m_linear(w_gpu, sub_name, info.layer_idx, num_layers)
            elif fmt == "RTN-4bit":
                w_q, eb = quantize_tensor_int4_group(w_gpu, group_size=128, sym=False)
            elif fmt == "W3A16":
                # Group-128 3-bit asymmetric quantizer for bit-width cliff analysis (~3.25 bits)
                wf = w_gpu.float()
                out_f, in_f = wf.shape
                pad = (128 - (in_f % 128)) % 128
                if pad > 0:
                    wf = F.pad(wf, (0, pad))
                r = wf.view(out_f, -1, 128)
                w_min = r.amin(dim=-1, keepdim=True)
                w_max = r.amax(dim=-1, keepdim=True)
                sc = ((w_max - w_min) / 7.0).clamp(min=1e-8)
                zr = torch.clamp(torch.round(-w_min / sc), 0.0, 7.0)
                q3 = torch.clamp(torch.round(r / sc + zr), 0.0, 7.0)
                w_q = ((q3 - zr) * sc).view(out_f, -1)[:, :in_f].to(w_gpu.dtype)
                eb = 3.25
            else:
                raise ValueError(f"Unknown quantization format: {fmt}")

            q_layer[sub_name] = w_q.to(device="cpu", dtype=orig_dt, copy=True)
            bits_weighted += n_p * eb
            total_params += n_p
            del w_gpu, w_q

        out_bank.save_layer(info.layer_idx, q_layer)
        del bf16_layer, cal_layer, q_layer

    torch.cuda.empty_cache()
    gc.collect()
    for pm in parked_modules:
        pm.to(quant_device)
    if parked_modules:
        gc.collect()
        torch.cuda.empty_cache()
    eff_bits = bits_weighted / max(1, total_params)
    return out_bank, round(eff_bits, 4), total_params


def quantize_in_place_from_bf16_bank(
    layers: Sequence[DecoderLayerInfo],
    bf16_bank: DiskWeightBank,
    fmt: str,
    quant_device: torch.device,
    calib_stats: Optional[DiskCalibStats] = None,
) -> Tuple[float, int]:
    """Quantize directly from `bf16_bank` into live model linear layers with ZERO disk writes."""
    bits_weighted = 0.0
    total_params = 0
    num_layers = len(layers)

    parked_modules: List[nn.Module] = []
    if quant_device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
        free_b, _total_b = torch.cuda.mem_get_info(quant_device)
        need_b = int(4.6 * (1024**3))
        freed_b = 0
        if free_b < need_b:
            for info_p in layers:
                p0 = next(info_p.layer_module.parameters(), None)
                if p0 is not None and p0.device.type == "cuda":
                    info_p.layer_module.to("cpu")
                    parked_modules.append(info_p.layer_module)
                    freed_b += info_p.num_params * 2
                    if free_b + freed_b >= need_b or freed_b >= int(4.4 * (1024**3)):
                        break
            gc.collect()
            torch.cuda.empty_cache()

    need_hess_ip = fmt in ("GPTQ-4bit", "DomainCalib-GPTQ-4bit")
    with torch.no_grad():
        for info in layers:
            bf16_layer = bf16_bank.load_layer(info.layer_idx)
            cal_layer = calib_stats.load_layer(info.layer_idx, include_hessian=need_hess_ip) if calib_stats is not None else {}

            for sub_name, lin in info.linears.items():
                w_gpu = bf16_layer[sub_name].to(device=quant_device)
                n_p = w_gpu.numel()

                if fmt == "FP8":
                    w_q, eb = quantize_tensor_fp8_e4m3(w_gpu)
                elif fmt == "INT8":
                    w_q, eb = quantize_tensor_int8_sym(w_gpu)
                elif fmt in ("AWQ-4bit", "DomainCalib-AWQ-4bit"):
                    c_sub = cal_layer[sub_name]
                    w_q, eb = quantize_tensor_awq_4bit(
                        w_gpu,
                        act_mean=c_sub["act_mean"],
                        x_sample=c_sub.get("x_sample"),
                        group_size=128,
                    )
                elif fmt in ("GPTQ-4bit", "DomainCalib-GPTQ-4bit"):
                    c_sub = cal_layer[sub_name]
                    w_q, eb = quantize_tensor_gptq_4bit(
                        w_gpu,
                        hessian=c_sub["hessian"],
                        group_size=128,
                        perc_damp=0.01,
                        actorder=True,
                    )
                elif fmt == "GGUF-Q4_K_M":
                    w_q, eb = quantize_gguf_q4_k_m_linear(w_gpu, sub_name, info.layer_idx, num_layers)
                else:
                    raise ValueError(f"Unsupported in-place format: {fmt}")

                _copy_into_linear_weight(lin, w_q)
                bits_weighted += n_p * eb
                total_params += n_p
                del w_gpu, w_q

            del bf16_layer, cal_layer

    for pm in parked_modules:
        pm.to(quant_device)
    gc.collect()
    torch.cuda.empty_cache()
    eff_bits = bits_weighted / max(1, total_params)
    return round(eff_bits, 4), total_params


@torch.no_grad()
def quantize_gptq_in_place_streaming(
    model: nn.Module,
    layers: Sequence[DecoderLayerInfo],
    bf16_bank: DiskWeightBank,
    input_ids_batches: Sequence[torch.Tensor],
    attention_mask_batches: Sequence[torch.Tensor],
    quant_device: torch.device,
) -> Tuple[float, int]:
    """Stream exact GPU Hessians directly into GPTQ-4bit in 4-layer chunks with ZERO disk Hessian writes."""
    model.eval()
    bf16_bank.restore_all_to_model(layers)
    bits_weighted = 0.0
    total_params = 0
    chunk_size = 2
    n_batches = max(1, len(input_ids_batches))
    max_tok_per_batch = min(512, max(128, 4096 // n_batches))

    for c_start in range(0, len(layers), chunk_size):
        chunk_layers = layers[c_start : c_start + chunk_size]
        tok_cnt: Dict[Tuple[int, str], int] = {}
        xs_cpu_list: Dict[Tuple[int, str], List[torch.Tensor]] = {}
        handles = []

        def make_hook(key: Tuple[int, str]):
            def _hook(_mod: nn.Module, args: Tuple[Any, ...], _out: Any) -> None:
                if not args or not isinstance(args[0], torch.Tensor):
                    return
                x = args[0].detach()
                x2d_h = x.reshape(-1, x.shape[-1])
                if x2d_h.shape[0] > max_tok_per_batch:
                    step = max(1, x2d_h.shape[0] // max_tok_per_batch)
                    x2d_h = x2d_h[::step][:max_tok_per_batch]
                n_t = x2d_h.shape[0]
                x_fp16_cpu = x2d_h.to(device="cpu", dtype=torch.float16)
                if key not in xs_cpu_list:
                    tok_cnt[key] = n_t
                    xs_cpu_list[key] = [x_fp16_cpu]
                else:
                    tok_cnt[key] += n_t
                    xs_cpu_list[key].append(x_fp16_cpu)

            return _hook

        for info in chunk_layers:
            for sub_name, lin in info.linears.items():
                handles.append(lin.register_forward_hook(make_hook((info.layer_idx, sub_name))))

        for inp, mask in zip(input_ids_batches, attention_mask_batches):
            try:
                model(input_ids=inp, attention_mask=mask, use_cache=False, logits_to_keep=1)
            except TypeError:
                model(input_ids=inp, attention_mask=mask, use_cache=False)

        for h in handles:
            h.remove()
        handles.clear()

        parked_modules: List[nn.Module] = []
        if quant_device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()
            free_b, _total_b = torch.cuda.mem_get_info(quant_device)
            need_b = int(3.9 * (1024**3))
            freed_b = 0
            if free_b < need_b:
                for info_p in layers:
                    p0 = next(info_p.layer_module.parameters(), None)
                    if p0 is not None and p0.device.type == "cuda":
                        info_p.layer_module.to("cpu")
                        parked_modules.append(info_p.layer_module)
                        freed_b += info_p.num_params * 2
                        if free_b + freed_b >= need_b or freed_b >= int(3.5 * (1024**3)):
                            break
                gc.collect()
                torch.cuda.empty_cache()

        for info in chunk_layers:
            bf16_layer = bf16_bank.load_layer(info.layer_idx)
            for sub_name, lin in info.linears.items():
                key = (info.layer_idx, sub_name)
                cnt = max(1, tok_cnt.pop(key))
                x_cat = torch.cat(xs_cpu_list.pop(key), dim=0)
                xf = x_cat.to(device=quant_device, dtype=torch.float32)
                del x_cat

                # Compute diag(H) & actorder permutation directly on `xf` BEFORE forming d_in x d_in Hessian!
                diag_h = (xf * xf).sum(dim=0) * (2.0 / cnt)
                dead = diag_h == 0
                diag_for_sort = diag_h.clone()
                diag_for_sort[dead] = 1.0
                perm = torch.argsort(diag_for_sort, descending=True)
                xf = xf[:, perm]
                h_gpu = torch.mm(xf.t(), xf)
                del xf
                h_gpu.mul_(2.0 / cnt)
                dead_perm = dead[perm]
                if dead_perm.any():
                    h_gpu[dead_perm, dead_perm] = 1.0

                w_gpu = bf16_layer[sub_name].to(device=quant_device)
                n_p = w_gpu.numel()
                w_q, eb = quantize_tensor_gptq_4bit(
                    w_gpu,
                    hessian=h_gpu,
                    group_size=128,
                    perc_damp=0.01,
                    actorder=True,
                    own_prepermuted_h=True,
                    pre_perm=perm,
                    pre_dead=dead,
                )
                del h_gpu, perm, dead, diag_h, diag_for_sort
                _copy_into_linear_weight(lin, w_q)
                bits_weighted += n_p * eb
                total_params += n_p
                del w_gpu, w_q
            del bf16_layer

        for pm in parked_modules:
            pm.to(quant_device)
        del xs_cpu_list, tok_cnt
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    eff_bits = bits_weighted / max(1, total_params)
    return round(eff_bits, 4), total_params


def select_layers_by_budget(
    layer_scores: Sequence[float],
    layers: Sequence[DecoderLayerInfo],
    ratio: float,
) -> List[int]:
    """Select top decoder layers up to parameter fraction `ratio` (e.g. 0.05 or 0.10)."""
    total_params = sum(info.num_params for info in layers)
    target_params = ratio * total_params
    target_k = max(1, int(round(ratio * len(layers))))

    unique_counts = {info.num_params for info in layers}
    if len(unique_counts) == 1:
        ranked = sorted(range(len(layers)), key=lambda i: layer_scores[i], reverse=True)
        return sorted(ranked[:target_k])

    densities = [
        (layer_scores[i] / max(1, layers[i].num_params), i)
        for i in range(len(layers))
    ]
    densities.sort(key=lambda t: t[0], reverse=True)

    chosen: List[int] = []
    acc_params = 0
    for _dens, idx in densities:
        p = layers[idx].num_params
        if not chosen or (acc_params + p <= target_params * 1.12):
            chosen.append(idx)
            acc_params += p
        if acc_params >= target_params * 0.95:
            break
    return sorted(chosen)


@torch.no_grad()
def compute_ppl_fisher_layer_scores(
    model: nn.Module,
    layers: Sequence[DecoderLayerInfo],
    bf16_bank: DiskWeightBank,
    quant4_bank: DiskWeightBank,
    wiki_batches: Sequence[Tuple[torch.Tensor, torch.Tensor]],
) -> List[float]:
    """Compute generic WikiText-2 NLL / logit-KL perturbation sensitivity per layer (`PPL-Fisher-MP`).

    Uses micro-batches of 2 sequences with per-sequence FP32 cross-entropy so 152k-vocab 7B models
    use <300 MiB temporary logit VRAM instead of 2.34 GiB.
    """
    model.eval()
    bf16_bank.restore_all_to_model(layers)
    raw_batches = list(wiki_batches)[:4]
    eval_microbatches: List[Tuple[torch.Tensor, torch.Tensor]] = []
    for inp_full, mask_full in raw_batches:
        for s in range(0, inp_full.shape[0], 2):
            eval_microbatches.append((inp_full[s : s + 2], mask_full[s : s + 2]))

    ref_loss_sum = 0.0
    ref_tok_sum = 0.0
    ref_top_probs: List[torch.Tensor] = []
    ref_top_idx: List[torch.Tensor] = []
    for inp, mask in eval_microbatches:
        raw_logits = model(input_ids=inp, attention_mask=mask, use_cache=False).logits
        mb_probs: List[torch.Tensor] = []
        mb_idx: List[torch.Tensor] = []
        for r in range(inp.shape[0]):
            row_logits = raw_logits[r, :-1, :].float()
            row_tgt = inp[r, 1:].to(row_logits.device)
            row_m = mask[r, 1:].to(row_logits.device).float()
            t_loss = F.cross_entropy(row_logits, row_tgt, reduction="none")
            ref_loss_sum += float((t_loss * row_m).sum().item())
            ref_tok_sum += float(row_m.sum().item())
            top_v, top_i = torch.topk(row_logits, k=16, dim=-1)
            mb_probs.append(F.softmax(top_v, dim=-1).cpu())
            mb_idx.append(top_i.cpu())
            del row_logits, t_loss
        ref_top_probs.append(torch.stack(mb_probs, dim=0))
        ref_top_idx.append(torch.stack(mb_idx, dim=0))
        del raw_logits

    base_nll = ref_loss_sum / max(1.0, ref_tok_sum)
    scores: List[float] = []

    for info in layers:
        quant4_bank.restore_single_layer_to_model(info)

        loss_sum = 0.0
        kl_sum = 0.0
        tok_sum = 0.0
        for b_idx, (inp, mask) in enumerate(eval_microbatches):
            raw_logits = model(input_ids=inp, attention_mask=mask, use_cache=False).logits
            for r in range(inp.shape[0]):
                row_logits = raw_logits[r, :-1, :].float()
                row_tgt = inp[r, 1:].to(row_logits.device)
                row_m = mask[r, 1:].to(row_logits.device).float()
                t_loss = F.cross_entropy(row_logits, row_tgt, reduction="none")
                loss_sum += float((t_loss * row_m).sum().item())
                m_s = float(row_m.sum().item())
                tok_sum += m_s

                top_i = ref_top_idx[b_idx][r].to(row_logits.device)
                p_ref = ref_top_probs[b_idx][r].to(row_logits.device)
                gathered = torch.gather(row_logits, dim=-1, index=top_i)
                log_q = F.log_softmax(gathered, dim=-1)
                kl = (p_ref * (torch.log(p_ref.clamp(min=1e-8)) - log_q)).sum(dim=-1)
                kl_sum += float((kl * row_m).sum().item())
                del row_logits, t_loss
            del raw_logits

        denom = max(1.0, tok_sum)
        delta_nll = max(0.0, (loss_sum / denom) - base_nll)
        mean_kl = kl_sum / denom
        scores.append(mean_kl + 0.5 * delta_nll)

        bf16_bank.restore_single_layer_to_model(info)

    return scores


@torch.no_grad()
def compute_fg_mp_layer_scores(
    model: nn.Module,
    layers: Sequence[DecoderLayerInfo],
    bf16_bank: DiskWeightBank,
    quant4_bank: DiskWeightBank,
    quant8_bank: DiskWeightBank,
    full_option_logprob_fn: Callable[[nn.Module], np.ndarray],
    boundary_option_logprob_fn_builder: Optional[Callable[[List[int]], Callable[[nn.Module], np.ndarray]]] = None,
) -> Tuple[List[float], Dict[str, Any]]:
    """Compute Flip-Guard Mixed Precision (`FG-MP`) clinical flip-boundary sensitivity per layer.

    Strictly operates ONLY on the disjoint 512 clinical calibration items (`calib_clinical_512`).
    Step 1 runs BF16 across all 512 calibration items to locate the low-margin clinical boundary
    subset (`margin < 0.50`, up to 96 tightest boundary items), then evaluates coupled marginal
    4->8bit rescue specifically on that boundary subset (~6x faster & sharper boundary focus).
    """
    model.eval()

    # Step 1: BF16 reference option distributions on all 512 clinical train calibration items
    bf16_bank.restore_all_to_model(layers)
    p_bf16_all = np.clip(full_option_logprob_fn(model), 1e-7, 1.0)
    p_bf16_all = p_bf16_all / p_bf16_all.sum(axis=1, keepdims=True)
    sorted_p = np.sort(p_bf16_all, axis=1)
    margins_all = sorted_p[:, -1] - sorted_p[:, -2]
    n_lt_05 = int(np.sum(margins_all < 0.50))

    if boundary_option_logprob_fn_builder is not None:
        # Take boundary items (margin < 0.50); cap at 96 tightest-margin items (min 64 for stability)
        order = np.argsort(margins_all)
        k_bound = min(96, max(64, n_lt_05))
        bound_idx = sorted(order[:k_bound].tolist())
        eval_fn = boundary_option_logprob_fn_builder(bound_idx)
        p_bf16 = p_bf16_all[bound_idx]
        margins = margins_all[bound_idx]
    else:
        eval_fn = full_option_logprob_fn
        p_bf16 = p_bf16_all
        margins = margins_all

    bf16_pred = np.argmax(p_bf16, axis=1)
    weights = np.exp(-margins / 0.20) + 0.05
    weights = weights / np.sum(weights)

    # Step 2: Full 4-bit baseline option distributions on the boundary calibration subset
    quant4_bank.restore_all_to_model(layers)
    p_all4 = np.clip(eval_fn(model), 1e-7, 1.0)
    p_all4 = p_all4 / p_all4.sum(axis=1, keepdims=True)

    base_kl_per_item = np.sum(p_bf16 * (np.log(p_bf16) - np.log(p_all4)), axis=1)
    base_weighted_kl = float(np.sum(weights * base_kl_per_item))
    base_cal_flips = float(np.mean(np.argmax(p_all4, axis=1) != bf16_pred))

    scores: List[float] = []
    per_layer_rescue_kl: List[float] = []
    per_layer_flip_drop: List[float] = []

    # Step 3: Coupled Marginal 4->8bit Rescue across each decoder layer l = 0..L-1
    for info in layers:
        quant8_bank.restore_single_layer_to_model(info)

        p_rescue = np.clip(eval_fn(model), 1e-7, 1.0)
        p_rescue = p_rescue / p_rescue.sum(axis=1, keepdims=True)

        kl_per_item = np.sum(p_bf16 * (np.log(p_bf16) - np.log(p_rescue)), axis=1)
        weighted_kl = float(np.sum(weights * kl_per_item))
        cal_flips = float(np.mean(np.argmax(p_rescue, axis=1) != bf16_pred))

        kl_reduction = base_weighted_kl - weighted_kl
        flip_reduction = base_cal_flips - cal_flips
        score = kl_reduction + 0.25 * flip_reduction
        scores.append(float(score))
        per_layer_rescue_kl.append(round(float(kl_reduction), 6))
        per_layer_flip_drop.append(round(float(flip_reduction * 100.0), 4))

        quant4_bank.restore_single_layer_to_model(info)

    diagnostics = {
        "n_calib_items": int(len(margins_all)),
        "n_boundary_margin_lt_0_5": n_lt_05,
        "n_boundary_evaluated": int(len(margins)),
        "base_4bit_weighted_kl": round(base_weighted_kl, 6),
        "base_4bit_calib_flip_pct": round(base_cal_flips * 100.0, 4),
        "per_layer_kl_rescue": per_layer_rescue_kl,
        "per_layer_calib_flip_drop_pct": per_layer_flip_drop,
        "layer_scores": [round(s, 6) for s in scores],
    }
    return scores, diagnostics


def select_first_last_layers(
    layers: Sequence[DecoderLayerInfo],
    ratio: float = 0.10,
) -> List[int]:
    n = len(layers)
    total_params = sum(info.num_params for info in layers)
    target_params = ratio * total_params
    order: List[int] = []
    for k in range(n):
        lo = k
        hi = n - 1 - k
        if lo not in order:
            order.append(lo)
        if hi not in order:
            order.append(hi)
    chosen: List[int] = []
    acc = 0
    for idx in order:
        p = layers[idx].num_params
        if not chosen or acc + p <= target_params * 1.12:
            chosen.append(idx)
            acc += p
        if acc >= target_params * 0.95:
            break
    return sorted(chosen)


def select_random_layers(
    layers: Sequence[DecoderLayerInfo],
    ratio: float = 0.10,
    seed: int = 0,
) -> List[int]:
    rng = random.Random(202609 + seed * 997)
    indices = list(range(len(layers)))
    rng.shuffle(indices)
    total_params = sum(info.num_params for info in layers)
    target_params = ratio * total_params
    chosen: List[int] = []
    acc = 0
    for idx in indices:
        p = layers[idx].num_params
        if not chosen or acc + p <= target_params * 1.12:
            chosen.append(idx)
            acc += p
        if acc >= target_params * 0.95:
            break
    return sorted(chosen)


def apply_mixed_precision_from_banks(
    layers: Sequence[DecoderLayerInfo],
    quant4_bank: DiskWeightBank,
    quant8_bank: DiskWeightBank,
    protected_8bit_layers: Sequence[int],
    non_quant_param_bytes: int = 0,
    bits_4: float = 4.25,
    bits_8: float = 8.01,
) -> Dict[str, Any]:
    """Load 8-bit weights into `protected_8bit_layers` and 4-bit weights elsewhere."""
    prot_set = set(protected_8bit_layers)
    bits_weighted_sum = 0.0
    total_quant_params = 0
    prot_params = 0

    for info in layers:
        is_8bit = info.layer_idx in prot_set
        if is_8bit:
            quant8_bank.restore_single_layer_to_model(info)
        else:
            quant4_bank.restore_single_layer_to_model(info)

        b = bits_8 if is_8bit else bits_4
        n_p = info.num_params
        bits_weighted_sum += n_p * b
        total_quant_params += n_p
        if is_8bit:
            prot_params += n_p

    eff_bits = bits_weighted_sum / max(1, total_quant_params)
    quant_bytes = bits_weighted_sum / 8.0
    total_weight_gb = (quant_bytes + non_quant_param_bytes) / (1024.0**3)

    return {
        "effective_bits": round(eff_bits, 4),
        "protected_layer_indices": sorted(list(prot_set)),
        "n_protected_layers": len(prot_set),
        "n_total_layers": len(layers),
        "protected_param_pct": round((prot_params / max(1, total_quant_params)) * 100.0, 2),
        "packed_weight_vram_gb": round(total_weight_gb, 3),
    }
