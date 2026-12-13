import contextlib
import gc
import inspect
import os
import re
import uuid
from typing import Any

import comfy.lora
import comfy.model_management
import comfy.sd
import comfy.utils
import folder_paths
import torch
from safetensors import safe_open

from .utils import natural_sort_key, strip_diffusion_prefix

NON_DIFFUSION_PREFIXES: tuple[str, ...] = (
    "first_stage_model.",
    "cond_stage_model.",
    "text_encoders.",
    "conditioner.",
    "vae.",
    "clip.",
    "t5xxl.",
    "qwen.",
    "model_sampling.",
    "net.model_sampling.",
    "diffusion_model.model_sampling.",
    "model.diffusion_model.model_sampling.",
)

DIFFUSION_ROOT_PREFIXES: tuple[str, ...] = (
    "model.diffusion_model.",
    "diffusion_model.",
    "net.",
    "blocks.",
    "llm_adapter.",
    "pos_embedder.",
    "x_embedder.",
    "t_embedder.",
    "t_embedding_norm.",
    "final_layer.",
)

DTYPE_MAP: dict[str, torch.dtype] = {
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
    "fp32": torch.float32,
    "fp64": torch.float64,
}
if hasattr(torch, "float8_e4m3fn"):
    DTYPE_MAP["fp8_e4m3fn"] = torch.float8_e4m3fn
if hasattr(torch, "float8_e5m2"):
    DTYPE_MAP["fp8_e5m2"] = torch.float8_e5m2

_FP8_DTYPES: tuple[torch.dtype, ...] = tuple(
    dt
    for name in ("float8_e4m3fn", "float8_e5m2", "float8_e4m3fnuz", "float8_e5m2fnuz")
    if (dt := getattr(torch, name, None)) is not None
)

_PRESERVED_UNDERSCORE_TOKENS: tuple[str, ...] = (
    "post_attention_layernorm",
    "input_layernorm",
    "norm_cross_attn",
    "norm_self_attn",
    "output_proj",
    "norm_mlp",
    "gate_proj",
    "down_proj",
    "out_proj",
    "linear_1",
    "linear_2",
    "up_proj",
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "q_norm",
    "k_norm",
)


def clean_model_display_name(raw_name: Any) -> str:
    if not raw_name:
        return ""
    s = re.sub(r"^\[[^\]]+\]\s*", "", str(raw_name).strip())
    s = s.replace("\\", "/").split("/")[-1]
    return re.sub(r"\.(safetensors|sft|ckpt|pt|pth|bin)$", "", s, flags=re.IGNORECASE)


def build_anima_lora_key_map(max_blocks: int = 60) -> tuple[dict[str, str], dict[str, str]]:
    """
    Builds a mapping of Kohya/sd-scripts (lora_unet_*) and standard Anima diffusion keys.
    Low-rank matrices always map to `.weight` so `.bias` never overwrites `.weight`.
    """
    weight_targets = [
        "pos_embedder.proj.weight",
        "x_embedder.proj.weight",
        "x_embedder.proj.1.weight",
        "x_embedder.weight",
        "t_embedder.mlp.0.weight",
        "t_embedder.mlp.2.weight",
        "t_embedder.1.linear_1.weight",
        "t_embedder.1.linear_2.weight",
        "t_embedding_norm.weight",
        "final_layer.adaln_modulation.1.weight",
        "final_layer.adaln_modulation.2.weight",
        "final_layer.linear.weight",
        "llm_adapter.embed.weight",
        "llm_adapter.norm.weight",
        "llm_adapter.out_proj.weight",
    ]

    for i in range(8):
        for sub in (
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.o_proj",
            "self_attn.output_proj",
            "cross_attn.q_proj",
            "cross_attn.k_proj",
            "cross_attn.v_proj",
            "cross_attn.o_proj",
            "cross_attn.output_proj",
            "mlp.0",
            "mlp.2",
            "mlp.gate_proj",
            "mlp.up_proj",
            "mlp.down_proj",
            "mlp.layer1",
            "mlp.layer2",
            "norm_self_attn",
            "norm_cross_attn",
            "norm_mlp",
            "norm1",
            "norm2",
            "input_layernorm",
            "post_attention_layernorm",
        ):
            weight_targets.append(f"llm_adapter.blocks.{i}.{sub}.weight")

    block_weight_suffixes = (
        "adaln_modulation_self_attn.1.weight",
        "adaln_modulation_self_attn.2.weight",
        "adaln_modulation_cross_attn.1.weight",
        "adaln_modulation_cross_attn.2.weight",
        "adaln_modulation_mlp.1.weight",
        "adaln_modulation_mlp.2.weight",
        "self_attn.q_proj.weight",
        "self_attn.q_norm.weight",
        "self_attn.k_proj.weight",
        "self_attn.k_norm.weight",
        "self_attn.v_proj.weight",
        "self_attn.output_proj.weight",
        "cross_attn.q_proj.weight",
        "cross_attn.q_norm.weight",
        "cross_attn.k_proj.weight",
        "cross_attn.k_norm.weight",
        "cross_attn.v_proj.weight",
        "cross_attn.output_proj.weight",
        "mlp.layer1.weight",
        "mlp.layer2.weight",
    )

    for b in range(max_blocks):
        for sfx in block_weight_suffixes:
            weight_targets.append(f"blocks.{b}.{sfx}")

    key_map: dict[str, str] = {}
    underscore_to_weight: dict[str, str] = {}

    for clean_k in weight_targets:
        full_k = f"diffusion_model.{clean_k}"
        no_ext = clean_k[:-7]  # strip ".weight"
        under_name = no_ext.replace(".", "_")
        underscore_to_weight[under_name] = clean_k

        key_map[no_ext] = full_k
        key_map[f"diffusion_model.{no_ext}"] = full_k
        key_map[f"model.diffusion_model.{no_ext}"] = full_k
        key_map[f"net.{no_ext}"] = full_k
        key_map[f"transformer.{no_ext}"] = full_k
        key_map[f"lora_unet_{under_name}"] = full_k
        key_map[f"lora_transformer_{under_name}"] = full_k

    return key_map, underscore_to_weight


ANIMA_LORA_KEY_MAP, ANIMA_UNDERSCORE_WEIGHT_MAP = build_anima_lora_key_map()


def _replace_underscores_preserving_tokens(tail: str) -> str:
    protected = tail
    placeholders: dict[str, str] = {}
    for idx, tok in enumerate(_PRESERVED_UNDERSCORE_TOKENS):
        if tok in protected:
            ph = f"\x00{idx}\x00"
            protected = protected.replace(tok, ph)
            placeholders[ph] = tok
    dotted = protected.replace("_", ".")
    for ph, tok in placeholders.items():
        dotted = dotted.replace(ph, tok)
    return dotted


def resolve_underscore_module_to_clean(u_part: str, is_bias: bool = False) -> str:
    ext = ".bias" if is_bias else ".weight"
    if u_part in ANIMA_UNDERSCORE_WEIGHT_MAP:
        base_w = ANIMA_UNDERSCORE_WEIGHT_MAP[u_part]
        return (base_w[:-7] + ext) if is_bias else base_w

    m_blk = re.match(
        r"^blocks_(\d+)_(adaln_modulation_self_attn|adaln_modulation_cross_attn|"
        r"adaln_modulation_mlp|self_attn|cross_attn|mlp)_(.+)$",
        u_part,
    )
    if m_blk:
        b_idx, sub, rest = m_blk.groups()
        if rest in (
            "q_proj",
            "k_proj",
            "v_proj",
            "output_proj",
            "q_norm",
            "k_norm",
            "layer1",
            "layer2",
            "1",
            "2",
        ):
            return f"blocks.{b_idx}.{sub}.{rest}{ext}"
        return f"blocks.{b_idx}.{sub}.{_replace_underscores_preserving_tokens(rest)}{ext}"

    m_llm_norm = re.match(
        r"^llm_adapter_blocks_(\d+)_(norm_self_attn|norm_cross_attn|norm_mlp|"
        r"norm1|norm2|input_layernorm|post_attention_layernorm)$",
        u_part,
    )
    if m_llm_norm:
        b_idx, norm_name = m_llm_norm.groups()
        return f"llm_adapter.blocks.{b_idx}.{norm_name}{ext}"

    m_llm = re.match(r"^llm_adapter_blocks_(\d+)_(self_attn|cross_attn|mlp)_(.+)$", u_part)
    if m_llm:
        b_idx, sub, rest = m_llm.groups()
        return (
            f"llm_adapter.blocks.{b_idx}.{sub}.{_replace_underscores_preserving_tokens(rest)}{ext}"
        )

    prefix_remaps = (
        ("pos_embedder", "pos_embedder"),
        ("x_embedder", "x_embedder"),
        ("t_embedder", "t_embedder"),
        ("t_embedding_norm", "t_embedding_norm"),
        ("final_layer_adaln_modulation", "final_layer.adaln_modulation"),
        ("final_layer_linear", "final_layer.linear"),
        ("llm_adapter_embed", "llm_adapter.embed"),
        ("llm_adapter_norm", "llm_adapter.norm"),
        ("llm_adapter_out_proj", "llm_adapter.out_proj"),
    )
    for pfx, mapped_pfx in prefix_remaps:
        if u_part == pfx or u_part.startswith(pfx + "_"):
            tail = u_part[len(pfx) :].lstrip("_")
            if tail:
                return f"{mapped_pfx}.{_replace_underscores_preserving_tokens(tail)}{ext}"
            return f"{mapped_pfx}{ext}"

    return f"{_replace_underscores_preserving_tokens(u_part)}{ext}"


def _normalize_lora_base_to_key(raw_base: str, is_bias: bool = False) -> str:
    b = raw_base
    for pfx in ("model.diffusion_model.", "diffusion_model.", "net.", "transformer.", "model."):
        if b.startswith(pfx):
            b = b[len(pfx) :]
            break
    if b.startswith(("lora_unet_", "lora_transformer_")):
        u_part = re.sub(r"^lora_(?:unet|transformer)_", "", b)
        clean_k = resolve_underscore_module_to_clean(u_part, is_bias=is_bias)
        return f"diffusion_model.{clean_k}"
    if is_bias:
        if b.endswith(".weight"):
            b = b[:-7] + ".bias"
        elif not b.endswith(".bias"):
            b = f"{b}.bias"
    else:
        if b.endswith(".bias"):
            b = b[:-5] + ".weight"
        elif not b.endswith(".weight"):
            b = f"{b}.weight"
    return f"diffusion_model.{b}"


def parse_direct_lora_pairs(lora_sd: dict[str, torch.Tensor]) -> dict[str, dict[str, Any]]:
    """
    Direct parser for LoRA, DoRA, LoHa, LoKr, and full-diff keys.
    Returns dict:
      { "diffusion_model.<clean_key>": { ...adapter tensors / metadata... } }
    """
    entries: dict[str, dict[str, Any]] = {}

    for k, v in lora_sd.items():
        if k.startswith(("lora_te", "text_encoder", "clip", "t5", "qwen", "vae.")):
            continue

        m_down = re.match(r"^(.+?)\.(?:lora_down|lora_A|lora\.down)(?:\.weight)?$", k)
        if m_down:
            target_k = _normalize_lora_base_to_key(m_down.group(1), is_bias=False)
            entries.setdefault(target_k, {})["down"] = v
            continue

        m_up = re.match(r"^(.+?)\.(?:lora_up|lora_B|lora\.up)(?:\.weight)?$", k)
        if m_up:
            target_k = _normalize_lora_base_to_key(m_up.group(1), is_bias=False)
            entries.setdefault(target_k, {})["up"] = v
            continue

        m_mid = re.match(r"^(.+?)\.(?:lora_mid)(?:\.weight)?$", k)
        if m_mid:
            target_k = _normalize_lora_base_to_key(m_mid.group(1), is_bias=False)
            entries.setdefault(target_k, {})["mid"] = v
            continue

        m_hada = re.match(r"^(.+?)\.(hada_(?:w1_a|w1_b|w2_a|w2_b|t1|t2))$", k)
        if m_hada:
            target_k = _normalize_lora_base_to_key(m_hada.group(1), is_bias=False)
            entries.setdefault(target_k, {})[m_hada.group(2)] = v
            continue

        m_lokr = re.match(r"^(.+?)\.(lokr_(?:w1|w1_a|w1_b|w2|w2_a|w2_b|t2))$", k)
        if m_lokr:
            target_k = _normalize_lora_base_to_key(m_lokr.group(1), is_bias=False)
            entries.setdefault(target_k, {})[m_lokr.group(2)] = v
            continue

        m_alpha = re.match(r"^(.+?)\.(?:alpha|lora_alpha)$", k)
        if m_alpha:
            target_k = _normalize_lora_base_to_key(m_alpha.group(1), is_bias=False)
            val = float(v.item()) if isinstance(v, torch.Tensor) and v.numel() == 1 else float(v)
            entries.setdefault(target_k, {})["alpha"] = val
            continue

        m_dora = re.match(r"^(.+?)\.dora_scale$", k)
        if m_dora:
            target_k = _normalize_lora_base_to_key(m_dora.group(1), is_bias=False)
            entries.setdefault(target_k, {})["dora_scale"] = v
            continue

        m_diff_b = re.match(r"^(.+?)\.(?:diff_b|lora_bias)$", k)
        if m_diff_b:
            target_k = _normalize_lora_base_to_key(m_diff_b.group(1), is_bias=True)
            entries.setdefault(target_k, {})["diff"] = v
            continue

        m_legacy_bias_diff = re.match(r"^(.+?)(?:\.|_)bias\.diff$", k)
        if m_legacy_bias_diff:
            target_k = _normalize_lora_base_to_key(m_legacy_bias_diff.group(1), is_bias=True)
            entries.setdefault(target_k, {})["diff"] = v
            continue

        m_diff = re.match(r"^(.+?)\.diff$", k)
        if m_diff:
            target_k = _normalize_lora_base_to_key(m_diff.group(1), is_bias=False)
            entries.setdefault(target_k, {})["diff"] = v
            continue

    return entries


def _is_valid_direct_entry(val: dict[str, Any]) -> bool:
    if val.get("diff") is not None:
        return True
    if val.get("up") is not None and val.get("down") is not None:
        return True
    if all(val.get(k) is not None for k in ("hada_w1_a", "hada_w1_b", "hada_w2_a", "hada_w2_b")):
        return True
    has_w1 = val.get("lokr_w1") is not None or (
        val.get("lokr_w1_a") is not None and val.get("lokr_w1_b") is not None
    )
    has_w2 = val.get("lokr_w2") is not None or (
        val.get("lokr_w2_a") is not None and val.get("lokr_w2_b") is not None
    )
    return has_w1 and has_w2


def _materialize_loha_dict(
    entry: dict[str, Any],
    strength: float,
    compute_dtype: torch.dtype,
    device: torch.device | str,
) -> torch.Tensor | None:
    w1_a = entry.get("hada_w1_a")
    w1_b = entry.get("hada_w1_b")
    w2_a = entry.get("hada_w2_a")
    w2_b = entry.get("hada_w2_b")
    if w1_a is None or w1_b is None or w2_a is None or w2_b is None:
        return None

    t1 = entry.get("hada_t1")
    t2 = entry.get("hada_t2")

    w1_a_t = w1_a.to(device=device, dtype=compute_dtype)
    w1_b_t = w1_b.to(device=device, dtype=compute_dtype)
    w2_a_t = w2_a.to(device=device, dtype=compute_dtype)
    w2_b_t = w2_b.to(device=device, dtype=compute_dtype)

    if t1 is not None:
        t1_t = t1.to(device=device, dtype=compute_dtype)
        m1 = torch.einsum("i j k l, j r, i p -> p r k l", t1_t, w1_b_t, w1_a_t)
    else:
        m1 = w1_a_t @ w1_b_t

    if t2 is not None:
        t2_t = t2.to(device=device, dtype=compute_dtype)
        m2 = torch.einsum("i j k l, j r, i p -> p r k l", t2_t, w2_b_t, w2_a_t)
    else:
        m2 = w2_a_t @ w2_b_t

    rank = int(w1_b.shape[0])
    alpha = entry.get("alpha")
    scale = (float(alpha) / float(max(1, rank))) if alpha is not None else 1.0
    return (m1 * m2) * (scale * float(strength))


def _materialize_lokr_dict(
    entry: dict[str, Any],
    strength: float,
    compute_dtype: torch.dtype,
    device: torch.device | str,
) -> torch.Tensor | None:
    w1 = entry.get("lokr_w1")
    w1_a = entry.get("lokr_w1_a")
    w1_b = entry.get("lokr_w1_b")
    w2 = entry.get("lokr_w2")
    w2_a = entry.get("lokr_w2_a")
    w2_b = entry.get("lokr_w2_b")
    t2 = entry.get("lokr_t2")

    factorized_rank: int | None = None

    if w1 is not None:
        w1_t = w1.to(device=device, dtype=compute_dtype)
    elif w1_a is not None and w1_b is not None:
        w1_t = w1_a.to(device=device, dtype=compute_dtype) @ w1_b.to(
            device=device, dtype=compute_dtype
        )
        factorized_rank = int(w1_b.shape[0])
    else:
        return None

    if w2 is not None:
        w2_t = w2.to(device=device, dtype=compute_dtype)
    elif w2_a is not None and w2_b is not None:
        w2_a_t = w2_a.to(device=device, dtype=compute_dtype)
        w2_b_t = w2_b.to(device=device, dtype=compute_dtype)
        if t2 is not None:
            t2_t = t2.to(device=device, dtype=compute_dtype)
            w2_t = torch.einsum("i j k l, j r, i p -> p r k l", t2_t, w2_b_t, w2_a_t)
        elif w2_a_t.ndim == 2 and w2_b_t.ndim == 2:
            w2_t = w2_a_t @ w2_b_t
        else:
            w2_t = (w2_a_t.flatten(1) @ w2_b_t.flatten(1)).reshape(
                w2_a_t.shape[0], *w2_b_t.shape[1:]
            )
        factorized_rank = int(w2_b.shape[0])
    else:
        return None

    if w2_t.ndim > 2 and w1_t.ndim == 2:
        w1_kron = w1_t.reshape(w1_t.shape[0], w1_t.shape[1], *([1] * (w2_t.ndim - 2)))
        delta = torch.kron(w1_kron, w2_t)
    else:
        delta = torch.kron(w1_t, w2_t)

    alpha = entry.get("alpha")
    if factorized_rank is not None and alpha is not None:
        scale = float(alpha) / float(max(1, factorized_rank))
    else:
        scale = 1.0
    return delta * (scale * float(strength))


def _infer_adapter_output_shape(adapter: Any) -> tuple[int, ...] | None:
    weights = getattr(adapter, "weights", None)
    if weights is None and isinstance(adapter, tuple) and len(adapter) >= 2:
        weights = adapter[1]
    if not isinstance(weights, tuple | list) or len(weights) < 2:
        return None

    name = getattr(adapter, "name", None)
    if name is None and isinstance(adapter, tuple) and isinstance(adapter[0], str):
        name = adapter[0]

    if name == "lokr" and len(weights) >= 6:
        w1, w2, _alpha, w1_a, w1_b, w2_a, w2_b = (
            weights[0],
            weights[1],
            weights[2],
            weights[3] if len(weights) > 3 else None,
            weights[4] if len(weights) > 4 else None,
            weights[5] if len(weights) > 5 else None,
            weights[6] if len(weights) > 6 else None,
        )
        m1 = w1.shape[0] if w1 is not None else (w1_a.shape[0] if w1_a is not None else None)
        n1 = w1.shape[1] if w1 is not None else (w1_b.shape[1] if w1_b is not None else None)
        m2 = w2.shape[0] if w2 is not None else (w2_a.shape[0] if w2_a is not None else None)
        n2 = w2.shape[1] if w2 is not None else (w2_b.shape[1] if w2_b is not None else None)
        if m1 is not None and n1 is not None and m2 is not None and n2 is not None:
            extra = (
                w2.shape[2:]
                if (w2 is not None and w2.ndim > 2)
                else (w2_b.shape[2:] if (w2_b is not None and w2_b.ndim > 2) else ())
            )
            return (m1 * m2, n1 * n2, *extra)
        return None

    if name == "loha" and len(weights) >= 2:
        w1_a, w1_b = weights[0], weights[1]
        if hasattr(w1_a, "shape") and hasattr(w1_b, "shape"):
            return (w1_a.shape[0], w1_b.shape[1], *w1_b.shape[2:])
        return None

    if hasattr(weights[0], "shape") and hasattr(weights[1], "shape"):
        return (weights[0].shape[0], weights[1].shape[1], *weights[1].shape[2:])
    return None


def materialize_single_lora_entry(
    patch_entry: Any,
    strength: float,
    dtype: torch.dtype,
    device: torch.device | str,
) -> torch.Tensor | None:
    """
    Computes the full-rank delta tensor ΔW in `dtype` on `device` from a direct parsed dict,
    a ComfyUI WeightAdapterBase object, or a legacy comfy.lora patch tuple.
    """
    if abs(strength) <= 1e-9:
        return None

    compute_dtype = torch.float32 if dtype in _FP8_DTYPES else dtype

    if isinstance(patch_entry, dict):
        eff_strength = float(strength) * float(patch_entry.get("scale", 1.0))
        if abs(eff_strength) <= 1e-9:
            return None

        if patch_entry.get("diff") is not None:
            res = patch_entry["diff"].to(device=device, dtype=compute_dtype) * eff_strength
            return res.to(dtype=dtype) if compute_dtype != dtype else res

        if patch_entry.get("hada_w1_a") is not None:
            res = _materialize_loha_dict(patch_entry, eff_strength, compute_dtype, device)
            return res.to(dtype=dtype) if (res is not None and compute_dtype != dtype) else res

        if (
            patch_entry.get("lokr_w1") is not None
            or patch_entry.get("lokr_w1_a") is not None
            or patch_entry.get("lokr_w2") is not None
            or patch_entry.get("lokr_w2_a") is not None
        ):
            res = _materialize_lokr_dict(patch_entry, eff_strength, compute_dtype, device)
            return res.to(dtype=dtype) if (res is not None and compute_dtype != dtype) else res

        up = patch_entry.get("up")
        down = patch_entry.get("down")
        if up is None or down is None:
            return None

        rank = int(down.shape[0])
        alpha = patch_entry.get("alpha")
        scale = (float(alpha) / float(max(1, rank))) if alpha is not None else 1.0
        scale *= eff_strength

        up_t = up.to(device=device, dtype=compute_dtype)
        down_t = down.to(device=device, dtype=compute_dtype)
        mid = patch_entry.get("mid")
        if mid is not None:
            mid_t = mid.to(device=device, dtype=compute_dtype)
            res = (
                torch.einsum(
                    "i j k l, j r, p i -> p r k l",
                    mid_t,
                    down_t.squeeze(-1).squeeze(-1),
                    up_t.squeeze(-1).squeeze(-1),
                )
                * scale
            )
        elif up_t.ndim == 2 and down_t.ndim == 2:
            res = (up_t @ down_t) * scale
        else:
            res = (up_t.flatten(1) @ down_t.flatten(1)).reshape(
                up_t.shape[0], *down_t.shape[1:]
            ) * scale
        return res.to(dtype=dtype) if compute_dtype != dtype else res

    # Modern ComfyUI WeightAdapterBase objects (LoRA, LoHa, LoKr, OFT, BOFT, GLoRA, etc.)
    if hasattr(patch_entry, "calculate_weight") or hasattr(patch_entry, "weights"):
        out_shape = _infer_adapter_output_shape(patch_entry)
        if out_shape is not None and hasattr(comfy.lora, "calculate_weight"):
            try:
                zero_w = torch.zeros(out_shape, dtype=compute_dtype, device=device)
                patched = comfy.lora.calculate_weight(
                    [(float(strength), patch_entry, 1.0, None, None)],
                    zero_w,
                    "lora_key",
                    intermediate_dtype=compute_dtype,
                )
                return patched.to(dtype=dtype)
            except Exception as exc:
                print(f"[KittenMerger] WARNING: Adapter materialization failed: {exc}")
                return None

    # Legacy comfy.lora tuple format
    if isinstance(patch_entry, tuple) and len(patch_entry) >= 2:
        p_type = patch_entry[0]
        p_data = patch_entry[1]

        if p_type == "diff" and isinstance(p_data, tuple | list) and len(p_data) >= 1:
            res = p_data[0].to(device=device, dtype=compute_dtype) * float(strength)
            return res.to(dtype=dtype) if compute_dtype != dtype else res

        adapter = p_data if isinstance(p_data, tuple) else patch_entry
        if isinstance(adapter, tuple) and len(adapter) >= 2 and isinstance(adapter[0], str):
            a_type = adapter[0]
            a_vals = adapter[1]
            if a_type == "lora" and isinstance(a_vals, tuple | list) and len(a_vals) >= 2:
                up, down = a_vals[0], a_vals[1]
                alpha = a_vals[2] if len(a_vals) > 2 else None
                mid = a_vals[3] if len(a_vals) > 3 else None
                if mid is None:
                    rank = int(down.shape[0])
                    scale = (float(alpha) / float(max(1, rank))) if alpha is not None else 1.0
                    scale *= float(strength)
                    up_t = up.to(device=device, dtype=compute_dtype)
                    down_t = down.to(device=device, dtype=compute_dtype)
                    if up_t.ndim == 2 and down_t.ndim == 2:
                        res = (up_t @ down_t) * scale
                    else:
                        res = (up_t.flatten(1) @ down_t.flatten(1)).reshape(
                            up_t.shape[0], *down_t.shape[1:]
                        ) * scale
                    return res.to(dtype=dtype) if compute_dtype != dtype else res

        out_shape = _infer_adapter_output_shape(adapter)
        if out_shape is not None and hasattr(comfy.lora, "calculate_weight"):
            try:
                zero_w = torch.zeros(out_shape, dtype=compute_dtype, device=device)
                patched = comfy.lora.calculate_weight(
                    [(float(strength), adapter, 1.0, None, None)],
                    zero_w,
                    "lora_key",
                    intermediate_dtype=compute_dtype,
                )
                return patched.to(dtype=dtype)
            except Exception as exc:
                print(f"[KittenMerger] WARNING: Legacy tuple materialization failed: {exc}")

    return None


def apply_dora_to_base_weight(
    base_weight: torch.Tensor,
    unscaled_delta: torch.Tensor,
    dora_scale: torch.Tensor | None,
    multiplier: float,
) -> torch.Tensor:
    """
    Applies true DoRA weight decomposition to `base_weight` on the GPU:
      1. Full directional weight: W_combined = W_0 + ΔW_unscaled
      2. Row-normalize W_combined and scale by `dora_scale`:
         W_dora = (dora_scale / ||W_combined||_row) * W_combined
      3. Apply stage multiplier: W_0 + multiplier * (W_dora - W_0)
    """
    if dora_scale is None:
        return base_weight + float(multiplier) * unscaled_delta

    d_scale = dora_scale.to(device=base_weight.device, dtype=base_weight.dtype)
    while d_scale.ndim < base_weight.ndim:
        d_scale = d_scale.unsqueeze(-1)

    combined = base_weight + unscaled_delta
    dims = tuple(range(1, combined.ndim))
    weight_norm = torch.linalg.vector_norm(combined, dim=dims, keepdim=True).clamp(min=1e-6)
    dora_target = combined * (d_scale / weight_norm)

    if abs(float(multiplier) - 1.0) <= 1e-7:
        return dora_target
    return base_weight + float(multiplier) * (dora_target - base_weight)


class _DummyInnerModel:
    def __init__(self, state_dict_fn: Any) -> None:
        self._state_dict_fn = state_dict_fn

    def state_dict(self) -> dict[str, torch.Tensor]:
        return self._state_dict_fn()


class KittenLoRAModel:
    """
    A ModelPatcher-compatible wrapper representing a pure standalone LoRA/DoRA/LoHa/LoKr
    (or merged LoRA). Can be wired directly into AnimaModelMerger or ModelMergeInspector
    on MODEL slots, materializing ΔW tensors at the Merger's exact calculation precision.
    """

    def __init__(
        self,
        lora_entries: dict[str, Any] | None = None,
        strength: float = 1.0,
        precomputed_sd: dict[str, torch.Tensor] | None = None,
        name: str = "lora",
        dora_scales_passthrough: dict[str, torch.Tensor] | None = None,
        dora_scales_merged: dict[str, torch.Tensor] | None = None,
    ) -> None:
        self._kitten_is_lora = True
        self._kitten_merged = False
        self._kitten_stage_id: str | None = None
        self._kitten_source_id: str | None = None
        self._kitten_forced_dtype: torch.dtype | None = None
        self._kitten_display_name = clean_model_display_name(name)
        self._kitten_instance_id = uuid.uuid4()
        self.name = name
        self.strength = float(strength)
        self.lora_entries: dict[str, Any] = dict(lora_entries) if lora_entries else {}
        self._precomputed_sd: dict[str, torch.Tensor] | None = (
            dict(precomputed_sd) if precomputed_sd is not None else None
        )
        self._dora_scales_passthrough: dict[str, torch.Tensor] = (
            dict(dora_scales_passthrough) if dora_scales_passthrough is not None else {}
        )
        self._dora_scales_merged: dict[str, torch.Tensor] = (
            dict(dora_scales_merged) if dora_scales_merged is not None else {}
        )
        self._cached_fp32_sd: dict[str, torch.Tensor] | None = None
        self.patches: dict[str, list[Any]] = {}
        self.patches_uuid = uuid.uuid4()
        self.model = _DummyInnerModel(self._get_default_state_dict)

    def _get_default_state_dict(self) -> dict[str, torch.Tensor]:
        if self._precomputed_sd is not None and not self.lora_entries:
            return self._precomputed_sd
        if self._cached_fp32_sd is None:
            device = comfy.model_management.get_torch_device()
            self._cached_fp32_sd = self.materialize_state_dict(dtype=torch.float32, device=device)
        return self._cached_fp32_sd

    def get_key_set(self) -> set[str]:
        keys = set(self.lora_entries.keys()) if self.lora_entries else set()
        if self._precomputed_sd:
            keys |= set(self._precomputed_sd.keys())
        return keys

    def get_dora_scale(self, key: str, mode: str = "passthrough") -> torch.Tensor | None:
        if mode == "drop":
            return None
        if mode == "merge" and key in self._dora_scales_merged:
            return self._dora_scales_merged[key]
        if key in self._dora_scales_passthrough:
            return self._dora_scales_passthrough[key]
        if key in self._dora_scales_merged:
            return self._dora_scales_merged[key]
        entry = self.lora_entries.get(key)
        if isinstance(entry, dict):
            return entry.get("dora_scale")
        return None

    def materialize_key(
        self,
        key: str,
        dtype: torch.dtype | None = torch.float32,
        device: torch.device | str | None = None,
    ) -> torch.Tensor | None:
        target_dt = dtype if dtype is not None else (self._kitten_forced_dtype or torch.float32)
        target_dev = device if device is not None else comfy.model_management.get_torch_device()
        if self._precomputed_sd and key in self._precomputed_sd:
            t = self._precomputed_sd.get(key)
            if t is not None:
                return t.to(device=target_dev, dtype=target_dt)
        entry = self.lora_entries.get(key)
        if entry is None:
            return None
        return materialize_single_lora_entry(
            entry, self.strength, dtype=target_dt, device=target_dev
        )

    def materialize_state_dict(
        self,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str | None = None,
    ) -> dict[str, torch.Tensor]:
        if self._precomputed_sd is not None and not self.lora_entries:
            return {
                k: v.to(dtype=dtype).contiguous().cpu()
                for k, v in self._precomputed_sd.items()
                if v is not None
            }

        target_dev = device if device is not None else comfy.model_management.get_torch_device()
        out_sd: dict[str, torch.Tensor] = {}
        if self.lora_entries:
            keys = list(self.lora_entries.keys())
            for i in range(0, len(keys), 32):
                for k in keys[i : i + 32]:
                    entry = self.lora_entries[k]
                    delta = materialize_single_lora_entry(
                        entry, self.strength, dtype=dtype, device=target_dev
                    )
                    if delta is not None:
                        out_sd[k] = delta.detach().cpu().contiguous()
                gc.collect()
        if self._precomputed_sd:
            for k, v in self._precomputed_sd.items():
                if v is not None:
                    out_sd[k] = v.to(dtype=dtype).contiguous().cpu()
        return out_sd

    def clone(self) -> "KittenLoRAModel":
        cloned = KittenLoRAModel(
            lora_entries=self.lora_entries,
            strength=self.strength,
            precomputed_sd=dict(self._precomputed_sd) if self._precomputed_sd is not None else None,
            name=self.name,
            dora_scales_passthrough=self._dora_scales_passthrough,
            dora_scales_merged=self._dora_scales_merged,
        )
        cloned._kitten_merged = self._kitten_merged
        cloned._kitten_stage_id = self._kitten_stage_id
        cloned._kitten_source_id = self._kitten_source_id
        cloned._kitten_forced_dtype = self._kitten_forced_dtype
        cloned._kitten_display_name = self._kitten_display_name
        cloned._kitten_instance_id = self._kitten_instance_id
        cloned.patches = {k: list(v) for k, v in self.patches.items()}
        cloned.patches_uuid = self.patches_uuid
        return cloned

    def add_patches(
        self,
        patches: dict[str, Any],
        strength_patch: float = 1.0,
        strength_model: float = 1.0,
    ) -> list[str]:
        base_sd = self._get_default_state_dict()
        updated = dict(base_sd)
        for k, p_val in patches.items():
            if isinstance(p_val, tuple) and len(p_val) >= 2 and p_val[0] == "diff":
                diff_t = p_val[1][0]
                if k in updated and updated[k].shape == diff_t.shape:
                    updated[k] = (
                        updated[k].float() * float(strength_model)
                        + diff_t.float() * float(strength_patch)
                    ).to(dtype=updated[k].dtype)
                else:
                    updated[k] = (diff_t.float() * float(strength_patch)).to(dtype=diff_t.dtype)
        self.lora_entries.clear()
        self._precomputed_sd = updated
        self._cached_fp32_sd = updated
        self._kitten_instance_id = uuid.uuid4()
        self.patches_uuid = uuid.uuid4()
        return list(patches.keys())


class AnimaDiffusionLoader:
    """
    2-in-1 Diffusion / Checkpoint Loader that lists models from both `diffusion_models` (and `unet`)
    and `checkpoints` (`Stable-diffusion`), loading ONLY the diffusion model (DiT/UNet) weights
    without reading CLIP, T5, Qwen, or VAE weights into memory.
    """

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        diff_files = folder_paths.get_filename_list("diffusion_models") or []
        ckpt_files = folder_paths.get_filename_list("checkpoints") or []

        combined = [f"[diffusion_models] {f}" for f in sorted(diff_files, key=natural_sort_key)]
        combined.extend(f"[checkpoints] {f}" for f in sorted(ckpt_files, key=natural_sort_key))

        if not combined:
            combined = ["No models found in diffusion_models or checkpoints"]

        dtype_choices = ["auto (native)", "bf16", "fp16", "fp32"]
        if "fp8_e4m3fn" in DTYPE_MAP:
            dtype_choices.append("fp8_e4m3fn")
        if "fp8_e5m2" in DTYPE_MAP:
            dtype_choices.append("fp8_e5m2")

        return {
            "required": {
                "model_name": (
                    combined,
                    {
                        "tooltip": (
                            "Loads from either diffusion_models or checkpoints (Stable-diffusion). "
                            "If you move a misplaced file between the two folders later, it will "
                            "still be found automatically."
                        ),
                    },
                ),
                "weight_dtype": (
                    dtype_choices,
                    {
                        "default": "auto (native)",
                        "tooltip": (
                            "auto (native) keeps the file's native precision in RAM (usually bf16) "
                            "while Anima Model Merger automatically upcasts to its own precision "
                            "(fp32/fp64) during merge math."
                        ),
                    },
                ),
            }
        }

    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "load_model"
    CATEGORY = "kitten_merger/loaders"

    def _resolve_path(self, model_name: str) -> str:
        m = re.match(r"^\[(diffusion_models|checkpoints)\]\s*(.+)$", str(model_name).strip())
        if m:
            primary_folder, rel_name = m.group(1), m.group(2)
            fallback_folder = (
                "checkpoints" if primary_folder == "diffusion_models" else "diffusion_models"
            )
        else:
            primary_folder, fallback_folder = "diffusion_models", "checkpoints"
            rel_name = str(model_name).strip()

        p = folder_paths.get_full_path(primary_folder, rel_name)
        if p and os.path.isfile(p):
            return p

        p_alt = folder_paths.get_full_path(fallback_folder, rel_name)
        if p_alt and os.path.isfile(p_alt):
            return p_alt

        raise FileNotFoundError(
            f"AnimaDiffusionLoader: Could not find '{rel_name}' in either 'diffusion_models' or 'checkpoints'."
        )

    def _load_diffusion_only_sd(
        self, ckpt_path: str
    ) -> tuple[dict[str, torch.Tensor], dict[str, str] | None]:
        if ckpt_path.lower().endswith((".safetensors", ".sft")):
            sd: dict[str, torch.Tensor] = {}
            with safe_open(ckpt_path, framework="pt", device="cpu") as f:
                metadata = f.metadata()
                all_keys = list(f.keys())
                has_explicit_diff_prefix = any(
                    k.startswith(("model.diffusion_model.", "diffusion_model.", "net."))
                    for k in all_keys
                )

                for k in all_keys:
                    if k.startswith(NON_DIFFUSION_PREFIXES):
                        continue
                    if has_explicit_diff_prefix and not k.startswith(DIFFUSION_ROOT_PREFIXES):
                        continue
                    sd[k] = f.get_tensor(k)
            return sd, metadata

        loaded = comfy.utils.load_torch_file(ckpt_path, safe_load=True, return_metadata=True)
        if isinstance(loaded, tuple) and len(loaded) == 2:
            raw_sd, metadata = loaded
        else:
            raw_sd, metadata = loaded, None

        has_explicit_diff_prefix = any(
            k.startswith(("model.diffusion_model.", "diffusion_model.", "net.")) for k in raw_sd
        )
        sd = {
            k: v
            for k, v in raw_sd.items()
            if not k.startswith(NON_DIFFUSION_PREFIXES)
            and (not has_explicit_diff_prefix or k.startswith(DIFFUSION_ROOT_PREFIXES))
        }
        del raw_sd
        return sd, metadata

    def load_model(self, model_name: str, weight_dtype: str = "auto (native)") -> tuple[Any]:
        ckpt_path = self._resolve_path(model_name)
        model_options: dict[str, Any] = {}
        if weight_dtype in DTYPE_MAP:
            model_options["dtype"] = DTYPE_MAP[weight_dtype]

        sd, metadata = self._load_diffusion_only_sd(ckpt_path)

        model = None
        if hasattr(comfy.sd, "load_diffusion_model_state_dict"):
            sig = inspect.signature(comfy.sd.load_diffusion_model_state_dict)
            if "metadata" in sig.parameters:
                model = comfy.sd.load_diffusion_model_state_dict(
                    sd, model_options=model_options, metadata=metadata
                )
            else:
                model = comfy.sd.load_diffusion_model_state_dict(sd, model_options=model_options)

        if model is None:
            out = comfy.sd.load_checkpoint_guess_config(
                ckpt_path,
                output_vae=False,
                output_clip=False,
                embedding_directory=folder_paths.get_folder_paths("embeddings"),
                model_options=model_options,
            )
            model = out[0]

        model._kitten_display_name = clean_model_display_name(model_name)
        return (model,)


class AnimaLoRALoader:
    """
    Pure LoRA Loader that outputs a MODEL-compatible KittenLoRAModel (or patches an optional
    base_model if connected). When wired into Anima Model Merger, ΔW is computed directly at
    the Merger's calculation precision (fp32 / fp64 / bf16).
    """

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        lora_files = sorted(folder_paths.get_filename_list("loras") or [], key=natural_sort_key)
        if not lora_files:
            lora_files = ["No LoRAs found"]

        return {
            "required": {
                "lora_name": (
                    lora_files,
                    {
                        "tooltip": (
                            "Select a LoRA from models/loras. Connect the output directly to "
                            "Anima Model Merger or Model Inspector as a MODEL wire."
                        ),
                    },
                ),
                "strength": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": -10.0,
                        "max": 10.0,
                        "step": 0.01,
                        "tooltip": "Multiplier applied to the LoRA deltas.",
                    },
                ),
            },
            "optional": {
                "base_model": (
                    "MODEL",
                    {
                        "tooltip": (
                            "Leave disconnected to output a pure standalone LoRA for Anima Model "
                            "Merger / Inspector. Connect a model (or another LoRA) to stack/apply directly."
                        ),
                    },
                ),
            },
        }

    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "load_lora"
    CATEGORY = "kitten_merger/loaders"

    def _parse_lora_file(self, lora_path: str) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
        lora_sd = comfy.utils.load_torch_file(lora_path, safe_load=True)
        entries: dict[str, Any] = {}

        direct_entries = parse_direct_lora_pairs(lora_sd)
        for k, val in direct_entries.items():
            if _is_valid_direct_entry(val):
                entries[k] = val

        has_exotic_keys = any(
            marker in k
            for k in lora_sd
            for marker in (".oft_", ".boft_", ".a1.", ".a2.", ".b1.", ".b2.")
        )
        if (not entries or has_exotic_keys) and hasattr(comfy.lora, "load_lora"):
            with contextlib.suppress(Exception):
                loaded_patches = comfy.lora.load_lora(lora_sd, ANIMA_LORA_KEY_MAP)
                for k, p_entry in loaded_patches.items():
                    full_k = (
                        k
                        if k.startswith("diffusion_model.")
                        else f"diffusion_model.{strip_diffusion_prefix(k)}"
                    )
                    if full_k not in entries:
                        entries[full_k] = p_entry

        return entries, lora_sd

    def load_lora(
        self,
        lora_name: str,
        strength: float = 1.0,
        base_model: Any = None,
    ) -> tuple[Any]:
        lora_path = folder_paths.get_full_path("loras", lora_name)
        if not lora_path or not os.path.isfile(lora_path):
            raise FileNotFoundError(f"AnimaLoRALoader: Could not find LoRA '{lora_name}'.")

        entries, raw_lora_sd = self._parse_lora_file(lora_path)
        clean_lora_name = clean_model_display_name(lora_name)

        if base_model is None:
            dora_pt = {
                k: v["dora_scale"]
                for k, v in entries.items()
                if isinstance(v, dict) and v.get("dora_scale") is not None
            }
            lora_model = KittenLoRAModel(
                lora_entries=entries,
                strength=strength,
                name=clean_lora_name,
                dora_scales_passthrough=dora_pt,
                dora_scales_merged=dora_pt,
            )
            return (lora_model,)

        if getattr(base_model, "_kitten_is_lora", False):
            device = comfy.model_management.get_torch_device()
            base_sd = base_model.materialize_state_dict(dtype=torch.float32, device=device)
            new_lora = KittenLoRAModel(
                lora_entries=entries, strength=strength, name=clean_lora_name
            )
            add_sd = new_lora.materialize_state_dict(dtype=torch.float32, device=device)

            combined_sd = dict(base_sd)
            for k, delta_t in add_sd.items():
                if k in combined_sd and combined_sd[k].shape == delta_t.shape:
                    combined_sd[k] = (combined_sd[k] + delta_t).contiguous()
                else:
                    combined_sd[k] = delta_t.contiguous()

            dora_pt = dict(getattr(base_model, "_dora_scales_passthrough", {}) or {})
            for k, v in entries.items():
                if isinstance(v, dict) and v.get("dora_scale") is not None and k not in dora_pt:
                    dora_pt[k] = v["dora_scale"]

            stacked = KittenLoRAModel(
                precomputed_sd=combined_sd,
                strength=1.0,
                name=f"{getattr(base_model, '_kitten_display_name', 'lora')}+{clean_lora_name}",
                dora_scales_passthrough=dora_pt,
                dora_scales_merged=dora_pt,
            )
            return (stacked,)

        key_map: dict[str, str] = {}
        if hasattr(comfy.lora, "model_lora_keys_unet"):
            key_map = comfy.lora.model_lora_keys_unet(base_model.model, key_map)
        key_map.update(ANIMA_LORA_KEY_MAP)

        loaded = comfy.lora.load_lora(raw_lora_sd, key_map)
        cloned = base_model.clone()
        cloned.add_patches(loaded, strength)
        base_disp = getattr(base_model, "_kitten_display_name", None)
        cloned._kitten_display_name = (
            f"{base_disp}+{clean_lora_name}" if base_disp else clean_lora_name
        )
        return (cloned,)
