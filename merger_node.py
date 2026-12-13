import gc
import json
import re
import threading
import time
import uuid
import weakref
from typing import Any

import comfy.model_management
import comfy.sd
import comfy.utils
import torch

from .loader_nodes import (
    KittenLoRAModel,
    apply_dora_to_base_weight,
    materialize_single_lora_entry,
)
from .utils import (
    EPSILON,
    MAX_DYNAMIC_MODELS,
    ZERO_INIT_SUFFIXES,
    DynamicModelInputs,
    MergerSchemaPayload,
    convert_lora_entries_to_tier,
    convert_state_dict_to_tier,
    detect_block_tier,
    get_model_signature,
    inspect_tensor_diff,
    inspect_tensor_stats,
    is_tensor_zero_fast,
    materialize_patched_state_dict,
    natural_sort_key,
    parse_key_for_block,
    send_kitten_progress,
    strip_diffusion_prefix,
)

MAX_MERGE_STAGES = 32
MAX_TOTAL_MODEL_OUTPUTS = MAX_DYNAMIC_MODELS + MAX_MERGE_STAGES
MAX_SOURCE_STATS_CACHE = 64
MAX_NODE_CACHE_ENTRIES = 8
ZERO_FIX_TOLERANCE = 1e-3

EMBEDDER_PREFIXES: tuple[str, ...] = (
    "pos_embedder.",
    "x_embedder.",
    "t_embedder.",
    "t_embedding_norm.",
)

ADAPTER_STATIC_SUB_PREFIXES: tuple[str, ...] = (
    "llm_adapter.embed.",
    "llm_adapter.norm.",
    "llm_adapter.out_proj.",
)

BLOCK_SUB_LAYERS: tuple[str, ...] = (
    "adaln_modulation_self_attn",
    "adaln_modulation_cross_attn",
    "adaln_modulation_mlp",
    "self_attn",
    "cross_attn",
    "mlp",
)

FINAL_SUB_PREFIXES: tuple[str, ...] = (
    "final_layer.adaln_modulation.",
    "final_layer.linear.",
)

VALID_OPS: tuple[str, ...] = ("ws", "add", "sub", "add_diff", "cosine_a", "cosine_b")


class VirtualStageModel:
    """
    Lightweight placeholder for an intermediate stage (e.g. s1..s4) that has no downstream
    MODEL wires. Takes 0 MB of RAM while allowing ModelMergeInspector to evaluate it per-key.
    """

    def __init__(
        self,
        stage_id: str,
        display_name: str | None = None,
        is_lora: bool = False,
    ) -> None:
        self._kitten_is_virtual_stage = True
        self._kitten_merged = True
        self._kitten_stage_id = stage_id
        self._kitten_source_id: str | None = None
        self._kitten_is_lora = is_lora
        self._kitten_display_name = display_name or stage_id
        self._kitten_instance_id = uuid.uuid4()
        self.patches: dict[str, list[Any]] = {}
        self.patches_uuid = f"{stage_id}:{self._kitten_instance_id.hex}"
        self.model = self

    def state_dict(self) -> dict[str, torch.Tensor]:
        raise RuntimeError(
            f"VirtualStageModel '{self._kitten_stage_id}' has no tensors. "
            "Wire its MODEL output from Anima Model Merger to materialize it."
        )

    def clone(self) -> "VirtualStageModel":
        return VirtualStageModel(
            self._kitten_stage_id,
            display_name=self._kitten_display_name,
            is_lora=self._kitten_is_lora,
        )


def resolve_key_hierarchy(clean_key: str) -> tuple[str | None, str | None, str]:
    if clean_key.startswith("blocks."):
        parts = clean_key.split(".")
        if len(parts) >= 3:
            b_prefix = f"blocks.{parts[1]}."
            sub_prefix = f"{b_prefix}{parts[2]}."
            return b_prefix, sub_prefix, clean_key
        if len(parts) >= 2:
            return f"blocks.{parts[1]}.", None, clean_key

    if clean_key.startswith("llm_adapter."):
        for sub_p in ADAPTER_STATIC_SUB_PREFIXES:
            if clean_key.startswith(sub_p):
                return "llm_adapter.", sub_p, clean_key
        m_blk = re.match(r"^(llm_adapter\.blocks\.\d+\.)", clean_key)
        if m_blk:
            return "llm_adapter.", m_blk.group(1), clean_key
        return "llm_adapter.", None, clean_key

    for emb_p in EMBEDDER_PREFIXES:
        if clean_key.startswith(emb_p):
            return "embedders.", emb_p, clean_key

    if clean_key.startswith("final_layer."):
        for fin_p in FINAL_SUB_PREFIXES:
            if clean_key.startswith(fin_p):
                return "final_layer.", fin_p, clean_key
        return "final_layer.", None, clean_key

    return None, None, clean_key


def resolve_weight_and_op_for_key(
    clean_key: str,
    stage_data: dict[str, Any],
    runtime_overrides: dict[str, float] | None = None,
) -> tuple[float, str, bool, bool]:
    overrides = stage_data.get("overrides") or {}
    op_overrides = stage_data.get("op_overrides") or {}
    rt = runtime_overrides or {}
    global_ratio = float(stage_data.get("global_ratio", 0.5))
    global_op = stage_data.get("global_op", "ws")
    if global_op not in VALID_OPS:
        global_op = "ws"

    lvl1, lvl2, lvl3 = resolve_key_hierarchy(clean_key)

    w = global_ratio
    w_over = False
    for lvl in (lvl3, lvl2, lvl1):
        if not lvl:
            continue
        if lvl in overrides:
            w, w_over = float(overrides[lvl]), True
            break
        if lvl in rt:
            w, w_over = float(rt[lvl]), True
            break

    op = global_op
    op_over = False
    for lvl in (lvl3, lvl2, lvl1):
        if lvl and lvl in op_overrides and op_overrides[lvl] in VALID_OPS:
            op, op_over = op_overrides[lvl], True
            break

    return w, op, w_over, op_over


def _sample_lora_entry_is_zero(entry: Any, zero_tol: float) -> bool:
    if entry is None:
        return True
    if isinstance(entry, dict):
        if entry.get("diff") is not None:
            return is_tensor_zero_fast(entry["diff"], zero_tol=zero_tol)
        if entry.get("up") is not None and entry.get("down") is not None:
            return is_tensor_zero_fast(entry["up"], zero_tol=zero_tol) or is_tensor_zero_fast(
                entry["down"], zero_tol=zero_tol
            )
        if entry.get("hada_w1_a") is not None:
            return any(
                is_tensor_zero_fast(entry.get(k), zero_tol=zero_tol)
                for k in ("hada_w1_a", "hada_w1_b", "hada_w2_a", "hada_w2_b")
            )
        if entry.get("lokr_w1") is not None or entry.get("lokr_w1_a") is not None:
            w1_zero = (
                is_tensor_zero_fast(entry["lokr_w1"], zero_tol=zero_tol)
                if entry.get("lokr_w1") is not None
                else (
                    is_tensor_zero_fast(entry.get("lokr_w1_a"), zero_tol=zero_tol)
                    or is_tensor_zero_fast(entry.get("lokr_w1_b"), zero_tol=zero_tol)
                )
            )
            w2_zero = (
                is_tensor_zero_fast(entry["lokr_w2"], zero_tol=zero_tol)
                if entry.get("lokr_w2") is not None
                else (
                    is_tensor_zero_fast(entry.get("lokr_w2_a"), zero_tol=zero_tol)
                    or is_tensor_zero_fast(entry.get("lokr_w2_b"), zero_tol=zero_tol)
                )
            )
            return w1_zero or w2_zero
        return True
    if isinstance(entry, torch.Tensor):
        return is_tensor_zero_fast(entry, zero_tol=zero_tol)
    # Non-dict adapter objects/tuples are assumed populated
    return False


def get_cached_source_stats(
    src_id: Any,
    sd: dict[str, Any],
    all_target_keys: list[str],
    stats_cache: dict[Any, dict[str, Any]],
    is_lora: bool = False,
    zero_tol: float = ZERO_FIX_TOLERANCE,
) -> dict[str, Any]:
    if src_id in stats_cache:
        return stats_cache[src_id]

    key_norms: dict[str, float] = {}
    block_gates: dict[int, list[float]] = {}
    block_all: dict[int, list[float]] = {}
    sublayer_max: dict[str, float] = {}

    for k in all_target_keys:
        t = sd.get(k)
        _, b_idx, suffix = parse_key_for_block(k)
        is_gate = suffix is not None and any(suffix.endswith(z) for z in ZERO_INIT_SUFFIXES)

        n = 0.0 if _sample_lora_entry_is_zero(t, zero_tol=zero_tol) else 1.0
        key_norms[k] = n

        if is_lora:
            clean_k = strip_diffusion_prefix(k)
            _, lvl2, _ = resolve_key_hierarchy(clean_k)
            if lvl2:
                sublayer_max[lvl2] = max(sublayer_max.get(lvl2, 0.0), n)

        if b_idx is not None:
            block_all.setdefault(b_idx, []).append(n)
            if is_gate:
                block_gates.setdefault(b_idx, []).append(n)

    entry = {
        "key_norms": key_norms,
        "block_gates": block_gates,
        "block_all": block_all,
        "sublayer_max": sublayer_max,
    }
    if len(stats_cache) >= MAX_SOURCE_STATS_CACHE:
        oldest_key = next(iter(stats_cache))
        stats_cache.pop(oldest_key, None)
    stats_cache[src_id] = entry
    return entry


def compute_stage_zero_fix_overrides(
    model_a_id: Any,
    sd_a: dict[str, Any],
    model_b_id: Any,
    sd_b: dict[str, Any],
    all_target_keys: list[str],
    stats_cache: dict[Any, dict[str, Any]],
    is_a_lora: bool = False,
    is_b_lora: bool = False,
    zero_tol: float = ZERO_FIX_TOLERANCE,
) -> dict[str, float]:
    st_a = get_cached_source_stats(
        model_a_id, sd_a, all_target_keys, stats_cache, is_lora=is_a_lora, zero_tol=zero_tol
    )
    st_b = get_cached_source_stats(
        model_b_id, sd_b, all_target_keys, stats_cache, is_lora=is_b_lora, zero_tol=zero_tol
    )

    key_norms_a = st_a["key_norms"]
    key_norms_b = st_b["key_norms"]
    block_gates_a = st_a["block_gates"]
    block_gates_b = st_b["block_gates"]
    block_all_a = st_a["block_all"]
    block_all_b = st_b["block_all"]
    sublayer_max_a = st_a["sublayer_max"]
    sublayer_max_b = st_b["sublayer_max"]

    muted_blocks_a: set[int] = set()
    muted_blocks_b: set[int] = set()

    for b_idx, norms in block_all_a.items():
        if max(norms) <= zero_tol:
            muted_blocks_a.add(b_idx)
        elif not is_a_lora:
            gates = block_gates_a.get(b_idx, [])
            if gates and max(gates) <= zero_tol:
                muted_blocks_a.add(b_idx)

    for b_idx, norms in block_all_b.items():
        if max(norms) <= zero_tol:
            muted_blocks_b.add(b_idx)
        elif not is_b_lora:
            gates = block_gates_b.get(b_idx, [])
            if gates and max(gates) <= zero_tol:
                muted_blocks_b.add(b_idx)

    leaf_fixes: dict[str, float] = {}
    both_zero_leaves: set[str] = set()
    lvl1_children: dict[str, list[str]] = {}
    lvl2_children: dict[str, list[str]] = {}

    for k in all_target_keys:
        clean_k = strip_diffusion_prefix(k)
        lvl1, lvl2, lvl3 = resolve_key_hierarchy(clean_k)
        if lvl1:
            lvl1_children.setdefault(lvl1, []).append(lvl3)
        if lvl2:
            lvl2_children.setdefault(lvl2, []).append(lvl3)

        _, b_idx, _ = parse_key_for_block(k)

        if is_a_lora:
            a_zero = (
                (b_idx is not None and b_idx in muted_blocks_a)
                or (lvl2 is not None and sublayer_max_a.get(lvl2, 0.0) <= zero_tol)
                or (k in sd_a and key_norms_a.get(k, 0.0) <= zero_tol)
            )
        else:
            a_zero = (key_norms_a.get(k, 0.0) <= zero_tol) or (
                b_idx is not None and b_idx in muted_blocks_a
            )

        if is_b_lora:
            b_zero = (
                (b_idx is not None and b_idx in muted_blocks_b)
                or (lvl2 is not None and sublayer_max_b.get(lvl2, 0.0) <= zero_tol)
                or (k in sd_b and key_norms_b.get(k, 0.0) <= zero_tol)
            )
        else:
            b_zero = (key_norms_b.get(k, 0.0) <= zero_tol) or (
                b_idx is not None and b_idx in muted_blocks_b
            )

        if a_zero and b_zero:
            both_zero_leaves.add(lvl3)
        elif b_zero and not a_zero:
            leaf_fixes[lvl3] = 1.0
        elif a_zero and not b_zero:
            leaf_fixes[lvl3] = 0.0

    if not leaf_fixes:
        return {}

    collapsed = dict(leaf_fixes)

    for lvl2, children in lvl2_children.items():
        active_children = [c for c in children if c not in both_zero_leaves]
        if not active_children:
            continue
        vals = {leaf_fixes.get(c) for c in active_children}
        if len(vals) == 1 and None not in vals:
            target_v = vals.pop()
            if target_v is not None:
                collapsed[lvl2] = target_v
                for c in children:
                    collapsed.pop(c, None)

    for lvl1, children in lvl1_children.items():
        active_children = [c for c in children if c not in both_zero_leaves]
        if not active_children:
            continue
        vals = {leaf_fixes.get(c) for c in active_children}
        if len(vals) == 1 and None not in vals:
            target_v = vals.pop()
            if target_v is not None:
                collapsed[lvl1] = target_v
                for c in children:
                    collapsed.pop(c, None)
                    _, l2, _ = resolve_key_hierarchy(c)
                    if l2:
                        collapsed.pop(l2, None)

    return collapsed


def compute_tensor_cosine_sim(ta: torch.Tensor, tb: torch.Tensor) -> float:
    a_flat = ta.reshape(-1)
    b_flat = tb.reshape(-1)
    norm_a = torch.linalg.norm(a_flat).item()
    norm_b = torch.linalg.norm(b_flat).item()
    if norm_a < 1e-8 or norm_b < 1e-8:
        return 0.0
    sim = torch.dot(a_flat, b_flat).item() / (norm_a * norm_b)
    return max(0.0, min(1.0, sim))


def combine_lineage_dicts(terms: list[tuple[float, dict[str, float] | None]]) -> dict[str, float]:
    combined: dict[str, float] = {}
    for coeff, lin in terms:
        if abs(coeff) <= 1e-9 or not lin:
            continue
        for src_m, src_w in lin.items():
            combined[src_m] = combined.get(src_m, 0.0) + coeff * src_w
    return {k: round(v, 6) for k, v in combined.items() if abs(v) > 1e-6}


def align_sd_keys_to_reference(
    sd: dict[str, Any], clean_to_ref_key: dict[str, str]
) -> dict[str, Any]:
    if not clean_to_ref_key:
        return sd
    aligned: dict[str, Any] = {}
    for k, v in sd.items():
        clean_k = strip_diffusion_prefix(k)
        target_k = clean_to_ref_key.get(clean_k, k)
        aligned[target_k] = v
    return aligned


def eval_dora_scale_for_stage(
    ps: dict[str, Any],
    k: str,
    clean_k: str,
    b_idx: int | None,
    dora_pt_map: dict[str, dict[str, torch.Tensor]],
    dora_mg_map: dict[str, dict[str, torch.Tensor]],
    skipped_blocks_by_source: dict[str, set[int]],
    runtime_zero_ov: dict[str, float] | None = None,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """
    Computes both the Passthrough and Merged `dora_scale` tensors for a LoRA stage.
    Evaluates weight/op first so exact 1.0/0.0 weights never leak dora_scale from an unused branch.
    """
    st = ps["st"]
    model_a_id = ps["model_a_id"]
    model_b_id = ps["model_b_id"]
    model_c_id = ps["model_c_id"]
    has_model_c = ps["has_model_c"]
    rt_ov = runtime_zero_ov if runtime_zero_ov is not None else ps.get("runtime_zero_ov")

    pt_a = dora_pt_map.get(model_a_id, {}).get(k)
    pt_b = dora_pt_map.get(model_b_id, {}).get(k)
    mg_a = dora_mg_map.get(model_a_id, {}).get(k)
    mg_b = dora_mg_map.get(model_b_id, {}).get(k)
    mg_c = dora_mg_map.get(model_c_id, {}).get(k) if has_model_c else None

    w, op, has_w_override, has_op_override = resolve_weight_and_op_for_key(
        clean_k, st, runtime_overrides=rt_ov
    )
    skip_a = skipped_blocks_by_source.get(model_a_id, set())
    skip_b = skipped_blocks_by_source.get(model_b_id, set())
    if b_idx is not None and not has_w_override and not has_op_override and op == "ws":
        if (b_idx in skip_b) and (b_idx not in skip_a):
            w = 1.0
        elif (b_idx in skip_a) and (b_idx not in skip_b):
            w = 0.0

    # Handle exact single-source selection BEFORE falling back between mg_a and mg_b
    if op == "ws":
        if abs(w - 1.0) <= 1e-7:
            return pt_a, mg_a
        if abs(w) <= 1e-7:
            return pt_b, mg_b
    elif (op in ("add", "sub", "add_diff") and abs(w) <= 1e-7) or (
        op in ("cosine_a", "cosine_b") and abs(1.0 - float(w)) <= 1e-7
    ):
        return pt_a, mg_a

    pt_out = pt_a if pt_a is not None else pt_b
    if mg_a is None and mg_b is None:
        return pt_out, None
    if mg_a is None:
        return pt_out, mg_b
    if mg_b is None or mg_a.shape != mg_b.shape:
        return pt_out, mg_a

    orig_dt = mg_a.dtype
    da = mg_a.detach().float()
    db = mg_b.detach().float()

    if op == "ws":
        merged_s = (
            torch.lerp(db, da, float(w)).clamp(min=EPSILON * 100).to(dtype=orig_dt).contiguous()
        )
        return pt_out, merged_s

    if op == "add_diff" and mg_c is not None and mg_c.shape == mg_a.shape:
        dc = mg_c.detach().float()
        merged_s = (
            (da + float(w) * (db - dc)).clamp(min=EPSILON * 100).to(dtype=orig_dt).contiguous()
        )
        return pt_out, merged_s

    if op in ("cosine_a", "cosine_b"):
        t_b = 1.0 - float(w)
        merged_s = (
            torch.lerp(da, db, max(0.0, min(1.0, t_b * 0.5)))
            .clamp(min=EPSILON * 100)
            .to(dtype=orig_dt)
            .contiguous()
        )
        return pt_out, merged_s

    if model_a_id == model_b_id:
        return pt_out, mg_a
    sign = 1.0 if op == "add" else -1.0
    merged_s = (
        (da + sign * float(w) * (db - da)).clamp(min=EPSILON * 100).to(dtype=orig_dt).contiguous()
    )
    return pt_out, merged_s


def eval_single_key_stage_recipe(
    ps: dict[str, Any],
    k: str,
    clean_k: str,
    b_idx: int | None,
    get_calc_tensor_fn: Any,
    skipped_blocks_by_source: dict[str, set[int]],
    get_dora_info_fn: Any = None,
    runtime_zero_ov: dict[str, float] | None = None,
) -> tuple[torch.Tensor | None, bool, bool, float | None]:
    """
    Evaluates a single stage `ps` on a single key `k` on the GPU in `calc_dtype`.
    Returns (merged_gpu_tensor_or_None, is_exact_a, is_exact_b, cosine_k_blend_or_None).
    """
    st = ps["st"]
    model_a_id = ps["model_a_id"]
    model_b_id = ps["model_b_id"]
    model_c_id = ps["model_c_id"]
    has_model_c = ps["has_model_c"]
    is_a_lora = ps["is_a_lora"]
    is_b_lora = ps["is_b_lora"]
    is_c_lora = ps["is_c_lora"]
    both_ab_lora = ps["both_ab_lora"]
    rt_ov = runtime_zero_ov if runtime_zero_ov is not None else ps.get("runtime_zero_ov")

    ta_calc = get_calc_tensor_fn(model_a_id)
    tb_calc = get_calc_tensor_fn(model_b_id)
    tc_calc = get_calc_tensor_fn(model_c_id) if has_model_c else None

    if ta_calc is None and tb_calc is None:
        return None, False, False, None

    if both_ab_lora:
        if ta_calc is None and tb_calc is not None:
            ta_calc = torch.zeros_like(tb_calc)
        elif tb_calc is None and ta_calc is not None:
            tb_calc = torch.zeros_like(ta_calc)
    else:
        if ta_calc is None and is_a_lora and tb_calc is not None:
            return tb_calc, False, True, None
        if tb_calc is None and is_b_lora and ta_calc is not None:
            return ta_calc, True, False, None
        if ta_calc is None:
            return tb_calc, False, True, None
        if tb_calc is None:
            return ta_calc, True, False, None

    if ta_calc is None or tb_calc is None:
        return None, False, False, None

    if ta_calc.shape != tb_calc.shape or not ta_calc.is_floating_point():
        return ta_calc, True, False, None

    w, op, has_w_override, has_op_override = resolve_weight_and_op_for_key(
        clean_k, st, runtime_overrides=rt_ov
    )

    skip_a = skipped_blocks_by_source.get(model_a_id, set())
    skip_b = skipped_blocks_by_source.get(model_b_id, set())

    if b_idx is not None and not has_w_override and not has_op_override and op == "ws":
        b_in_a_skip = b_idx in skip_a
        b_in_b_skip = b_idx in skip_b
        if b_in_b_skip and not b_in_a_skip:
            w = 1.0
        elif b_in_a_skip and not b_in_b_skip:
            w = 0.0

    has_valid_c = has_model_c and (
        (tc_calc is not None and tc_calc.shape == ta_calc.shape) or is_c_lora
    )
    if has_valid_c and tc_calc is None:
        tc_calc = torch.zeros_like(ta_calc)

    dora_a = get_dora_info_fn(model_a_id) if get_dora_info_fn is not None else None
    dora_b = get_dora_info_fn(model_b_id) if get_dora_info_fn is not None else None

    if op == "ws":
        if not is_a_lora and is_b_lora:
            eff_b_w = 1.0 - float(w)
            if abs(eff_b_w) <= 1e-7:
                return ta_calc, True, False, None
            if dora_b is not None:
                d_scale, b_str = dora_b
                unscaled_b = tb_calc / b_str if abs(b_str) > 1e-7 else tb_calc
                return (
                    apply_dora_to_base_weight(ta_calc, unscaled_b, d_scale, eff_b_w * b_str),
                    False,
                    False,
                    None,
                )
            return ta_calc + eff_b_w * tb_calc, False, False, None

        if is_a_lora and not is_b_lora:
            if abs(w) <= 1e-7:
                return tb_calc, False, True, None
            if dora_a is not None:
                d_scale, a_str = dora_a
                unscaled_a = ta_calc / a_str if abs(a_str) > 1e-7 else ta_calc
                return (
                    apply_dora_to_base_weight(tb_calc, unscaled_a, d_scale, float(w) * a_str),
                    False,
                    False,
                    None,
                )
            return tb_calc + float(w) * ta_calc, False, False, None

        if abs(w - 1.0) <= 1e-7:
            return ta_calc, True, False, None
        if abs(w) <= 1e-7:
            return tb_calc, False, True, None
        return torch.lerp(tb_calc, ta_calc, float(w)), False, False, None

    if op == "add":
        if abs(w) <= 1e-7:
            return ta_calc, True, False, None
        if not is_a_lora and is_b_lora and dora_b is not None:
            d_scale, b_str = dora_b
            unscaled_b = tb_calc / b_str if abs(b_str) > 1e-7 else tb_calc
            return (
                apply_dora_to_base_weight(ta_calc, unscaled_b, d_scale, float(w) * b_str),
                False,
                False,
                None,
            )
        return ta_calc + float(w) * tb_calc, False, False, None

    if op == "sub":
        if abs(w) <= 1e-7:
            return ta_calc, True, False, None
        if not is_a_lora and is_b_lora and dora_b is not None:
            d_scale, b_str = dora_b
            unscaled_b = tb_calc / b_str if abs(b_str) > 1e-7 else tb_calc
            return (
                apply_dora_to_base_weight(ta_calc, unscaled_b, d_scale, -float(w) * b_str),
                False,
                False,
                None,
            )
        return ta_calc - float(w) * tb_calc, False, False, None

    if op == "add_diff":
        if abs(w) <= 1e-7:
            return ta_calc, True, False, None
        if has_valid_c and tc_calc is not None:
            return ta_calc + float(w) * (tb_calc - tc_calc), False, False, None
        return ta_calc + float(w) * tb_calc, False, False, None

    if op in ("cosine_a", "cosine_b"):
        t_b = 1.0 - float(w)
        if abs(t_b) <= 1e-7:
            return ta_calc, True, False, 0.0
        if has_valid_c and tc_calc is not None:
            b_eff = ta_calc + (tb_calc - tc_calc)
        elif not is_a_lora and is_b_lora:
            if dora_b is not None:
                d_scale, b_str = dora_b
                unscaled_b = tb_calc / b_str if abs(b_str) > 1e-7 else tb_calc
                b_eff = apply_dora_to_base_weight(ta_calc, unscaled_b, d_scale, b_str)
            else:
                b_eff = ta_calc + tb_calc
        else:
            b_eff = tb_calc

        sim = compute_tensor_cosine_sim(ta_calc, b_eff)
        cos_factor = (1.0 - sim) if op == "cosine_a" else sim
        k_blend = max(0.0, min(1.0, t_b * cos_factor))
        if abs(k_blend) <= 1e-7:
            return ta_calc, True, False, 0.0
        return torch.lerp(ta_calc, b_eff, k_blend), False, False, k_blend

    return ta_calc, True, False, None


class AnimaModelMerger:
    _allocated_patchers_by_node: dict[str, list[weakref.ref[Any]]] = {}
    _allocated_schemas_by_node: dict[str, list[weakref.ref[Any]]] = {}
    _last_merge_cache: dict[str, tuple[Any, dict[str, Any]]] = {}
    _source_stats_cache: dict[Any, dict[str, Any]] = {}
    _cache_lock = threading.Lock()

    @classmethod
    def _evict_previous_allocations(cls, node_key: str, active_input_mps: Any) -> None:
        active_ids = {id(mp) for mp in active_input_mps if mp is not None}
        patchers = cls._allocated_patchers_by_node.pop(node_key, [])
        for ref in patchers:
            mp = ref()
            if mp is not None and id(mp) not in active_ids:
                if hasattr(mp, "patches") and isinstance(mp.patches, dict):
                    mp.patches.clear()
                if hasattr(mp, "_precomputed_sd"):
                    mp._precomputed_sd = None
                if hasattr(mp, "_cached_fp32_sd"):
                    mp._cached_fp32_sd = None

        schemas = cls._allocated_schemas_by_node.pop(node_key, [])
        for ref in schemas:
            sch = ref()
            if sch is not None:
                for attr in (
                    "_kitten_bundled_models",
                    "_kitten_stage_recipes",
                    "_kitten_passthrough_models",
                    "_kitten_precomputed_stats",
                    "_kitten_precomputed_pair_diffs",
                    "_kitten_skipped_blocks_by_source",
                    "_kitten_dora_pt_by_source",
                    "_kitten_dora_mg_by_source",
                    "_kitten_lora_strengths",
                ):
                    val = getattr(sch, attr, None)
                    if hasattr(val, "clear"):
                        val.clear()

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "target_tier": (
                    [
                        "match_model_1",
                        "match_model_2",
                        "force_28_blocks (2B)",
                        "force_40_blocks (2.9B)",
                    ],
                    {
                        "default": "match_model_1",
                        "tooltip": "Target block architecture. Any 3.8B (52-block) input is automatically downscaled.",
                    },
                ),
                "downscale_absorb": (
                    ["auto", "surgical_0.0", "0.10", "0.15", "0.20", "0.25"],
                    {
                        "default": "auto",
                        "tooltip": "Woodbury subspace absorption when downscaling 52->40 or 40->28 blocks.",
                    },
                ),
                "upscale_fill_mode": (
                    ["skip_inserted", "zero_gates", "interpolate_neighbors"],
                    {
                        "default": "skip_inserted",
                        "tooltip": "How 12 inserted blocks are handled when upscaling 28->40 blocks.",
                    },
                ),
                "neighbor_ratio": (
                    "FLOAT",
                    {
                        "default": 0.5,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.05,
                        "tooltip": "Front vs. back neighbor split ratio during block scaling.",
                    },
                ),
                "precision": (
                    ["fp32", "fp64", "bf16"],
                    {
                        "default": "fp32",
                        "tooltip": "Intermediate floating-point precision for merge calculations and connected Anima LoRA Loaders.",
                    },
                ),
                "recipe_json": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                    },
                ),
            },
            "optional": DynamicModelInputs({"model_1": ("MODEL",)}),
            "hidden": {
                "prompt": "PROMPT",
                "unique_id": "UNIQUE_ID",
            },
        }

    RETURN_TYPES = ("STRING",) + ("MODEL",) * MAX_TOTAL_MODEL_OUTPUTS
    RETURN_NAMES = (
        ("merge_schema",)
        + tuple(f"model_{i}" for i in range(1, MAX_DYNAMIC_MODELS + 1))
        + tuple(f"model_s{i}" for i in range(1, MAX_MERGE_STAGES + 1))
    )
    FUNCTION = "merge_models"
    OUTPUT_NODE = True
    CATEGORY = "kitten_merger"

    @classmethod
    def IS_CHANGED(
        cls,
        target_tier: str = "match_model_1",
        downscale_absorb: str = "auto",
        upscale_fill_mode: str = "skip_inserted",
        neighbor_ratio: float = 0.5,
        precision: str = "fp32",
        recipe_json: str = "",
        **kwargs: Any,
    ) -> str:
        functional_stages: list[Any] = []
        connected_stages: list[str] = []
        if recipe_json and recipe_json.strip():
            try:
                parsed = json.loads(recipe_json)
                if isinstance(parsed, dict):
                    connected_stages = sorted(parsed.get("connectedStageIds") or [])
                    for s in parsed.get("stages") or []:
                        functional_stages.append(
                            {
                                "id": s.get("id"),
                                "name": s.get("name", ""),
                                "enabled": bool(s.get("enabled", True)),
                                "model_a": s.get("model_a") or s.get("base"),
                                "model_b": s.get("model_b") or s.get("donor"),
                                "model_c": s.get("model_c", "none"),
                                "global_op": s.get("global_op", "ws"),
                                "global_ratio": s.get("global_ratio", 0.5),
                                "fix_zeros": bool(s.get("fix_zeros", False)),
                                "overrides": s.get("overrides") or {},
                                "op_overrides": s.get("op_overrides") or {},
                            }
                        )
            except Exception:
                functional_stages = [recipe_json]

        return json.dumps(
            {
                "t": target_tier,
                "da": downscale_absorb,
                "uf": upscale_fill_mode,
                "nr": round(float(neighbor_ratio), 4),
                "p": precision,
                "cs": connected_stages,
                "st": functional_stages,
            },
            sort_keys=True,
        )

    def _determine_target_tier(
        self,
        target_tier_mode: str,
        tiers_by_id: dict[str, int | None],
        m_ids: list[str],
    ) -> int:
        if target_tier_mode == "force_28_blocks (2B)":
            return 28
        if target_tier_mode == "force_40_blocks (2.9B)":
            return 40
        if target_tier_mode == "match_model_2" and "m2" in tiers_by_id:
            t = tiers_by_id["m2"]
            return 40 if (t is None or t >= 40) else 28

        first_id = "m1" if "m1" in tiers_by_id else m_ids[0]
        t = tiers_by_id.get(first_id, 40)
        return 40 if (t is None or t >= 40) else 28

    def _find_downstream_wired_stages(
        self,
        prompt: dict[str, Any] | None,
        unique_id: Any,
        json_model_output_count: int,
        stage_ids_in_order: list[str],
        recipe_connected_stages: list[str],
    ) -> set[str]:
        needed = set(recipe_connected_stages or [])
        if not prompt or not unique_id:
            return needed

        my_id = str(unique_id)
        inspector_node_ids: set[str] = set()

        for node_id, node_info in prompt.items():
            if not isinstance(node_info, dict):
                continue
            inputs = node_info.get("inputs") or {}
            is_inspector = node_info.get("class_type") == "ModelMergeInspector"

            for link_val in inputs.values():
                if not (isinstance(link_val, list) and len(link_val) == 2):
                    continue
                orig_id, orig_slot = str(link_val[0]), int(link_val[1])
                if orig_id != my_id:
                    continue

                if orig_slot == 0 and is_inspector:
                    inspector_node_ids.add(str(node_id))
                elif orig_slot > json_model_output_count:
                    st_idx = orig_slot - 1 - json_model_output_count
                    if 0 <= st_idx < len(stage_ids_in_order):
                        needed.add(stage_ids_in_order[st_idx])

        if inspector_node_ids:
            for node_info in prompt.values():
                if not isinstance(node_info, dict):
                    continue
                inputs = node_info.get("inputs") or {}
                for link_val in inputs.values():
                    if not (isinstance(link_val, list) and len(link_val) == 2):
                        continue
                    orig_id, orig_slot = str(link_val[0]), int(link_val[1])
                    if orig_id in inspector_node_ids and orig_slot > json_model_output_count:
                        st_idx = orig_slot - 1 - json_model_output_count
                        if 0 <= st_idx < len(stage_ids_in_order):
                            needed.add(stage_ids_in_order[st_idx])

        return needed

    def _find_downstream_wired_passthrough_models(
        self,
        prompt: dict[str, Any] | None,
        unique_id: Any,
        json_model_output_count: int,
        m_ids: list[str],
    ) -> set[str]:
        if not prompt or not unique_id:
            return set(m_ids)

        my_id = str(unique_id)
        wired_m: set[str] = set()
        inspector_node_ids: set[str] = set()

        for node_id, node_info in prompt.items():
            if not isinstance(node_info, dict):
                continue
            inputs = node_info.get("inputs") or {}
            is_inspector = node_info.get("class_type") == "ModelMergeInspector"
            for link_val in inputs.values():
                if not (isinstance(link_val, list) and len(link_val) == 2):
                    continue
                orig_id, orig_slot = str(link_val[0]), int(link_val[1])
                if orig_id != my_id:
                    continue
                if orig_slot == 0 and is_inspector:
                    inspector_node_ids.add(str(node_id))
                elif 1 <= orig_slot <= json_model_output_count:
                    m_id = f"m{orig_slot}"
                    if m_id in m_ids:
                        wired_m.add(m_id)

        if inspector_node_ids:
            for node_info in prompt.values():
                if not isinstance(node_info, dict):
                    continue
                inputs = node_info.get("inputs") or {}
                for link_val in inputs.values():
                    if not (isinstance(link_val, list) and len(link_val) == 2):
                        continue
                    orig_id, orig_slot = str(link_val[0]), int(link_val[1])
                    if orig_id in inspector_node_ids and 1 <= orig_slot <= json_model_output_count:
                        m_id = f"m{orig_slot}"
                        if m_id in m_ids:
                            wired_m.add(m_id)

        return wired_m

    def _instantiate_fresh_patcher(
        self,
        target_sd: dict[str, torch.Tensor],
        merged_flag: bool,
        resolved_tier: int,
    ) -> Any:
        if not hasattr(comfy.sd, "load_diffusion_model_state_dict"):
            raise RuntimeError(
                f"AnimaModelMerger: Cannot create a {resolved_tier}-block model without a matching "
                "template input on this ComfyUI build."
            )

        load_sd = {
            k: (v if v.device.type == "cpu" else v.detach().to(device="cpu").contiguous())
            for k, v in target_sd.items()
        }
        model_options: dict[str, Any] = {}
        if merged_flag:
            sample_t = next((t for t in load_sd.values() if t.is_floating_point()), None)
            if sample_t is not None and sample_t.dtype in (
                torch.float32,
                torch.float64,
                torch.bfloat16,
                torch.float16,
            ):
                model_options["dtype"] = sample_t.dtype

        mp = comfy.sd.load_diffusion_model_state_dict(load_sd, model_options=model_options)
        if mp is None:
            raise RuntimeError(
                f"AnimaModelMerger: Failed to instantiate a fresh {resolved_tier}-block ModelPatcher "
                "from the converted state dict."
            )
        return mp

    def _build_model_patcher_from_sd(
        self,
        target_sd: dict[str, torch.Tensor] | None,
        template_mp: Any,
        node_key: str,
        resolved_tier: int,
        is_lora_output: bool = False,
        merged_flag: bool = False,
        stage_id: str | None = None,
        source_id: str | None = None,
        display_name: str | None = None,
        lora_entries: dict[str, Any] | None = None,
        lora_strength: float = 1.0,
        dora_scales_passthrough: dict[str, torch.Tensor] | None = None,
        dora_scales_merged: dict[str, torch.Tensor] | None = None,
    ) -> Any:
        if is_lora_output or getattr(template_mp, "_kitten_is_lora", False):
            lora_out = KittenLoRAModel(
                lora_entries=lora_entries if lora_entries else None,
                strength=lora_strength if (lora_entries and not target_sd) else 1.0,
                precomputed_sd=target_sd if target_sd else None,
                name=display_name or stage_id or source_id or "merged_lora",
                dora_scales_passthrough=dora_scales_passthrough,
                dora_scales_merged=dora_scales_merged,
            )
            lora_out._kitten_merged = merged_flag
            lora_out._kitten_stage_id = stage_id
            lora_out._kitten_source_id = source_id
            AnimaModelMerger._allocated_patchers_by_node.setdefault(node_key, []).append(
                weakref.ref(lora_out)
            )
            return lora_out

        if template_mp is None:
            if not target_sd:
                return None
            mp = self._instantiate_fresh_patcher(target_sd, merged_flag, resolved_tier)
            mp._kitten_merged = merged_flag
            if stage_id is not None:
                mp._kitten_stage_id = stage_id
            if source_id is not None:
                mp._kitten_source_id = source_id
            if display_name is not None:
                mp._kitten_display_name = display_name
            AnimaModelMerger._allocated_patchers_by_node.setdefault(node_key, []).append(
                weakref.ref(mp)
            )
            return mp

        mp = template_mp.clone()
        mp._kitten_merged = merged_flag
        if stage_id is not None:
            mp._kitten_stage_id = stage_id
        if source_id is not None:
            mp._kitten_source_id = source_id
        if display_name is not None:
            mp._kitten_display_name = display_name

        had_patches = bool(mp.patches)
        mp.patches.clear()

        template_base_sd = mp.model.state_dict()
        patches_to_set: dict[str, tuple[str, tuple[torch.Tensor]]] = {}

        for k, final_t in (target_sd or {}).items():
            if k not in template_base_sd:
                continue
            orig_base_t = template_base_sd[k]
            if orig_base_t.shape != final_t.shape:
                continue
            target_dt = final_t.dtype if merged_flag else orig_base_t.dtype
            if final_t is orig_base_t and orig_base_t.dtype == target_dt:
                continue
            final_cpu = (
                final_t
                if (final_t.device.type == "cpu" and final_t.dtype == target_dt)
                else final_t.detach().to(device="cpu", dtype=target_dt).contiguous()
            )
            patches_to_set[k] = ("diff", (final_cpu,))

        if patches_to_set:
            mp.add_patches(patches_to_set, strength_patch=1.0, strength_model=0.0)
        elif had_patches:
            mp.patches_uuid = uuid.uuid4()

        AnimaModelMerger._allocated_patchers_by_node.setdefault(node_key, []).append(
            weakref.ref(mp)
        )
        return mp

    def merge_models(
        self,
        target_tier: str = "match_model_1",
        downscale_absorb: str = "auto",
        upscale_fill_mode: str = "skip_inserted",
        neighbor_ratio: float = 0.5,
        precision: str = "fp32",
        recipe_json: str = "",
        prompt: dict[str, Any] | None = None,
        unique_id: Any = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        models_dict: dict[str, Any] = {}
        model_names_by_id: dict[str, str] = {}
        highest_connected_idx = 1
        for i in range(1, MAX_DYNAMIC_MODELS + 1):
            mp = kwargs.get(f"model_{i}")
            if mp is not None:
                m_id = f"m{i}"
                models_dict[m_id] = mp
                disp = getattr(mp, "_kitten_display_name", None)
                if disp:
                    model_names_by_id[m_id] = disp
                highest_connected_idx = max(highest_connected_idx, i)

        if not models_dict:
            raise ValueError("AnimaModelMerger: Connect at least model_1.")

        node_key = str(unique_id) if unique_id is not None else "__default__"
        t_start_total = time.perf_counter()
        timings: dict[str, float] = {}

        m_ids = list(models_dict.keys())
        device = comfy.model_management.get_torch_device()
        calc_dtype = {
            "fp64": torch.float64,
            "fp32": torch.float32,
            "bf16": torch.bfloat16,
        }.get(precision, torch.float32)

        stages: list[dict[str, Any]] = []
        json_model_output_count = highest_connected_idx
        recipe_connected_stages: list[str] = []
        if recipe_json and recipe_json.strip():
            try:
                parsed = json.loads(recipe_json)
                if isinstance(parsed, dict):
                    if isinstance(parsed.get("stages"), list):
                        if len(parsed["stages"]) > MAX_MERGE_STAGES:
                            raise ValueError(
                                f"Recipe has {len(parsed['stages'])} stages; "
                                f"maximum {MAX_MERGE_STAGES} supported."
                            )
                        stages = parsed["stages"]
                    if (
                        isinstance(parsed.get("modelOutputCount"), int)
                        and parsed["modelOutputCount"] >= 1
                    ):
                        json_model_output_count = max(
                            highest_connected_idx, parsed["modelOutputCount"]
                        )
                    if isinstance(parsed.get("connectedStageIds"), list):
                        recipe_connected_stages = parsed["connectedStageIds"]
            except json.JSONDecodeError:
                stages = []

        if not stages:
            prev_src = m_ids[0]
            if len(m_ids) == 1:
                stages.append(
                    {
                        "id": "s1",
                        "enabled": True,
                        "model_a": prev_src,
                        "model_b": prev_src,
                        "model_c": "none",
                        "global_op": "ws",
                        "global_ratio": 1.0,
                        "fix_zeros": False,
                        "overrides": {},
                        "op_overrides": {},
                    }
                )
            else:
                for idx, next_m in enumerate(m_ids[1:], start=1):
                    s_id = f"s{idx}"
                    stages.append(
                        {
                            "id": s_id,
                            "enabled": True,
                            "model_a": prev_src,
                            "model_b": next_m,
                            "model_c": "none",
                            "global_op": "ws",
                            "global_ratio": 0.5,
                            "fix_zeros": False,
                            "overrides": {},
                            "op_overrides": {},
                        }
                    )
                    prev_src = s_id

        stage_ids_in_order: list[str] = []
        stage_meta_by_id: dict[str, dict[str, Any]] = {}
        known_sources = set(m_ids)
        last_stage_id = m_ids[0]

        for idx, st in enumerate(stages, start=1):
            s_id = st.get("id") or f"s{idx}"
            stage_ids_in_order.append(s_id)
            model_a_id = st.get("model_a") or st.get("base") or m_ids[0]
            model_b_id = st.get("model_b") or st.get("donor") or m_ids[min(1, len(m_ids) - 1)]
            model_c_id = st.get("model_c") or "none"

            if model_a_id not in known_sources:
                model_a_id = last_stage_id
            if model_b_id not in known_sources:
                model_b_id = m_ids[-1]
            has_model_c = model_c_id != "none" and model_c_id in known_sources

            stage_meta_by_id[s_id] = {
                "st": st,
                "enabled": bool(st.get("enabled", True)),
                "model_a_id": model_a_id,
                "model_b_id": model_b_id,
                "model_c_id": model_c_id,
                "has_model_c": has_model_c,
            }
            known_sources.add(s_id)
            last_stage_id = s_id

        wired_stage_ids = self._find_downstream_wired_stages(
            prompt,
            unique_id,
            json_model_output_count,
            stage_ids_in_order,
            recipe_connected_stages,
        )
        wired_passthrough_m_ids = self._find_downstream_wired_passthrough_models(
            prompt,
            unique_id,
            json_model_output_count,
            m_ids,
        )

        has_downstream_inspector = False
        if prompt and unique_id:
            my_id_str = str(unique_id)
            for node_info in prompt.values():
                if (
                    not isinstance(node_info, dict)
                    or node_info.get("class_type") != "ModelMergeInspector"
                ):
                    continue
                for link_val in (node_info.get("inputs") or {}).values():
                    if (
                        isinstance(link_val, list)
                        and len(link_val) == 2
                        and str(link_val[0]) == my_id_str
                        and int(link_val[1]) == 0
                    ):
                        has_downstream_inspector = True
                        break

        merge_sig = (
            tuple((m, get_model_signature(models_dict[m])) for m in sorted(models_dict)),
            self.IS_CHANGED(
                target_tier=target_tier,
                downscale_absorb=downscale_absorb,
                upscale_fill_mode=upscale_fill_mode,
                neighbor_ratio=neighbor_ratio,
                precision=precision,
                recipe_json=recipe_json,
            ),
            json_model_output_count,
            tuple(sorted(wired_stage_ids)),
            tuple(sorted(wired_passthrough_m_ids)),
            has_downstream_inspector,
        )
        with AnimaModelMerger._cache_lock:
            cached_entry = AnimaModelMerger._last_merge_cache.get(node_key)
            if cached_entry is not None and cached_entry[0] == merge_sig:
                return cached_entry[1]

            self._evict_previous_allocations(node_key, models_dict.values())

        gc.collect()
        comfy.model_management.soft_empty_cache()

        active_stage_ids = {
            s_id
            for s_id in stage_ids_in_order
            if stage_meta_by_id[s_id]["enabled"] or s_id in wired_stage_ids
        }
        queue = list(active_stage_ids)
        while queue:
            cur_s = queue.pop()
            meta = stage_meta_by_id.get(cur_s)
            if not meta:
                continue
            deps = [meta["model_a_id"], meta["model_b_id"]]
            if meta["has_model_c"]:
                deps.append(meta["model_c_id"])
            for dep in deps:
                if dep in stage_meta_by_id and dep not in active_stage_ids:
                    active_stage_ids.add(dep)
                    queue.append(dep)

        materialized_stage_ids = set(wired_stage_ids)
        enabled_in_order = [s_id for s_id in stage_ids_in_order if s_id in active_stage_ids]
        if enabled_in_order:
            materialized_stage_ids.add(enabled_in_order[-1])

        active_m_ids = set(wired_passthrough_m_ids)
        for s_id in active_stage_ids:
            meta = stage_meta_by_id[s_id]
            for dep in (
                meta["model_a_id"],
                meta["model_b_id"],
                meta["model_c_id"] if meta["has_model_c"] else None,
            ):
                if dep in models_dict:
                    active_m_ids.add(dep)

        if not active_stage_ids:
            active_m_ids = set(wired_passthrough_m_ids) if wired_passthrough_m_ids else set(m_ids)
        if target_tier == "match_model_1" and "m1" in models_dict:
            active_m_ids.add("m1")
        elif target_tier == "match_model_2" and "m2" in models_dict:
            active_m_ids.add("m2")
        if not active_m_ids:
            active_m_ids.add(m_ids[0])

        t_phase = time.perf_counter()
        raw_sds: dict[str, dict[str, torch.Tensor]] = {}
        raw_lora_entries: dict[str, dict[str, Any]] = {}
        lora_strengths: dict[str, float] = {}
        tiers_by_id: dict[str, int | None] = {}
        source_is_lora: dict[str, bool] = {}
        active_m_list = [m for m in m_ids if m in active_m_ids]

        pbar = comfy.utils.ProgressBar(100)
        send_kitten_progress(
            unique_id,
            "Step 1/4: Resolving Inputs",
            f"0/{len(active_m_list)} inputs",
            0,
            len(active_m_list),
        )

        active_load_idx = 0
        for m in m_ids:
            mp = models_dict[m]
            is_lora = bool(getattr(mp, "_kitten_is_lora", False))
            source_is_lora[m] = is_lora
            if m not in active_m_ids:
                continue
            active_load_idx += 1
            disp_m = model_names_by_id.get(m, m)
            send_kitten_progress(
                unique_id,
                "Step 1/4: Resolving Inputs",
                f"{m} ({disp_m}) [{active_load_idx}/{len(active_m_list)}]",
                active_load_idx,
                len(active_m_list),
            )
            if is_lora:
                if getattr(mp, "_precomputed_sd", None) is not None and not getattr(
                    mp, "lora_entries", None
                ):
                    raw_sds[m] = dict(mp._precomputed_sd)
                    tier, _ = detect_block_tier(raw_sds[m].keys())
                else:
                    raw_lora_entries[m] = dict(mp.lora_entries)
                    lora_strengths[m] = float(getattr(mp, "strength", 1.0))
                    if getattr(mp, "_precomputed_sd", None):
                        raw_sds[m] = dict(mp._precomputed_sd)
                    keys_for_tier = set(raw_lora_entries[m].keys()) | set(raw_sds.get(m, {}).keys())
                    tier, _ = detect_block_tier(keys_for_tier)
                tiers_by_id[m] = tier
            else:
                if not active_stage_ids and not getattr(mp, "patches", None):
                    raw_sds[m] = {
                        k: v
                        for k, v in mp.model.state_dict().items()
                        if not strip_diffusion_prefix(k).startswith("model_sampling.")
                    }
                else:
                    raw_sds[m] = materialize_patched_state_dict(mp, device=device)
                tier, _ = detect_block_tier(raw_sds[m].keys())
                tiers_by_id[m] = tier

        timings["Load/Resolve"] = time.perf_counter() - t_phase
        pbar.update_absolute(10, 100)

        t_phase = time.perf_counter()
        resolved_tier = self._determine_target_tier(target_tier, tiers_by_id, active_m_list)

        non_lora_ids = [m for m in active_m_list if not source_is_lora[m]]
        template_m_id = next(
            (m for m in non_lora_ids if tiers_by_id.get(m) == resolved_tier),
            None,
        )
        template_mp = models_dict[template_m_id] if template_m_id is not None else None
        ref_key_m_id = template_m_id or (non_lora_ids[0] if non_lora_ids else active_m_list[0])

        aligned_sds: dict[str, dict[str, torch.Tensor]] = {}
        aligned_lora_entries: dict[str, dict[str, Any]] = {}
        skipped_blocks_by_source: dict[str, set[int]] = {}
        scaled_models_converted: set[str] = set()

        for idx, m in enumerate(active_m_list, start=1):
            orig_tier = tiers_by_id[m]
            needs_tier_scale = orig_tier != resolved_tier and orig_tier is not None
            if not active_stage_ids and m not in wired_passthrough_m_ids:
                needs_tier_scale = False

            if m in raw_lora_entries:
                if needs_tier_scale:
                    scaled_models_converted.add(m)
                    conv_entries, skipped_set = convert_lora_entries_to_tier(
                        raw_lora_entries.pop(m),
                        orig_tier,
                        resolved_tier,
                        upscale_fill_mode=upscale_fill_mode,
                        ratio=neighbor_ratio,
                    )
                else:
                    conv_entries, skipped_set = raw_lora_entries.pop(m), set()
                aligned_lora_entries[m] = conv_entries
                skipped_blocks_by_source[m] = skipped_set

            if m in raw_sds:
                if needs_tier_scale:
                    scaled_models_converted.add(m)
                    send_kitten_progress(
                        unique_id,
                        "Step 2/4: Scaling Architecture",
                        f"{m}: {orig_tier} -> {resolved_tier} blocks",
                        idx,
                        len(active_m_list),
                    )
                    conv_sd, skipped_set = convert_state_dict_to_tier(
                        raw_sds.pop(m),
                        orig_tier,
                        resolved_tier,
                        absorb_mode=downscale_absorb,
                        upscale_fill_mode=upscale_fill_mode,
                        ratio=neighbor_ratio,
                        device=device,
                        is_lora=source_is_lora[m],
                    )
                else:
                    conv_sd, skipped_set = raw_sds.pop(m), set()
                aligned_sds[m] = conv_sd
                skipped_blocks_by_source.setdefault(m, set()).update(skipped_set)

        del raw_sds
        del raw_lora_entries
        timings["Tier Scale"] = time.perf_counter() - t_phase
        pbar.update_absolute(20, 100)

        clean_to_ref_key: dict[str, str] = {}
        ref_keys_src = (
            aligned_sds[ref_key_m_id].keys()
            if ref_key_m_id in aligned_sds
            else aligned_lora_entries.get(ref_key_m_id, {}).keys()
        )
        for k in ref_keys_src:
            clean_to_ref_key[strip_diffusion_prefix(k)] = k
        for m in active_m_list:
            if m in aligned_sds:
                for k in aligned_sds[m]:
                    ck = strip_diffusion_prefix(k)
                    if ck not in clean_to_ref_key:
                        clean_to_ref_key[ck] = f"diffusion_model.{ck}"
                if active_stage_ids or m in scaled_models_converted:
                    aligned_sds[m] = align_sd_keys_to_reference(aligned_sds[m], clean_to_ref_key)
            if m in aligned_lora_entries:
                for k in aligned_lora_entries[m]:
                    ck = strip_diffusion_prefix(k)
                    if ck not in clean_to_ref_key:
                        clean_to_ref_key[ck] = f"diffusion_model.{ck}"
                aligned_lora_entries[m] = align_sd_keys_to_reference(
                    aligned_lora_entries[m], clean_to_ref_key
                )

        dora_pt_by_source: dict[str, dict[str, torch.Tensor]] = {}
        dora_mg_by_source: dict[str, dict[str, torch.Tensor]] = {}
        for m in active_m_list:
            if m in aligned_lora_entries:
                d_map = {
                    k: v["dora_scale"]
                    for k, v in aligned_lora_entries[m].items()
                    if isinstance(v, dict) and v.get("dora_scale") is not None
                }
                dora_pt_by_source[m] = dict(d_map)
                dora_mg_by_source[m] = dict(d_map)
            elif source_is_lora.get(m, False):
                mp = models_dict[m]
                pt_raw = getattr(mp, "_dora_scales_passthrough", None) or {}
                mg_raw = getattr(mp, "_dora_scales_merged", None) or pt_raw
                orig_t = tiers_by_id.get(m)
                if orig_t != resolved_tier and orig_t is not None:
                    if pt_raw:
                        pt_wrapped = {k: {"dora_scale": v} for k, v in pt_raw.items()}
                        pt_conv, _ = convert_lora_entries_to_tier(
                            pt_wrapped,
                            orig_t,
                            resolved_tier,
                            upscale_fill_mode=upscale_fill_mode,
                            ratio=neighbor_ratio,
                        )
                        pt_raw = {
                            k: v["dora_scale"]
                            for k, v in pt_conv.items()
                            if isinstance(v, dict) and v.get("dora_scale") is not None
                        }
                    if mg_raw:
                        mg_wrapped = {k: {"dora_scale": v} for k, v in mg_raw.items()}
                        mg_conv, _ = convert_lora_entries_to_tier(
                            mg_wrapped,
                            orig_t,
                            resolved_tier,
                            upscale_fill_mode=upscale_fill_mode,
                            ratio=neighbor_ratio,
                        )
                        mg_raw = {
                            k: v["dora_scale"]
                            for k, v in mg_conv.items()
                            if isinstance(v, dict) and v.get("dora_scale") is not None
                        }
                dora_pt_by_source[m] = align_sd_keys_to_reference(pt_raw, clean_to_ref_key)
                dora_mg_by_source[m] = align_sd_keys_to_reference(mg_raw, clean_to_ref_key)

        union_target_keys: set[str] = set()
        for m in active_m_list:
            if m in aligned_sds:
                union_target_keys |= set(aligned_sds[m].keys())
            if m in aligned_lora_entries:
                union_target_keys |= set(aligned_lora_entries[m].keys())
        all_target_keys = sorted(union_target_keys, key=natural_sort_key)
        clean_leaf_keys = [strip_diffusion_prefix(k) for k in all_target_keys]

        sources_sd: dict[str, dict[str, torch.Tensor]] = dict(aligned_sds)
        sources_lineage: dict[str, dict[str, dict[str, float]]] = {}
        if active_stage_ids:
            for m in active_m_list:
                k_set = set(aligned_sds.get(m, {}).keys()) | set(
                    aligned_lora_entries.get(m, {}).keys()
                )
                sources_lineage[m] = {k: {m: 1.0} for k in k_set}
        direct_stage_lineage: dict[str, dict[str, dict[str, float]]] = {}

        stage_summaries: list[str] = []
        stage_summaries_by_id: dict[str, str] = {}
        stage_zero_fixes: dict[str, dict[str, float]] = {}
        stats_cache = AnimaModelMerger._source_stats_cache

        source_cache_keys = {
            m: (
                get_model_signature(models_dict[m]),
                resolved_tier,
                downscale_absorb,
                upscale_fill_mode,
                round(float(neighbor_ratio), 4),
            )
            for m in active_m_list
        }

        t_phase = time.perf_counter()
        prepared_stages: list[dict[str, Any]] = []
        stages_needing_deferred_zero_fix: set[str] = set()
        fz_stage_list = [
            s_id
            for s_id in stage_ids_in_order
            if s_id in active_stage_ids and stage_meta_by_id[s_id]["st"].get("fix_zeros", False)
        ]
        fz_idx = 0

        for s_id in stage_ids_in_order:
            meta = stage_meta_by_id[s_id]
            st = meta["st"]
            model_a_id = meta["model_a_id"]
            model_b_id = meta["model_b_id"]
            model_c_id = meta["model_c_id"]
            has_model_c = meta["has_model_c"]

            is_a_lora = source_is_lora.get(model_a_id, False)
            is_b_lora = source_is_lora.get(model_b_id, False)
            is_c_lora = source_is_lora.get(model_c_id, False) if has_model_c else False
            both_ab_lora = is_a_lora and is_b_lora
            out_stage_is_lora = both_ab_lora and (not has_model_c or is_c_lora)
            source_is_lora[s_id] = out_stage_is_lora

            if s_id not in active_stage_ids:
                continue

            can_preserve_lowrank = out_stage_is_lora and (
                model_a_id in aligned_lora_entries or model_b_id in aligned_lora_entries
            )
            if can_preserve_lowrank:
                aligned_lora_entries[s_id] = {}
                lora_strengths[s_id] = 1.0

            sources_sd[s_id] = {}
            sources_lineage[s_id] = {}
            direct_stage_lineage[s_id] = {}
            skipped_blocks_by_source[s_id] = set()
            dora_pt_by_source[s_id] = {}
            dora_mg_by_source[s_id] = {}

            runtime_zero_ov: dict[str, float] | None = None
            if st.get("fix_zeros", False):
                fz_idx += 1
                sd_like_a = (
                    aligned_sds[model_a_id]
                    if model_a_id in aligned_sds
                    else aligned_lora_entries.get(model_a_id)
                )
                sd_like_b = (
                    aligned_sds[model_b_id]
                    if model_b_id in aligned_sds
                    else aligned_lora_entries.get(model_b_id)
                )
                if sd_like_a is not None and sd_like_b is not None:
                    send_kitten_progress(
                        unique_id,
                        "Step 2/4: Scanning Fix Zeros",
                        f"Stage {s_id} ({model_a_id} vs {model_b_id}) [{fz_idx}/{max(1, len(fz_stage_list))}]",
                        fz_idx,
                        max(1, len(fz_stage_list)),
                    )
                    auto_zero_ov = compute_stage_zero_fix_overrides(
                        source_cache_keys.get(model_a_id, model_a_id),
                        sd_like_a,
                        source_cache_keys.get(model_b_id, model_b_id),
                        sd_like_b,
                        all_target_keys,
                        stats_cache,
                        is_a_lora=is_a_lora,
                        is_b_lora=is_b_lora,
                    )
                    stage_zero_fixes[s_id] = auto_zero_ov
                    runtime_zero_ov = auto_zero_ov
                else:
                    if sd_like_a is not None:
                        get_cached_source_stats(
                            source_cache_keys.get(model_a_id, model_a_id),
                            sd_like_a,
                            all_target_keys,
                            stats_cache,
                            is_lora=is_a_lora,
                        )
                    if sd_like_b is not None:
                        get_cached_source_stats(
                            source_cache_keys.get(model_b_id, model_b_id),
                            sd_like_b,
                            all_target_keys,
                            stats_cache,
                            is_lora=is_b_lora,
                        )
                    stages_needing_deferred_zero_fix.add(s_id)

            g_op = st.get("global_op", "ws")
            g_w = float(st.get("global_ratio", 0.5))
            ov_map = st.get("overrides") or {}
            op_ov_map = st.get("op_overrides") or {}
            total_ov_count = len(
                set(ov_map.keys()) | set(op_ov_map.keys()) | set((runtime_zero_ov or {}).keys())
            )
            ov_tag = f" [{total_ov_count} ov]" if total_ov_count > 0 else ""
            fz_tag = " [FZ]" if st.get("fix_zeros", False) else ""

            if total_ov_count > 0 and g_op == "ws":
                all_w_vals = (
                    [g_w]
                    + [float(v) for v in ov_map.values()]
                    + [float(v) for v in (runtime_zero_ov or {}).values()]
                )
                min_w, max_w = min(all_w_vals), max(all_w_vals)
                w_disp = f"{min_w:.2f}..{max_w:.2f}" if abs(max_w - min_w) > 1e-3 else f"{g_w:.2f}"
                summary_str = (
                    f"{s_id} = ({w_disp})*{model_a_id} + (1-{w_disp})*{model_b_id}{ov_tag}{fz_tag}"
                )
            elif g_op == "add":
                summary_str = f"{s_id} = {model_a_id} + {g_w:.2f}*{model_b_id}{ov_tag}{fz_tag}"
            elif g_op == "sub":
                summary_str = f"{s_id} = {model_a_id} - {g_w:.2f}*{model_b_id}{ov_tag}{fz_tag}"
            elif g_op == "add_diff":
                summary_str = f"{s_id} = {model_a_id} + {g_w:.2f}*({model_b_id} - {model_c_id}){ov_tag}{fz_tag}"
            elif g_op in ("cosine_a", "cosine_b"):
                c_sfx = f", C={model_c_id}" if has_model_c else ""
                summary_str = f"{s_id} = {g_op}({model_a_id}, {model_b_id}{c_sfx}, w={g_w:.2f}){ov_tag}{fz_tag}"
            else:
                summary_str = f"{s_id} = {g_w:.2f}*{model_a_id} + {(1.0 - g_w):.2f}*{model_b_id}{ov_tag}{fz_tag}"

            stage_summaries.append(summary_str)
            stage_summaries_by_id[s_id] = summary_str

            prepared_stages.append(
                {
                    "s_id": s_id,
                    "st": st,
                    "model_a_id": model_a_id,
                    "model_b_id": model_b_id,
                    "model_c_id": model_c_id,
                    "has_model_c": has_model_c,
                    "is_a_lora": is_a_lora,
                    "is_b_lora": is_b_lora,
                    "is_c_lora": is_c_lora,
                    "both_ab_lora": both_ab_lora,
                    "out_stage_is_lora": out_stage_is_lora,
                    "can_preserve_lowrank": can_preserve_lowrank,
                    "runtime_zero_ov": runtime_zero_ov,
                }
            )

        timings["Fix Zeros Scan"] = time.perf_counter() - t_phase
        pbar.update_absolute(25, 100)

        precomputed_stats: dict[str, dict[str, tuple[float | None, bool]]] = {
            s_id: {} for s_id in enabled_in_order
        }
        for m in active_m_list:
            precomputed_stats[m] = {}
        precomputed_pair_diffs: dict[tuple[str, str], dict[str, float]] = {}

        stage_ids_needed_for_zero_fix: set[str] = set()
        for ps in prepared_stages:
            if ps["s_id"] in stages_needing_deferred_zero_fix:
                if (
                    ps["model_a_id"] not in aligned_sds
                    and ps["model_a_id"] not in aligned_lora_entries
                ):
                    stage_ids_needed_for_zero_fix.add(ps["model_a_id"])
                if (
                    ps["model_b_id"] not in aligned_sds
                    and ps["model_b_id"] not in aligned_lora_entries
                ):
                    stage_ids_needed_for_zero_fix.add(ps["model_b_id"])

        keep_aligned_sd_m_ids = {
            m
            for m in active_m_list
            if m in scaled_models_converted
            and (m in wired_passthrough_m_ids or has_downstream_inspector)
        }

        block_groups: list[tuple[str, list[str]]] = []
        current_group_label: str | None = None
        current_group_keys: list[str] = []
        max_blk_idx = max(0, (resolved_tier or 40) - 1)

        for k in all_target_keys if prepared_stages else ():
            _, b_idx, _ = parse_key_for_block(k)
            if b_idx is not None:
                lbl = f"Block {b_idx:02d}/{max_blk_idx:02d}"
            elif "llm_adapter" in k:
                lbl = "LLM Adapter"
            elif "final_layer" in k:
                lbl = "Final Layer"
            else:
                lbl = "Embedders"

            if lbl != current_group_label:
                if current_group_keys and current_group_label is not None:
                    block_groups.append((current_group_label, current_group_keys))
                current_group_label = lbl
                current_group_keys = [k]
            else:
                current_group_keys.append(k)
        if current_group_keys and current_group_label is not None:
            block_groups.append((current_group_label, current_group_keys))

        # When deferred fix_zeros is active, evaluate gate keys first within each block
        # so block-level muting on upstream stages is known before non-gate keys run.
        if stages_needing_deferred_zero_fix:
            reordered_groups: list[tuple[str, list[str]]] = []
            for lbl, keys in block_groups:
                if lbl.startswith("Block "):
                    gate_keys = []
                    other_keys = []
                    for k in keys:
                        _, _, sfx = parse_key_for_block(k)
                        if sfx is not None and any(sfx.endswith(z) for z in ZERO_INIT_SUFFIXES):
                            gate_keys.append(k)
                        else:
                            other_keys.append(k)
                    reordered_groups.append((lbl, gate_keys + other_keys))
                else:
                    reordered_groups.append((lbl, keys))
            block_groups = reordered_groups

        deferred_key_zero: dict[str, dict[str, bool]] = {
            s_id: {} for s_id in stage_ids_needed_for_zero_fix
        }
        deferred_block_gate_seen: dict[str, set[int]] = {
            s_id: set() for s_id in stage_ids_needed_for_zero_fix
        }
        deferred_block_gate_active: dict[str, set[int]] = {
            s_id: set() for s_id in stage_ids_needed_for_zero_fix
        }

        def _is_source_zero_deferred(
            src_id: str, key: str, b_idx: int | None, is_lora: bool
        ) -> bool:
            if src_id in deferred_key_zero:
                k_zero = deferred_key_zero[src_id].get(key, True)
                if k_zero:
                    return True
                return (
                    not is_lora
                    and b_idx is not None
                    and b_idx in deferred_block_gate_seen[src_id]
                    and b_idx not in deferred_block_gate_active[src_id]
                )

            ck = source_cache_keys.get(src_id, src_id)
            st_entry = stats_cache.get(ck)
            if st_entry is None:
                return False
            if st_entry["key_norms"].get(key, 0.0) <= ZERO_FIX_TOLERANCE:
                return True
            if not is_lora and b_idx is not None:
                gates = st_entry["block_gates"].get(b_idx, [])
                if gates and max(gates) <= ZERO_FIX_TOLERANCE:
                    return True
            return False

        def _record_deferred_zero_state(
            s_id: str, key: str, b_idx: int | None, is_gate: bool, is_zero: bool
        ) -> None:
            if s_id not in deferred_key_zero:
                return
            deferred_key_zero[s_id][key] = is_zero
            if is_gate and b_idx is not None:
                deferred_block_gate_seen[s_id].add(b_idx)
                if not is_zero:
                    deferred_block_gate_active[s_id].add(b_idx)

        t_phase = time.perf_counter()
        total_keys = max(1, len(all_target_keys))
        num_stages = len(prepared_stages)
        stage_header = (
            f"Step 3/4: Merging {num_stages} Stages"
            if num_stages > 4
            else f"Step 3/4: Merging ({', '.join(ps['s_id'] for ps in prepared_stages)})"
        )
        processed_keys = 0

        for grp_label, grp_keys in block_groups:
            send_kitten_progress(
                unique_id,
                f"{stage_header} [{grp_label}]",
                f"Key {processed_keys + 1}/{total_keys}",
                processed_keys,
                total_keys,
            )
            pbar.update_absolute(25 + int((processed_keys / total_keys) * 65), 100)

            for k in grp_keys:
                processed_keys += 1
                clean_k = strip_diffusion_prefix(k)
                _, b_idx, suffix = parse_key_for_block(k)
                is_gate_key = suffix is not None and any(
                    suffix.endswith(z) for z in ZERO_INIT_SUFFIXES
                )

                gpu_calc_tensors: dict[str, torch.Tensor | None] = {}
                cpu_exact_refs: dict[str, torch.Tensor | None] = {}
                for m in active_m_list:
                    if m in aligned_sds:
                        cpu_exact_refs[m] = (
                            aligned_sds[m].get(k)
                            if m in keep_aligned_sd_m_ids
                            else aligned_sds[m].pop(k, None)
                        )

                def get_calc_tensor(
                    src_id: str,
                    _k: str = k,
                    _gpu: dict[str, torch.Tensor | None] = gpu_calc_tensors,
                    _cpu: dict[str, torch.Tensor | None] = cpu_exact_refs,
                ) -> torch.Tensor | None:
                    if src_id in _gpu:
                        return _gpu[src_id]
                    if src_id in aligned_lora_entries:
                        entry = aligned_lora_entries[src_id].get(_k)
                        if entry is not None:
                            gt = materialize_single_lora_entry(
                                entry,
                                lora_strengths.get(src_id, 1.0),
                                dtype=calc_dtype,
                                device=device,
                            )
                            _gpu[src_id] = gt
                            return gt
                    cpu_t = _cpu.get(src_id)
                    if cpu_t is None and src_id in sources_sd:
                        cpu_t = sources_sd[src_id].get(_k)
                    if cpu_t is None:
                        return None
                    gt = cpu_t.to(device=device, dtype=calc_dtype)
                    _gpu[src_id] = gt
                    return gt

                def get_dora_info(src_id: str, _k: str = k) -> tuple[torch.Tensor, float] | None:
                    d_scale = dora_mg_by_source.get(src_id, {}).get(_k)
                    if d_scale is None:
                        d_scale = dora_pt_by_source.get(src_id, {}).get(_k)
                    if d_scale is None:
                        return None
                    if src_id in aligned_lora_entries:
                        entry = aligned_lora_entries[src_id].get(_k)
                        e_scale = float(entry.get("scale", 1.0)) if isinstance(entry, dict) else 1.0
                        eff_str = float(lora_strengths.get(src_id, 1.0)) * e_scale
                    else:
                        eff_str = float(lora_strengths.get(src_id, 1.0))
                    return d_scale, eff_str

                if has_downstream_inspector:
                    for src_m in active_m_list:
                        if k not in precomputed_stats[src_m]:
                            if src_m in aligned_lora_entries:
                                if k in aligned_lora_entries[src_m]:
                                    gt_src = get_calc_tensor(src_m)
                                    precomputed_stats[src_m][k] = (
                                        inspect_tensor_stats(gt_src, device=device)
                                        if gt_src is not None
                                        else (0.0, False)
                                    )
                            else:
                                t_src = cpu_exact_refs.get(src_m)
                                if t_src is not None:
                                    if is_tensor_zero_fast(t_src, zero_tol=ZERO_FIX_TOLERANCE):
                                        precomputed_stats[src_m][k] = (0.0, False)
                                    else:
                                        gt_src = get_calc_tensor(src_m)
                                        precomputed_stats[src_m][k] = inspect_tensor_stats(
                                            gt_src, device=device
                                        )

                for ps in prepared_stages:
                    s_id = ps["s_id"]
                    st = ps["st"]
                    model_a_id = ps["model_a_id"]
                    model_b_id = ps["model_b_id"]
                    model_c_id = ps["model_c_id"]
                    has_model_c = ps["has_model_c"]
                    is_a_lora = ps["is_a_lora"]
                    is_b_lora = ps["is_b_lora"]
                    is_c_lora = ps["is_c_lora"]
                    both_ab_lora = ps["both_ab_lora"]
                    should_store_cpu = s_id in materialized_stage_ids
                    need_stage_norm = has_downstream_inspector

                    if s_id in stages_needing_deferred_zero_fix:
                        a_zero = _is_source_zero_deferred(model_a_id, k, b_idx, is_a_lora)
                        b_zero = _is_source_zero_deferred(model_b_id, k, b_idx, is_b_lora)
                        if b_zero and not a_zero:
                            key_zero_ov: dict[str, float] | None = {clean_k: 1.0}
                            stage_zero_fixes.setdefault(s_id, {})[clean_k] = 1.0
                        elif a_zero and not b_zero:
                            key_zero_ov = {clean_k: 0.0}
                            stage_zero_fixes.setdefault(s_id, {})[clean_k] = 0.0
                        else:
                            key_zero_ov = None
                    else:
                        key_zero_ov = ps["runtime_zero_ov"]

                    if ps.get("out_stage_is_lora"):
                        pt_s, mg_s = eval_dora_scale_for_stage(
                            ps,
                            k,
                            clean_k,
                            b_idx,
                            dora_pt_by_source,
                            dora_mg_by_source,
                            skipped_blocks_by_source,
                            runtime_zero_ov=key_zero_ov,
                        )
                        if pt_s is not None:
                            dora_pt_by_source[s_id][k] = pt_s
                        if mg_s is not None:
                            dora_mg_by_source[s_id][k] = mg_s

                    lin_a = sources_lineage[model_a_id].get(k, {})
                    lin_b = sources_lineage[model_b_id].get(k, {})
                    lin_c = sources_lineage[model_c_id].get(k, {}) if has_model_c else None

                    w, op, has_w_override, has_op_override = resolve_weight_and_op_for_key(
                        clean_k, st, runtime_overrides=key_zero_ov
                    )

                    skip_a = skipped_blocks_by_source.get(model_a_id, set())
                    skip_b = skipped_blocks_by_source.get(model_b_id, set())
                    if (
                        b_idx is not None
                        and not has_w_override
                        and not has_op_override
                        and op == "ws"
                    ):
                        b_in_a_skip = b_idx in skip_a
                        b_in_b_skip = b_idx in skip_b
                        if b_in_b_skip and not b_in_a_skip:
                            w = 1.0
                        elif b_in_a_skip and not b_in_b_skip:
                            w = 0.0
                        elif b_in_a_skip and b_in_b_skip:
                            skipped_blocks_by_source[s_id].add(b_idx)

                    ref_a = cpu_exact_refs.get(model_a_id)
                    ref_b = cpu_exact_refs.get(model_b_id)

                    if op == "ws" and not both_ab_lora and not is_a_lora and not is_b_lora:
                        if abs(w - 1.0) <= 1e-7 and ref_a is not None:
                            cpu_exact_refs[s_id] = ref_a
                            if model_a_id in gpu_calc_tensors:
                                gpu_calc_tensors[s_id] = gpu_calc_tensors[model_a_id]
                            if should_store_cpu:
                                sources_sd[s_id][k] = ref_a
                            sources_lineage[s_id][k] = dict(lin_a)
                            direct_stage_lineage[s_id][k] = {model_a_id: 1.0}
                            _record_deferred_zero_state(
                                s_id,
                                k,
                                b_idx,
                                is_gate_key,
                                is_tensor_zero_fast(ref_a, zero_tol=ZERO_FIX_TOLERANCE),
                            )
                            if need_stage_norm:
                                if (
                                    model_a_id in precomputed_stats
                                    and k in precomputed_stats[model_a_id]
                                ):
                                    precomputed_stats[s_id][k] = precomputed_stats[model_a_id][k]
                                else:
                                    precomputed_stats[s_id][k] = inspect_tensor_stats(
                                        ref_a, device=device
                                    )
                            if has_downstream_inspector:
                                precomputed_pair_diffs.setdefault((model_a_id, s_id), {})[k] = 0.0
                            continue
                        if abs(w) <= 1e-7 and ref_b is not None:
                            cpu_exact_refs[s_id] = ref_b
                            if model_b_id in gpu_calc_tensors:
                                gpu_calc_tensors[s_id] = gpu_calc_tensors[model_b_id]
                            if should_store_cpu:
                                sources_sd[s_id][k] = ref_b
                            sources_lineage[s_id][k] = dict(lin_b)
                            direct_stage_lineage[s_id][k] = {model_b_id: 1.0}
                            _record_deferred_zero_state(
                                s_id,
                                k,
                                b_idx,
                                is_gate_key,
                                is_tensor_zero_fast(ref_b, zero_tol=ZERO_FIX_TOLERANCE),
                            )
                            if need_stage_norm:
                                if (
                                    model_b_id in precomputed_stats
                                    and k in precomputed_stats[model_b_id]
                                ):
                                    precomputed_stats[s_id][k] = precomputed_stats[model_b_id][k]
                                else:
                                    precomputed_stats[s_id][k] = inspect_tensor_stats(
                                        ref_b, device=device
                                    )
                            if has_downstream_inspector:
                                precomputed_pair_diffs.setdefault((model_b_id, s_id), {})[k] = 0.0
                            continue

                    if ps.get("can_preserve_lowrank"):
                        a_entry = aligned_lora_entries.get(model_a_id, {}).get(k)
                        b_entry = aligned_lora_entries.get(model_b_id, {}).get(k)
                        a_is_dict = isinstance(a_entry, dict)
                        b_is_dict = isinstance(b_entry, dict)
                        a_has_dense = (
                            (gpu_calc_tensors.get(model_a_id) is not None)
                            or (cpu_exact_refs.get(model_a_id) is not None)
                            or (k in sources_sd.get(model_a_id, {}))
                        )
                        b_has_dense = (
                            (gpu_calc_tensors.get(model_b_id) is not None)
                            or (cpu_exact_refs.get(model_b_id) is not None)
                            or (k in sources_sd.get(model_b_id, {}))
                        )
                        a_zero = (a_entry is None) and (not a_has_dense)
                        b_zero = (b_entry is None) and (not b_has_dense)

                        lowrank_target: (
                            tuple[str, dict[str, Any], float, dict[str, float]] | None
                        ) = None
                        is_known_zero = False

                        if model_a_id == model_b_id and (
                            not has_model_c or model_c_id == model_a_id
                        ):
                            if a_zero:
                                is_known_zero = True
                            elif a_is_dict:
                                if op == "add":
                                    sf = 1.0 + float(w)
                                elif op == "sub":
                                    sf = 1.0 - float(w)
                                elif op == "add_diff":
                                    sf = 1.0 if has_model_c else (1.0 + float(w))
                                else:
                                    sf = 1.0
                                lowrank_target = (model_a_id, a_entry, sf, lin_a)
                        elif not has_model_c:
                            if a_zero and b_zero:
                                is_known_zero = True
                            elif op == "ws":
                                if abs(w - 1.0) <= 1e-7:
                                    if a_zero:
                                        is_known_zero = True
                                    elif a_is_dict:
                                        lowrank_target = (model_a_id, a_entry, 1.0, lin_a)
                                elif abs(w) <= 1e-7:
                                    if b_zero:
                                        is_known_zero = True
                                    elif b_is_dict:
                                        lowrank_target = (model_b_id, b_entry, 1.0, lin_b)
                                elif b_zero and a_is_dict:
                                    lowrank_target = (model_a_id, a_entry, float(w), lin_a)
                                elif a_zero and b_is_dict:
                                    lowrank_target = (model_b_id, b_entry, 1.0 - float(w), lin_b)
                            elif op in ("add", "sub"):
                                sign = 1.0 if op == "add" else -1.0
                                if abs(w) <= 1e-7 or b_zero:
                                    if a_zero:
                                        is_known_zero = True
                                    elif a_is_dict:
                                        lowrank_target = (model_a_id, a_entry, 1.0, lin_a)
                                elif a_zero and b_is_dict:
                                    lowrank_target = (model_b_id, b_entry, sign * float(w), lin_b)
                            elif op in ("cosine_a", "cosine_b") and abs(1.0 - float(w)) <= 1e-7:
                                if a_zero:
                                    is_known_zero = True
                                elif a_is_dict:
                                    lowrank_target = (model_a_id, a_entry, 1.0, lin_a)

                        if is_known_zero:
                            dora_pt_by_source[s_id].pop(k, None)
                            dora_mg_by_source[s_id].pop(k, None)
                            _record_deferred_zero_state(s_id, k, b_idx, is_gate_key, True)
                            if need_stage_norm:
                                precomputed_stats[s_id][k] = (0.0, False)
                            continue

                        if lowrank_target is not None:
                            src_id, src_entry, scale_factor, src_lin = lowrank_target
                            base_str = float(lora_strengths.get(src_id, 1.0))
                            new_scale = (
                                float(src_entry.get("scale", 1.0)) * base_str * float(scale_factor)
                            )
                            if abs(new_scale) > 1e-7:
                                new_entry = dict(src_entry)
                                new_entry["scale"] = new_scale
                                aligned_lora_entries[s_id][k] = new_entry
                                sources_lineage[s_id][k] = combine_lineage_dicts(
                                    [(float(scale_factor), src_lin)]
                                )
                                direct_stage_lineage[s_id][k] = {
                                    src_id: round(float(scale_factor), 6)
                                }
                                _record_deferred_zero_state(
                                    s_id,
                                    k,
                                    b_idx,
                                    is_gate_key,
                                    _sample_lora_entry_is_zero(
                                        new_entry, zero_tol=ZERO_FIX_TOLERANCE
                                    ),
                                )
                                if model_a_id != model_b_id and src_id in (model_a_id, model_b_id):
                                    pt_src = dora_pt_by_source.get(src_id, {}).get(k)
                                    mg_src = dora_mg_by_source.get(src_id, {}).get(k)
                                    if pt_src is not None:
                                        dora_pt_by_source[s_id][k] = pt_src
                                    else:
                                        dora_pt_by_source[s_id].pop(k, None)
                                    if mg_src is not None:
                                        dora_mg_by_source[s_id][k] = mg_src
                                    else:
                                        dora_mg_by_source[s_id].pop(k, None)

                                if need_stage_norm:
                                    if (
                                        src_id in precomputed_stats
                                        and k in precomputed_stats[src_id]
                                    ):
                                        sw, snan = precomputed_stats[src_id][k]
                                        precomputed_stats[s_id][k] = (
                                            (sw * abs(float(scale_factor)))
                                            if sw is not None
                                            else 0.0,
                                            snan,
                                        )
                                    else:
                                        gt_src = get_calc_tensor(src_id)
                                        sw, snan = (
                                            inspect_tensor_stats(gt_src, device=device)
                                            if gt_src is not None
                                            else (0.0, False)
                                        )
                                        precomputed_stats[s_id][k] = (
                                            (sw or 0.0) * abs(float(scale_factor)),
                                            snan,
                                        )
                                if has_downstream_inspector:
                                    if abs(float(scale_factor) - 1.0) <= 1e-7:
                                        precomputed_pair_diffs.setdefault((src_id, s_id), {})[k] = (
                                            0.0
                                        )
                                    else:
                                        gt_src = get_calc_tensor(src_id)
                                        if gt_src is not None:
                                            precomputed_pair_diffs.setdefault((src_id, s_id), {})[
                                                k
                                            ] = inspect_tensor_diff(
                                                gt_src,
                                                gt_src * float(scale_factor),
                                                device=device,
                                            )
                            else:
                                dora_pt_by_source[s_id].pop(k, None)
                                dora_mg_by_source[s_id].pop(k, None)
                                _record_deferred_zero_state(s_id, k, b_idx, is_gate_key, True)
                                if need_stage_norm:
                                    precomputed_stats[s_id][k] = (0.0, False)
                                if has_downstream_inspector:
                                    gt_src = get_calc_tensor(src_id)
                                    if gt_src is not None:
                                        precomputed_pair_diffs.setdefault((src_id, s_id), {})[k] = (
                                            inspect_tensor_diff(
                                                gt_src, torch.zeros_like(gt_src), device=device
                                            )
                                        )
                            continue

                    merged_gpu, is_exact_a, is_exact_b, cos_k_blend = eval_single_key_stage_recipe(
                        ps,
                        k,
                        clean_k,
                        b_idx,
                        get_calc_tensor,
                        skipped_blocks_by_source,
                        get_dora_info_fn=get_dora_info,
                        runtime_zero_ov=key_zero_ov,
                    )
                    if merged_gpu is None:
                        _record_deferred_zero_state(s_id, k, b_idx, is_gate_key, True)
                        continue

                    if merged_gpu.is_floating_point() and not bool(
                        torch.isfinite(merged_gpu).all().item()
                    ):
                        print(
                            f"[KittenMerger] WARNING: Non-finite tensor at stage {s_id}, key {k} — clamping"
                        )
                        merged_gpu = torch.nan_to_num(merged_gpu, nan=0.0, posinf=1e6, neginf=-1e6)

                    gpu_calc_tensors[s_id] = merged_gpu
                    store_dtype = calc_dtype

                    if s_id in deferred_key_zero:
                        m_is_zero = (
                            True
                            if (not merged_gpu.is_floating_point() or merged_gpu.numel() == 0)
                            else float(merged_gpu.abs().max().item()) <= ZERO_FIX_TOLERANCE
                        )
                        _record_deferred_zero_state(s_id, k, b_idx, is_gate_key, m_is_zero)

                    if need_stage_norm:
                        precomputed_stats[s_id][k] = inspect_tensor_stats(merged_gpu, device=device)

                    if has_downstream_inspector:
                        out_is_lora = ps.get("out_stage_is_lora", False)
                        ta_g = gpu_calc_tensors.get(model_a_id)
                        if (
                            ta_g is not None
                            and ta_g.shape == merged_gpu.shape
                            and (not is_a_lora or out_is_lora)
                        ):
                            precomputed_pair_diffs.setdefault((model_a_id, s_id), {})[k] = (
                                0.0
                                if is_exact_a
                                else inspect_tensor_diff(ta_g, merged_gpu, device=device)
                            )
                        tb_g = gpu_calc_tensors.get(model_b_id)
                        if (
                            tb_g is not None
                            and tb_g.shape == merged_gpu.shape
                            and (not is_b_lora or out_is_lora)
                        ):
                            precomputed_pair_diffs.setdefault((model_b_id, s_id), {})[k] = (
                                0.0
                                if is_exact_b
                                else inspect_tensor_diff(tb_g, merged_gpu, device=device)
                            )
                        if has_model_c and (not is_c_lora or out_is_lora):
                            tc_g = gpu_calc_tensors.get(model_c_id)
                            if tc_g is not None and tc_g.shape == merged_gpu.shape:
                                precomputed_pair_diffs.setdefault((model_c_id, s_id), {})[k] = (
                                    inspect_tensor_diff(tc_g, merged_gpu, device=device)
                                )

                    if is_exact_a and ref_a is not None and ref_a.dtype == store_dtype:
                        cpu_exact_refs[s_id] = ref_a
                        if should_store_cpu:
                            sources_sd[s_id][k] = ref_a
                    elif is_exact_b and ref_b is not None and ref_b.dtype == store_dtype:
                        cpu_exact_refs[s_id] = ref_b
                        if should_store_cpu:
                            sources_sd[s_id][k] = ref_b
                    elif should_store_cpu:
                        cpu_t = merged_gpu.to(device="cpu", dtype=store_dtype).contiguous()
                        cpu_exact_refs[s_id] = cpu_t
                        sources_sd[s_id][k] = cpu_t

                    dir_a = {model_a_id: 1.0}
                    dir_b = {model_b_id: 1.0}
                    dir_c = {model_c_id: 1.0} if has_model_c else None

                    tc_g_chk = gpu_calc_tensors.get(model_c_id) if has_model_c else None
                    ta_g_chk = gpu_calc_tensors.get(model_a_id)
                    used_valid_c = has_model_c and (
                        (
                            tc_g_chk is not None
                            and ta_g_chk is not None
                            and tc_g_chk.shape == ta_g_chk.shape
                        )
                        or is_c_lora
                    )

                    if is_exact_a:
                        sources_lineage[s_id][k] = dict(lin_a)
                        direct_stage_lineage[s_id][k] = dir_a
                    elif is_exact_b:
                        sources_lineage[s_id][k] = dict(lin_b)
                        direct_stage_lineage[s_id][k] = dir_b
                    elif op == "ws":
                        if not is_a_lora and is_b_lora:
                            terms = [(1.0, lin_a), (1.0 - w, lin_b)]
                            d_terms = [(1.0, dir_a), (1.0 - w, dir_b)]
                        elif is_a_lora and not is_b_lora:
                            terms = [(w, lin_a), (1.0, lin_b)]
                            d_terms = [(w, dir_a), (1.0, dir_b)]
                        else:
                            terms = [(w, lin_a), (1.0 - w, lin_b)]
                            d_terms = [(w, dir_a), (1.0 - w, dir_b)]
                        sources_lineage[s_id][k] = combine_lineage_dicts(terms)
                        direct_stage_lineage[s_id][k] = combine_lineage_dicts(d_terms)
                    elif op == "add":
                        sources_lineage[s_id][k] = combine_lineage_dicts([(1.0, lin_a), (w, lin_b)])
                        direct_stage_lineage[s_id][k] = combine_lineage_dicts(
                            [(1.0, dir_a), (w, dir_b)]
                        )
                    elif op == "sub":
                        sources_lineage[s_id][k] = combine_lineage_dicts(
                            [(1.0, lin_a), (-w, lin_b)]
                        )
                        direct_stage_lineage[s_id][k] = combine_lineage_dicts(
                            [(1.0, dir_a), (-w, dir_b)]
                        )
                    elif op == "add_diff":
                        if used_valid_c and lin_c is not None:
                            sources_lineage[s_id][k] = combine_lineage_dicts(
                                [(1.0, lin_a), (w, lin_b), (-w, lin_c)]
                            )
                            direct_stage_lineage[s_id][k] = combine_lineage_dicts(
                                [(1.0, dir_a), (w, dir_b), (-w, dir_c)]
                            )
                        else:
                            sources_lineage[s_id][k] = combine_lineage_dicts(
                                [(1.0, lin_a), (w, lin_b)]
                            )
                            direct_stage_lineage[s_id][k] = combine_lineage_dicts(
                                [(1.0, dir_a), (w, dir_b)]
                            )
                    elif op in ("cosine_a", "cosine_b"):
                        kb = cos_k_blend if cos_k_blend is not None else (1.0 - w)
                        if used_valid_c and lin_c is not None:
                            sources_lineage[s_id][k] = combine_lineage_dicts(
                                [(1.0, lin_a), (kb, lin_b), (-kb, lin_c)]
                            )
                            direct_stage_lineage[s_id][k] = combine_lineage_dicts(
                                [(1.0, dir_a), (kb, dir_b), (-kb, dir_c)]
                            )
                        elif not is_a_lora and is_b_lora:
                            sources_lineage[s_id][k] = combine_lineage_dicts(
                                [(1.0, lin_a), (kb, lin_b)]
                            )
                            direct_stage_lineage[s_id][k] = combine_lineage_dicts(
                                [(1.0, dir_a), (kb, dir_b)]
                            )
                        else:
                            sources_lineage[s_id][k] = combine_lineage_dicts(
                                [(1.0 - kb, lin_a), (kb, lin_b)]
                            )
                            direct_stage_lineage[s_id][k] = combine_lineage_dicts(
                                [(1.0 - kb, dir_a), (kb, dir_b)]
                            )

                gpu_calc_tensors.clear()
                cpu_exact_refs.clear()

                if processed_keys % 256 == 0:
                    gc.collect()
                    comfy.model_management.soft_empty_cache()

        # Finalize deferred zero-fix maps onto prepared_stages so ModelMergeInspector
        # evaluates virtual stages identically to AnimaModelMerger.
        for ps in prepared_stages:
            if ps["s_id"] in stages_needing_deferred_zero_fix:
                ps["runtime_zero_ov"] = stage_zero_fixes.get(ps["s_id"]) or None

        timings[f"Merge ({len(prepared_stages)} st)"] = time.perf_counter() - t_phase
        t_phase = time.perf_counter()
        send_kitten_progress(
            unique_id, "Step 4/4: Building Outputs", "Wrapping ModelPatchers", 1, 1
        )
        pbar.update_absolute(92, 100)

        passthrough_mps: dict[str, Any] = {}
        for i in range(1, json_model_output_count + 1):
            m_id = f"m{i}"
            if m_id not in models_dict:
                passthrough_mps[m_id] = None
            elif m_id in aligned_lora_entries:
                passthrough_mps[m_id] = self._build_model_patcher_from_sd(
                    aligned_sds.get(m_id),
                    None,
                    node_key=node_key,
                    resolved_tier=resolved_tier,
                    is_lora_output=True,
                    merged_flag=False,
                    source_id=m_id,
                    display_name=getattr(models_dict[m_id], "_kitten_display_name", m_id),
                    lora_entries=aligned_lora_entries[m_id],
                    lora_strength=lora_strengths.get(m_id, 1.0),
                    dora_scales_passthrough=dora_pt_by_source.get(m_id),
                    dora_scales_merged=dora_mg_by_source.get(m_id),
                )
            elif m_id not in aligned_sds or m_id not in scaled_models_converted:
                cloned = models_dict[m_id].clone()
                cloned._kitten_merged = False
                cloned._kitten_source_id = m_id
                cloned._kitten_display_name = getattr(
                    models_dict[m_id], "_kitten_display_name", None
                )
                forced_dt = getattr(models_dict[m_id], "_kitten_forced_dtype", None)
                if forced_dt is not None:
                    cloned._kitten_forced_dtype = forced_dt
                passthrough_mps[m_id] = cloned
            elif source_is_lora[m_id]:
                passthrough_mps[m_id] = self._build_model_patcher_from_sd(
                    aligned_sds[m_id],
                    None,
                    node_key=node_key,
                    resolved_tier=resolved_tier,
                    is_lora_output=True,
                    merged_flag=False,
                    source_id=m_id,
                    display_name=getattr(models_dict[m_id], "_kitten_display_name", m_id),
                    dora_scales_passthrough=dora_pt_by_source.get(m_id),
                    dora_scales_merged=dora_mg_by_source.get(m_id),
                )
            else:
                passthrough_mps[m_id] = self._build_model_patcher_from_sd(
                    aligned_sds[m_id],
                    template_mp,
                    node_key=node_key,
                    resolved_tier=resolved_tier,
                    is_lora_output=False,
                    merged_flag=False,
                    source_id=m_id,
                    display_name=getattr(models_dict[m_id], "_kitten_display_name", None),
                )

        stage_custom_names = {
            s_id: (stage_meta_by_id[s_id]["st"].get("name") or "").strip()
            for s_id in stage_ids_in_order
        }
        stage_mps: dict[str, Any] = {}
        virtual_stage_mps: dict[str, Any] = {}
        for s_id in stage_ids_in_order:
            disp_name = stage_custom_names.get(s_id) or s_id
            stage_sd = sources_sd.pop(s_id, {})
            stage_is_lora = source_is_lora.get(s_id, False)
            if s_id not in active_stage_ids:
                stage_mps[s_id] = None
                virtual_stage_mps[s_id] = None
            elif s_id in materialized_stage_ids and (stage_sd or s_id in aligned_lora_entries):
                stage_template = None if stage_is_lora else template_mp
                mp_out = self._build_model_patcher_from_sd(
                    stage_sd,
                    stage_template,
                    node_key=node_key,
                    resolved_tier=resolved_tier,
                    is_lora_output=stage_is_lora,
                    merged_flag=True,
                    stage_id=s_id,
                    display_name=disp_name,
                    lora_entries=aligned_lora_entries.get(s_id),
                    lora_strength=lora_strengths.get(s_id, 1.0),
                    dora_scales_passthrough=dora_pt_by_source.get(s_id),
                    dora_scales_merged=dora_mg_by_source.get(s_id),
                )
                stage_mps[s_id] = mp_out
                virtual_stage_mps[s_id] = mp_out
            else:
                stage_mps[s_id] = None
                virtual_stage_mps[s_id] = VirtualStageModel(
                    s_id,
                    display_name=disp_name,
                    is_lora=stage_is_lora,
                )
            del stage_sd

        sources_sd.clear()
        aligned_sds.clear()
        aligned_lora_entries.clear()
        gc.collect()
        comfy.model_management.soft_empty_cache()

        palette: list[dict[str, float]] = []
        palette_map: dict[str, int] = {}
        stage_key_maps: dict[str, dict[str, int]] = {}
        stage_direct_maps: dict[str, dict[str, int]] = {}

        for s_id in enabled_in_order:
            s_kmap: dict[str, int] = {}
            for k, lin_dict in sources_lineage.get(s_id, {}).items():
                sig_str = json.dumps(lin_dict, sort_keys=True)
                if sig_str not in palette_map:
                    palette_map[sig_str] = len(palette)
                    palette.append(lin_dict)
                s_kmap[k] = palette_map[sig_str]
            stage_key_maps[s_id] = s_kmap

            d_kmap: dict[str, int] = {}
            for k, d_dict in direct_stage_lineage.get(s_id, {}).items():
                d_sig_str = json.dumps(d_dict, sort_keys=True)
                if d_sig_str not in palette_map:
                    palette_map[d_sig_str] = len(palette)
                    palette.append(d_dict)
                d_kmap[k] = palette_map[d_sig_str]
            stage_direct_maps[s_id] = d_kmap

        inspector_m_ids: set[str] = set()
        for s_id in enabled_in_order:
            meta = stage_meta_by_id[s_id]
            for dep in (
                meta["model_a_id"],
                meta["model_b_id"],
                meta["model_c_id"] if meta["has_model_c"] else None,
            ):
                if dep in models_dict:
                    inspector_m_ids.add(dep)
        if not inspector_m_ids:
            inspector_m_ids = set(m_ids)

        bundled_models: list[tuple[str, Any]] = []
        for i in range(1, json_model_output_count + 1):
            m_id = f"m{i}"
            if m_id in inspector_m_ids and passthrough_mps.get(m_id) is not None:
                bundled_models.append((m_id, passthrough_mps[m_id]))
        for s_id in enabled_in_order:
            if virtual_stage_mps.get(s_id) is not None:
                bundled_models.append((s_id, virtual_stage_mps[s_id]))

        output_slot_order = [f"m{i}" for i in range(1, json_model_output_count + 1)] + list(
            stage_ids_in_order
        )
        all_passthrough_and_stages = dict(passthrough_mps)
        all_passthrough_and_stages.update(stage_mps)

        last_active_stage_id = enabled_in_order[-1] if enabled_in_order else None
        schema_payload = MergerSchemaPayload(
            json.dumps(
                {
                    "kitten_merge_schema": 1,
                    "target_tier": resolved_tier,
                    "stages_summary": (
                        " | ".join(stage_summaries) if stage_summaries else "passthrough"
                    ),
                    "stage_summaries_by_id": stage_summaries_by_id,
                    "palette": palette,
                    "key_map": (
                        stage_key_maps.get(last_active_stage_id, {}) if last_active_stage_id else {}
                    ),
                    "stage_key_maps": stage_key_maps,
                    "stage_direct_maps": stage_direct_maps,
                }
            ),
            bundled_models=bundled_models,
            stage_recipes=prepared_stages,
            is_lora_map=source_is_lora,
            output_slot_order=output_slot_order,
            passthrough_models=all_passthrough_and_stages,
            precomputed_stats=precomputed_stats,
            precomputed_pair_diffs=precomputed_pair_diffs,
            skipped_blocks_by_source=skipped_blocks_by_source,
            dora_pt_by_source=dora_pt_by_source,
            dora_mg_by_source=dora_mg_by_source,
            lora_strengths=lora_strengths,
            calc_dtype=calc_dtype,
        )
        AnimaModelMerger._allocated_schemas_by_node.setdefault(node_key, []).append(
            weakref.ref(schema_payload)
        )

        ordered_model_outputs: list[Any] = [
            passthrough_mps.get(f"m{i}") for i in range(1, json_model_output_count + 1)
        ]
        ordered_model_outputs.extend(stage_mps.get(s_id) for s_id in stage_ids_in_order)

        while len(ordered_model_outputs) < MAX_TOTAL_MODEL_OUTPUTS:
            ordered_model_outputs.append(None)

        timings["Build Patchers"] = time.perf_counter() - t_phase
        total_elapsed = time.perf_counter() - t_start_total
        timing_str = " | ".join(f"{k}: {v:.2f}s" for k, v in timings.items())
        print(f"[KittenMerger] AnimaModelMerger finished in {total_elapsed:.2f}s ({timing_str})")

        pbar.update_absolute(100, 100)
        send_kitten_progress(unique_id, "done", f"Completed in {total_elapsed:.2f}s", 100, 100)

        ret = {
            "ui": {
                "leaf_keys": [clean_leaf_keys],
                "detected_tier": [resolved_tier],
                "stage_zero_fixes": [stage_zero_fixes],
                "model_names": [model_names_by_id],
            },
            "result": (schema_payload,) + tuple(ordered_model_outputs[:MAX_TOTAL_MODEL_OUTPUTS]),
        }

        with AnimaModelMerger._cache_lock:
            if len(AnimaModelMerger._last_merge_cache) >= MAX_NODE_CACHE_ENTRIES:
                oldest = next(iter(AnimaModelMerger._last_merge_cache))
                AnimaModelMerger._last_merge_cache.pop(oldest, None)
            AnimaModelMerger._last_merge_cache[node_key] = (merge_sig, ret)
        return ret
