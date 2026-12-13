import gc
import json
import time
import threading
import weakref
import torch
import comfy.model_management
import comfy.utils

from .loader_nodes import (
    KittenLoRAModel,
    apply_dora_to_base_weight,
    materialize_single_lora_entry,
)
from .utils import (
    MAX_DYNAMIC_MODELS,
    ZERO_INIT_SUFFIXES,
    EPSILON,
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
ZERO_FIX_TOLERANCE = 1e-3

EMBEDDER_PREFIXES = (
    "pos_embedder.",
    "x_embedder.",
    "t_embedder.",
    "t_embedding_norm.",
)

ADAPTER_SUB_PREFIXES = (
    "llm_adapter.embed.",
    "llm_adapter.norm.",
    "llm_adapter.out_proj.",
    "llm_adapter.blocks.0.",
    "llm_adapter.blocks.1.",
    "llm_adapter.blocks.2.",
    "llm_adapter.blocks.3.",
    "llm_adapter.blocks.4.",
    "llm_adapter.blocks.5.",
)

BLOCK_SUB_LAYERS = (
    "adaln_modulation_self_attn",
    "adaln_modulation_cross_attn",
    "adaln_modulation_mlp",
    "self_attn",
    "cross_attn",
    "mlp",
)

FINAL_SUB_PREFIXES = (
    "final_layer.adaln_modulation.",
    "final_layer.linear.",
)

VALID_OPS = ("ws", "add", "sub", "add_diff", "cosine_a", "cosine_b")


class VirtualStageModel:
    """
    Lightweight placeholder for an intermediate stage (e.g. s1..s4) that has no downstream
    MODEL wires. Takes 0 MB of RAM while allowing ModelMergeInspector to evaluate it per-key.
    """
    def __init__(self, stage_id, display_name=None, is_lora=False):
        self._kitten_is_virtual_stage = True
        self._kitten_merged = True
        self._kitten_stage_id = stage_id
        self._kitten_source_id = None
        self._kitten_is_lora = is_lora
        self._kitten_display_name = display_name or stage_id
        self.patches = {}
        self.patches_uuid = stage_id
        self.model = self

    def state_dict(self):
        raise RuntimeError(
            f"VirtualStageModel '{self._kitten_stage_id}' has no tensors. "
            "Wire its MODEL output from Anima Model Merger to materialize it."
        )

    def clone(self):
        return VirtualStageModel(
            self._kitten_stage_id,
            display_name=self._kitten_display_name,
            is_lora=self._kitten_is_lora,
        )


def resolve_key_hierarchy(clean_key):
    if clean_key.startswith("blocks."):
        parts = clean_key.split(".")
        if len(parts) >= 3:
            b_prefix = f"blocks.{parts[1]}."
            sub_name = parts[2]
            sub_prefix = f"{b_prefix}{sub_name}."
            return b_prefix, sub_prefix, clean_key
        if len(parts) >= 2:
            b_prefix = f"blocks.{parts[1]}."
            return b_prefix, None, clean_key

    if clean_key.startswith("llm_adapter."):
        for sub_p in ADAPTER_SUB_PREFIXES:
            if clean_key.startswith(sub_p):
                return "llm_adapter.", sub_p, clean_key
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


def resolve_weight_and_op_for_key(clean_key, stage_data, runtime_overrides=None):
    overrides = stage_data.get("overrides") or {}
    op_overrides = stage_data.get("op_overrides") or {}
    global_ratio = float(stage_data.get("global_ratio", 0.5))
    global_op = stage_data.get("global_op", "ws")
    if global_op not in VALID_OPS:
        global_op = "ws"

    lvl1, lvl2, lvl3 = resolve_key_hierarchy(clean_key)

    w = global_ratio
    w_over = False

    if runtime_overrides:
        if lvl3 and lvl3 in runtime_overrides:
            w, w_over = float(runtime_overrides[lvl3]), True
        elif lvl2 and lvl2 in runtime_overrides:
            w, w_over = float(runtime_overrides[lvl2]), True
        elif lvl1 and lvl1 in runtime_overrides:
            w, w_over = float(runtime_overrides[lvl1]), True

    if not w_over:
        if lvl3 and lvl3 in overrides:
            w, w_over = float(overrides[lvl3]), True
        elif lvl2 and lvl2 in overrides:
            w, w_over = float(overrides[lvl2]), True
        elif lvl1 and lvl1 in overrides:
            w, w_over = float(overrides[lvl1]), True

    op = global_op
    op_over = False
    if lvl3 and lvl3 in op_overrides and op_overrides[lvl3] in VALID_OPS:
        op, op_over = op_overrides[lvl3], True
    elif lvl2 and lvl2 in op_overrides and op_overrides[lvl2] in VALID_OPS:
        op, op_over = op_overrides[lvl2], True
    elif lvl1 and lvl1 in op_overrides and op_overrides[lvl1] in VALID_OPS:
        op, op_over = op_overrides[lvl1], True

    return w, op, w_over, op_over


def get_cached_source_stats(src_id, sd, all_target_keys, stats_cache, is_lora=False, zero_tol=ZERO_FIX_TOLERANCE):
    if src_id in stats_cache:
        return stats_cache[src_id]

    key_norms = {}
    block_gates = {}
    block_all = {}
    sublayer_max = {}

    for k in all_target_keys:
        t = sd.get(k)
        _, b_idx, suffix = parse_key_for_block(k)
        is_gate = suffix is not None and any(suffix.endswith(z) for z in ZERO_INIT_SUFFIXES)

        if t is None:
            n = 0.0
        elif isinstance(t, dict):
            sample_t = t.get("diff") if t.get("diff") is not None else t.get("up")
            n = 0.0 if (sample_t is None or is_tensor_zero_fast(sample_t, zero_tol=zero_tol)) else 1.0
        elif isinstance(t, tuple):
            n = 1.0
        elif is_tensor_zero_fast(t, zero_tol=zero_tol):
            n = 0.0
        else:
            n = 1.0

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
    stats_cache[src_id] = entry
    return entry


def compute_stage_zero_fix_overrides(
    model_a_id,
    sd_a,
    model_b_id,
    sd_b,
    all_target_keys,
    stats_cache,
    is_a_lora=False,
    is_b_lora=False,
    device=None,
    zero_tol=ZERO_FIX_TOLERANCE,
):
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

    muted_blocks_a = set()
    muted_blocks_b = set()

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

    leaf_fixes = {}
    both_zero_leaves = set()
    lvl1_children = {}
    lvl2_children = {}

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
            a_zero = (key_norms_a.get(k, 0.0) <= zero_tol) or (b_idx is not None and b_idx in muted_blocks_a)

        if is_b_lora:
            b_zero = (
                (b_idx is not None and b_idx in muted_blocks_b)
                or (lvl2 is not None and sublayer_max_b.get(lvl2, 0.0) <= zero_tol)
                or (k in sd_b and key_norms_b.get(k, 0.0) <= zero_tol)
            )
        else:
            b_zero = (key_norms_b.get(k, 0.0) <= zero_tol) or (b_idx is not None and b_idx in muted_blocks_b)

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
            collapsed[lvl1] = target_v
            for c in children:
                collapsed.pop(c, None)
                _, l2, _ = resolve_key_hierarchy(c)
                if l2:
                    collapsed.pop(l2, None)

    return collapsed


def compute_tensor_cosine_sim(ta, tb):
    a_flat = ta.reshape(-1)
    b_flat = tb.reshape(-1)
    norm_a = torch.linalg.norm(a_flat).item()
    norm_b = torch.linalg.norm(b_flat).item()
    if norm_a < 1e-8 or norm_b < 1e-8:
        return 0.0
    sim = torch.dot(a_flat, b_flat).item() / (norm_a * norm_b)
    return max(0.0, min(1.0, sim))


def combine_lineage_dicts(terms):
    combined = {}
    for coeff, lin in terms:
        if abs(coeff) <= 1e-9 or not lin:
            continue
        for src_m, src_w in lin.items():
            combined[src_m] = combined.get(src_m, 0.0) + coeff * src_w
    return {k: round(v, 6) for k, v in combined.items() if abs(v) > 1e-6}


def align_sd_keys_to_reference(sd, clean_to_ref_key):
    if not clean_to_ref_key:
        return sd
    aligned = {}
    for k, v in sd.items():
        clean_k = strip_diffusion_prefix(k)
        target_k = clean_to_ref_key.get(clean_k, k)
        aligned[target_k] = v
    return aligned


def eval_dora_scale_for_stage(ps, k, clean_k, b_idx, dora_pt_map, dora_mg_map, skipped_blocks_by_source):
    """
    Computes both the Passthrough and Merged `dora_scale` tensors for a LoRA stage.
    - Passthrough: preserves the primary LoRA source's original `dora_scale`.
    - Merge: interpolates `dora_scale` on `ws`/`cosine` stages, extrapolates `A + w*(B - C)`
      on `add_diff` stages, and preserves `A`'s base row scale on 2-input `add`/`sub` stages
      so subtracting two LoRAs never zeroes out the base model's row norm.
    """
    st = ps["st"]
    model_a_id = ps["model_a_id"]
    model_b_id = ps["model_b_id"]
    model_c_id = ps["model_c_id"]
    has_model_c = ps["has_model_c"]
    runtime_zero_ov = ps["runtime_zero_ov"]

    pt_a = dora_pt_map.get(model_a_id, {}).get(k)
    pt_b = dora_pt_map.get(model_b_id, {}).get(k)
    mg_a = dora_mg_map.get(model_a_id, {}).get(k)
    mg_b = dora_mg_map.get(model_b_id, {}).get(k)
    mg_c = dora_mg_map.get(model_c_id, {}).get(k) if has_model_c else None

    pt_out = pt_a if pt_a is not None else pt_b
    if mg_a is None and mg_b is None:
        return pt_out, None
    if mg_a is None:
        return pt_out, mg_b
    if mg_b is None or mg_a.shape != mg_b.shape:
        return pt_out, mg_a

    w, op, has_w_override, has_op_override = resolve_weight_and_op_for_key(
        clean_k, st, runtime_overrides=runtime_zero_ov
    )
    skip_a = skipped_blocks_by_source.get(model_a_id, set())
    skip_b = skipped_blocks_by_source.get(model_b_id, set())
    if b_idx is not None and not has_w_override and not has_op_override and op == "ws":
        if (b_idx in skip_b) and (b_idx not in skip_a):
            w = 1.0
        elif (b_idx in skip_a) and (b_idx not in skip_b):
            w = 0.0

    orig_dt = mg_a.dtype
    da = mg_a.detach().float()
    db = mg_b.detach().float()

    if op == "ws":
        if abs(w - 1.0) <= 1e-7:
            return pt_a, mg_a
        if abs(w) <= 1e-7:
            return (pt_b if pt_b is not None else pt_a), mg_b
        merged_s = torch.lerp(db, da, float(w)).clamp(min=EPSILON * 100).to(dtype=orig_dt).contiguous()
        return pt_out, merged_s

    if op == "add_diff" and mg_c is not None and mg_c.shape == mg_a.shape:
        dc = mg_c.detach().float()
        merged_s = (da + float(w) * (db - dc)).clamp(min=EPSILON * 100).to(dtype=orig_dt).contiguous()
        return pt_out, merged_s

    if op in ("cosine_a", "cosine_b"):
        t_b = 1.0 - float(w)
        merged_s = torch.lerp(da, db, max(0.0, min(1.0, t_b * 0.5))).clamp(min=EPSILON * 100).to(dtype=orig_dt).contiguous()
        return pt_out, merged_s

    # For 2-model `add` / `sub`, `dora_scale` represents full weight magnitude ||W_0 + ΔW||,
    # so subtracting `w * db` directly would destroy the base weight norm ||W_0||.
    # Instead, shift by the inter-epoch scale difference (db - da) or preserve da when A == B.
    if model_a_id == model_b_id:
        return pt_out, mg_a
    sign = 1.0 if op == "add" else -1.0
    merged_s = (da + sign * float(w) * (db - da)).clamp(min=EPSILON * 100).to(dtype=orig_dt).contiguous()
    return pt_out, merged_s


def eval_single_key_stage_recipe(
    ps,
    k,
    clean_k,
    b_idx,
    get_calc_tensor_fn,
    skipped_blocks_by_source,
    get_dora_info_fn=None,
):
    """
    Evaluates a single stage `ps` on a single key `k` on the GPU in `calc_dtype`.
    Returns (merged_gpu_tensor_or_None, is_exact_a, is_exact_b).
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
    runtime_zero_ov = ps["runtime_zero_ov"]

    ta_calc = get_calc_tensor_fn(model_a_id)
    tb_calc = get_calc_tensor_fn(model_b_id)
    tc_calc = get_calc_tensor_fn(model_c_id) if has_model_c else None

    if ta_calc is None and tb_calc is None:
        return None, False, False

    if both_ab_lora:
        if ta_calc is None and tb_calc is not None:
            ta_calc = torch.zeros_like(tb_calc)
        elif tb_calc is None and ta_calc is not None:
            tb_calc = torch.zeros_like(ta_calc)
    else:
        if ta_calc is None and is_a_lora and tb_calc is not None:
            return tb_calc, False, True
        if tb_calc is None and is_b_lora and ta_calc is not None:
            return ta_calc, True, False
        if ta_calc is None:
            return tb_calc, False, True
        if tb_calc is None:
            return ta_calc, True, False

    if ta_calc.shape != tb_calc.shape or not ta_calc.is_floating_point():
        return ta_calc, True, False

    w, op, has_w_override, has_op_override = resolve_weight_and_op_for_key(
        clean_k, st, runtime_overrides=runtime_zero_ov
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
                return ta_calc, True, False
            if dora_b is not None:
                d_scale, b_str = dora_b
                unscaled_b = tb_calc / b_str if abs(b_str) > 1e-7 else tb_calc
                return apply_dora_to_base_weight(ta_calc, unscaled_b, d_scale, eff_b_w * b_str), False, False
            return ta_calc + eff_b_w * tb_calc, False, False
        elif is_a_lora and not is_b_lora:
            if abs(w) <= 1e-7:
                return tb_calc, False, True
            if dora_a is not None:
                d_scale, a_str = dora_a
                unscaled_a = ta_calc / a_str if abs(a_str) > 1e-7 else ta_calc
                return apply_dora_to_base_weight(tb_calc, unscaled_a, d_scale, float(w) * a_str), False, False
            return tb_calc + float(w) * ta_calc, False, False
        else:
            if abs(w - 1.0) <= 1e-7:
                return ta_calc, True, False
            if abs(w) <= 1e-7:
                return tb_calc, False, True
            return torch.lerp(tb_calc, ta_calc, float(w)), False, False

    elif op == "add":
        if abs(w) <= 1e-7:
            return ta_calc, True, False
        if not is_a_lora and is_b_lora and dora_b is not None:
            d_scale, b_str = dora_b
            unscaled_b = tb_calc / b_str if abs(b_str) > 1e-7 else tb_calc
            return apply_dora_to_base_weight(ta_calc, unscaled_b, d_scale, float(w) * b_str), False, False
        return ta_calc + float(w) * tb_calc, False, False

    elif op == "sub":
        if abs(w) <= 1e-7:
            return ta_calc, True, False
        if not is_a_lora and is_b_lora and dora_b is not None:
            d_scale, b_str = dora_b
            unscaled_b = tb_calc / b_str if abs(b_str) > 1e-7 else tb_calc
            return apply_dora_to_base_weight(ta_calc, unscaled_b, d_scale, -float(w) * b_str), False, False
        return ta_calc - float(w) * tb_calc, False, False

    elif op == "add_diff":
        if abs(w) <= 1e-7:
            return ta_calc, True, False
        if has_valid_c:
            return ta_calc + float(w) * (tb_calc - tc_calc), False, False
        return ta_calc + float(w) * tb_calc, False, False

    elif op in ("cosine_a", "cosine_b"):
        t_b = 1.0 - float(w)
        if abs(t_b) <= 1e-7:
            return ta_calc, True, False
        if has_valid_c:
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
            return ta_calc, True, False
        return torch.lerp(ta_calc, b_eff, k_blend), False, False

    return ta_calc, True, False


class AnimaModelMerger:
    _allocated_patchers = []
    _allocated_schemas = []
    _last_merge_sig = None
    _last_merge_result = None
    _source_stats_cache = {}
    _cache_lock = threading.Lock()

    @classmethod
    def _evict_previous_allocations(cls, active_input_mps):
        active_ids = {id(mp) for mp in active_input_mps if mp is not None}
        cls._allocated_patchers = [ref for ref in cls._allocated_patchers if ref() is not None]
        cls._allocated_schemas = [ref for ref in cls._allocated_schemas if ref() is not None]
        for ref in cls._allocated_patchers:
            mp = ref()
            if mp is not None and id(mp) not in active_ids:
                if hasattr(mp, "patches") and isinstance(mp.patches, dict):
                    mp.patches.clear()
                if hasattr(mp, "_precomputed_sd"):
                    mp._precomputed_sd = None
                if hasattr(mp, "_cached_fp32_sd"):
                    mp._cached_fp32_sd = None
        cls._allocated_patchers.clear()

        for ref in cls._allocated_schemas:
            sch = ref()
            if sch is not None:
                if hasattr(sch, "_kitten_bundled_models"):
                    sch._kitten_bundled_models.clear()
                if hasattr(sch, "_kitten_stage_recipes"):
                    sch._kitten_stage_recipes.clear()
                if hasattr(sch, "_kitten_passthrough_models"):
                    sch._kitten_passthrough_models.clear()
                if hasattr(sch, "_kitten_precomputed_stats"):
                    sch._kitten_precomputed_stats.clear()
                if hasattr(sch, "_kitten_precomputed_pair_diffs"):
                    sch._kitten_precomputed_pair_diffs.clear()
        cls._allocated_schemas.clear()

    @classmethod
    def INPUT_TYPES(cls):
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
            "optional": DynamicModelInputs({
                "model_1": ("MODEL",),
            }),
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
        target_tier="match_model_1",
        downscale_absorb="auto",
        upscale_fill_mode="skip_inserted",
        neighbor_ratio=0.5,
        precision="fp32",
        recipe_json="",
        **kwargs,
    ):
        functional_stages = []
        connected_stages = []
        if recipe_json and recipe_json.strip():
            try:
                parsed = json.loads(recipe_json)
                if isinstance(parsed, dict):
                    connected_stages = sorted(parsed.get("connectedStageIds") or [])
                    for s in parsed.get("stages") or []:
                        functional_stages.append({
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
                        })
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

    def _determine_target_tier(self, target_tier_mode, tiers_by_id, m_ids):
        if target_tier_mode == "force_28_blocks (2B)":
            return 28
        if target_tier_mode == "force_40_blocks (2.9B)":
            return 40
        if target_tier_mode == "match_model_2" and "m2" in tiers_by_id:
            t = tiers_by_id["m2"]
            return 40 if t == 52 else (t or 40)

        first_id = "m1" if "m1" in tiers_by_id else m_ids[0]
        t = tiers_by_id.get(first_id, 40)
        return 40 if (t is None or t >= 40) else 28

    def _find_downstream_wired_stages(self, prompt, unique_id, json_model_output_count, stage_ids_in_order, recipe_connected_stages):
        needed = set(recipe_connected_stages or [])
        if not prompt or not unique_id:
            return needed

        my_id = str(unique_id)
        inspector_node_ids = set()

        for node_id, node_info in prompt.items():
            if not isinstance(node_info, dict):
                continue
            inputs = node_info.get("inputs") or {}
            is_inspector = node_info.get("class_type") == "ModelMergeInspector"

            for inp_name, link_val in inputs.items():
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
            for node_id, node_info in prompt.items():
                if not isinstance(node_info, dict):
                    continue
                inputs = node_info.get("inputs") or {}
                for inp_name, link_val in inputs.items():
                    if not (isinstance(link_val, list) and len(link_val) == 2):
                        continue
                    orig_id, orig_slot = str(link_val[0]), int(link_val[1])
                    if orig_id in inspector_node_ids and orig_slot > json_model_output_count:
                        st_idx = orig_slot - 1 - json_model_output_count
                        if 0 <= st_idx < len(stage_ids_in_order):
                            needed.add(stage_ids_in_order[st_idx])

        return needed

    def _find_downstream_wired_passthrough_models(self, prompt, unique_id, json_model_output_count, m_ids):
        if not prompt or not unique_id:
            return set(m_ids)

        my_id = str(unique_id)
        wired_m = set()
        inspector_node_ids = set()

        for node_id, node_info in prompt.items():
            if not isinstance(node_info, dict):
                continue
            inputs = node_info.get("inputs") or {}
            is_inspector = node_info.get("class_type") == "ModelMergeInspector"
            for inp_name, link_val in inputs.items():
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
            for node_id, node_info in prompt.items():
                if not isinstance(node_info, dict):
                    continue
                inputs = node_info.get("inputs") or {}
                for inp_name, link_val in inputs.items():
                    if not (isinstance(link_val, list) and len(link_val) == 2):
                        continue
                    orig_id, orig_slot = str(link_val[0]), int(link_val[1])
                    if orig_id in inspector_node_ids and 1 <= orig_slot <= json_model_output_count:
                        m_id = f"m{orig_slot}"
                        if m_id in m_ids:
                            wired_m.add(m_id)

        return wired_m

    def _build_model_patcher_from_sd(
        self,
        target_sd,
        template_mp,
        merged_flag=False,
        stage_id=None,
        source_id=None,
        display_name=None,
        lora_entries=None,
        lora_strength=1.0,
        dora_scales_passthrough=None,
        dora_scales_merged=None,
    ):
        if template_mp is None or getattr(template_mp, "_kitten_is_lora", False):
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
            AnimaModelMerger._allocated_patchers.append(weakref.ref(lora_out))
            return lora_out

        mp = template_mp.clone()
        mp._kitten_merged = merged_flag
        if stage_id is not None:
            mp._kitten_stage_id = stage_id
        if source_id is not None:
            mp._kitten_source_id = source_id
        if display_name is not None:
            mp._kitten_display_name = display_name

        template_base_sd = mp.model.state_dict()
        patches_to_set = {}

        for k, final_t in target_sd.items():
            if k not in template_base_sd:
                continue
            orig_base_t = template_base_sd[k]
            if orig_base_t.shape != final_t.shape:
                continue
            mp.patches.pop(k, None)
            target_dt = final_t.dtype if merged_flag else orig_base_t.dtype
            if final_t is orig_base_t and orig_base_t.dtype == target_dt:
                continue
            final_cpu = (
                final_t
                if (final_t.device.type == "cpu" and final_t.dtype == target_dt)
                else final_t.to(device="cpu", dtype=target_dt).contiguous()
            )
            patches_to_set[k] = ("diff", (final_cpu,))

        if patches_to_set:
            mp.add_patches(patches_to_set, strength_patch=1.0, strength_model=0.0)

        AnimaModelMerger._allocated_patchers.append(weakref.ref(mp))
        return mp

    def merge_models(
        self,
        target_tier="match_model_1",
        downscale_absorb="auto",
        upscale_fill_mode="skip_inserted",
        neighbor_ratio=0.5,
        precision="fp32",
        recipe_json="",
        prompt=None,
        unique_id=None,
        **kwargs,
    ):
        models_dict = {}
        model_names_by_id = {}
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

        t_start_total = time.perf_counter()
        timings = {}

        m_ids = list(models_dict.keys())
        device = comfy.model_management.get_torch_device()
        calc_dtype = {
            "fp64": torch.float64,
            "fp32": torch.float32,
            "bf16": torch.bfloat16,
        }.get(precision, torch.float32)

        stages = []
        json_model_output_count = highest_connected_idx
        recipe_connected_stages = []
        if recipe_json and recipe_json.strip():
            try:
                parsed = json.loads(recipe_json)
                if isinstance(parsed, dict):
                    if isinstance(parsed.get("stages"), list):
                        if len(parsed["stages"]) > 64:
                            raise ValueError(f"Recipe has {len(parsed['stages'])} stages; maximum 64 supported.")
                        stages = parsed["stages"]
                    if isinstance(parsed.get("modelOutputCount"), int) and parsed["modelOutputCount"] >= 1:
                        json_model_output_count = max(highest_connected_idx, parsed["modelOutputCount"])
                    if isinstance(parsed.get("connectedStageIds"), list):
                        recipe_connected_stages = parsed["connectedStageIds"]
            except json.JSONDecodeError:
                stages = []

        if not stages:
            prev_src = m_ids[0]
            if len(m_ids) == 1:
                stages.append({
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
                })
            else:
                for idx, next_m in enumerate(m_ids[1:], start=1):
                    s_id = f"s{idx}"
                    stages.append({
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
                    })
                    prev_src = s_id

        stage_ids_in_order = []
        stage_meta_by_id = {}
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
            for _, node_info in prompt.items():
                if not isinstance(node_info, dict) or node_info.get("class_type") != "ModelMergeInspector":
                    continue
                for _, link_val in (node_info.get("inputs") or {}).items():
                    if isinstance(link_val, list) and len(link_val) == 2:
                        if str(link_val[0]) == my_id_str and int(link_val[1]) == 0:
                            has_downstream_inspector = True
                            break

        merge_sig = (
            tuple((m, get_model_signature(models_dict[m])) for m in sorted(models_dict.keys())),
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
            if AnimaModelMerger._last_merge_sig == merge_sig and AnimaModelMerger._last_merge_result is not None:
                return AnimaModelMerger._last_merge_result

        self._evict_previous_allocations(models_dict.values())
        gc.collect()
        comfy.model_management.soft_empty_cache()

        active_stage_ids = {
            s_id for s_id in stage_ids_in_order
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
            for dep in (meta["model_a_id"], meta["model_b_id"], meta["model_c_id"] if meta["has_model_c"] else None):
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
        raw_sds = {}
        raw_lora_entries = {}
        lora_strengths = {}
        tiers_by_id = {}
        source_is_lora = {}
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
                if getattr(mp, "_precomputed_sd", None) is not None:
                    raw_sds[m] = dict(mp._precomputed_sd)
                    tier, _ = detect_block_tier(raw_sds[m].keys())
                else:
                    raw_lora_entries[m] = dict(mp.lora_entries)
                    lora_strengths[m] = float(getattr(mp, "strength", 1.0))
                    tier, _ = detect_block_tier(raw_lora_entries[m].keys())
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
        template_m_id = None
        for m in non_lora_ids:
            if tiers_by_id.get(m) == resolved_tier:
                template_m_id = m
                break
        if template_m_id is None and non_lora_ids:
            template_m_id = non_lora_ids[0]
            resolved_tier = tiers_by_id[template_m_id] if tiers_by_id.get(template_m_id) in (28, 40) else 40
        if template_m_id is None:
            template_m_id = active_m_list[0]

        template_mp = models_dict[template_m_id]

        aligned_sds = {}
        aligned_lora_entries = {}
        skipped_blocks_by_source = {}
        scaled_models_converted = set()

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
            else:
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
                skipped_blocks_by_source[m] = skipped_set

        del raw_sds
        del raw_lora_entries
        timings["Tier Scale"] = time.perf_counter() - t_phase
        pbar.update_absolute(20, 100)

        clean_to_ref_key = {}
        ref_keys_src = (
            aligned_sds[template_m_id].keys()
            if template_m_id in aligned_sds
            else aligned_lora_entries.get(template_m_id, {}).keys()
        )
        for k in ref_keys_src:
            clean_to_ref_key[strip_diffusion_prefix(k)] = k
        for m in active_m_list:
            if m in aligned_sds:
                for k in aligned_sds[m].keys():
                    ck = strip_diffusion_prefix(k)
                    if ck not in clean_to_ref_key:
                        clean_to_ref_key[ck] = f"diffusion_model.{ck}"
                if active_stage_ids or m in scaled_models_converted:
                    aligned_sds[m] = align_sd_keys_to_reference(aligned_sds[m], clean_to_ref_key)
            elif m in aligned_lora_entries:
                for k in aligned_lora_entries[m].keys():
                    ck = strip_diffusion_prefix(k)
                    if ck not in clean_to_ref_key:
                        clean_to_ref_key[ck] = f"diffusion_model.{ck}"
                aligned_lora_entries[m] = align_sd_keys_to_reference(aligned_lora_entries[m], clean_to_ref_key)

        dora_pt_by_source = {}
        dora_mg_by_source = {}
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
                            pt_wrapped, orig_t, resolved_tier, upscale_fill_mode=upscale_fill_mode, ratio=neighbor_ratio
                        )
                        pt_raw = {k: v["dora_scale"] for k, v in pt_conv.items()}
                    if mg_raw:
                        mg_wrapped = {k: {"dora_scale": v} for k, v in mg_raw.items()}
                        mg_conv, _ = convert_lora_entries_to_tier(
                            mg_wrapped, orig_t, resolved_tier, upscale_fill_mode=upscale_fill_mode, ratio=neighbor_ratio
                        )
                        mg_raw = {k: v["dora_scale"] for k, v in mg_conv.items()}
                dora_pt_by_source[m] = align_sd_keys_to_reference(pt_raw, clean_to_ref_key)
                dora_mg_by_source[m] = align_sd_keys_to_reference(mg_raw, clean_to_ref_key)

        union_target_keys = set()
        for m in active_m_list:
            if m in aligned_sds:
                union_target_keys |= set(aligned_sds[m].keys())
            elif m in aligned_lora_entries:
                union_target_keys |= set(aligned_lora_entries[m].keys())
        all_target_keys = sorted(union_target_keys, key=natural_sort_key)
        clean_leaf_keys = [strip_diffusion_prefix(k) for k in all_target_keys]

        sources_sd = dict(aligned_sds)
        sources_lineage = {}
        if active_stage_ids:
            for m in active_m_list:
                k_iter = aligned_sds[m].keys() if m in aligned_sds else aligned_lora_entries.get(m, {}).keys()
                sources_lineage[m] = {k: {m: 1.0} for k in k_iter}
        direct_stage_lineage = {}

        stage_summaries = []
        stage_summaries_by_id = {}
        stage_zero_fixes = {}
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
        prepared_stages = []
        stages_needing_deferred_zero_fix = set()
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

            runtime_zero_ov = None
            if st.get("fix_zeros", False):
                fz_idx += 1
                sd_like_a = aligned_sds.get(model_a_id) or aligned_lora_entries.get(model_a_id)
                sd_like_b = aligned_sds.get(model_b_id) or aligned_lora_entries.get(model_b_id)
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
                        device=device,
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
            total_ov_count = len(set(ov_map.keys()) | set(op_ov_map.keys()) | set((runtime_zero_ov or {}).keys()))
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
                summary_str = f"{s_id} = ({w_disp})*{model_a_id} + (1-{w_disp})*{model_b_id}{ov_tag}{fz_tag}"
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

            prepared_stages.append({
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
            })

        timings["Fix Zeros Scan"] = time.perf_counter() - t_phase
        pbar.update_absolute(25, 100)

        precomputed_stats = {s_id: {} for s_id in enabled_in_order}
        for m in active_m_list:
            precomputed_stats[m] = {}
        precomputed_pair_diffs = {}

        stage_ids_needed_for_zero_fix = set()
        for ps in prepared_stages:
            if ps["s_id"] in stages_needing_deferred_zero_fix:
                if ps["model_a_id"] not in aligned_sds and ps["model_a_id"] not in aligned_lora_entries:
                    stage_ids_needed_for_zero_fix.add(ps["model_a_id"])
                if ps["model_b_id"] not in aligned_sds and ps["model_b_id"] not in aligned_lora_entries:
                    stage_ids_needed_for_zero_fix.add(ps["model_b_id"])

        keep_aligned_sd_m_ids = {
            m for m in active_m_list
            if m in scaled_models_converted and m in wired_passthrough_m_ids
        }

        block_groups = []
        current_group_label = None
        current_group_keys = []
        max_blk_idx = max(0, (resolved_tier or 40) - 1)

        for k in (all_target_keys if prepared_stages else ()):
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
                if current_group_keys:
                    block_groups.append((current_group_label, current_group_keys))
                current_group_label = lbl
                current_group_keys = [k]
            else:
                current_group_keys.append(k)
        if current_group_keys:
            block_groups.append((current_group_label, current_group_keys))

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
                _, b_idx, _ = parse_key_for_block(k)

                gpu_calc_tensors = {}
                cpu_exact_refs = {}
                for m in active_m_list:
                    if m in aligned_sds:
                        cpu_exact_refs[m] = (
                            aligned_sds[m].get(k)
                            if m in keep_aligned_sd_m_ids
                            else aligned_sds[m].pop(k, None)
                        )

                def get_calc_tensor(src_id):
                    if src_id in gpu_calc_tensors:
                        return gpu_calc_tensors[src_id]
                    if src_id in aligned_lora_entries:
                        entry = aligned_lora_entries[src_id].get(k)
                        if entry is not None:
                            gt = materialize_single_lora_entry(
                                entry,
                                lora_strengths.get(src_id, 1.0),
                                dtype=calc_dtype,
                                device=device,
                            )
                            gpu_calc_tensors[src_id] = gt
                            return gt
                    cpu_t = cpu_exact_refs.get(src_id)
                    if cpu_t is None and src_id in sources_sd:
                        cpu_t = sources_sd[src_id].get(k)
                    if cpu_t is None:
                        return None
                    gt = cpu_t.to(device=device, dtype=calc_dtype)
                    gpu_calc_tensors[src_id] = gt
                    return gt

                def get_dora_info(src_id):
                    d_scale = dora_mg_by_source.get(src_id, {}).get(k)
                    if d_scale is None:
                        d_scale = dora_pt_by_source.get(src_id, {}).get(k)
                    if d_scale is None:
                        return None
                    if src_id in aligned_lora_entries:
                        entry = aligned_lora_entries[src_id].get(k)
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
                                        precomputed_stats[src_m][k] = inspect_tensor_stats(gt_src, device=device)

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
                    runtime_zero_ov = ps["runtime_zero_ov"]
                    should_store_cpu = s_id in materialized_stage_ids
                    need_stage_norm = has_downstream_inspector or (s_id in stage_ids_needed_for_zero_fix)

                    if s_id in stages_needing_deferred_zero_fix:
                        a_stat = precomputed_stats.get(model_a_id, {}).get(k)
                        if a_stat is None:
                            ck_a = source_cache_keys.get(model_a_id, model_a_id)
                            a_norm = stats_cache.get(ck_a, {}).get("key_norms", {}).get(k, 0.0)
                        else:
                            a_norm = a_stat[0] or 0.0

                        b_stat = precomputed_stats.get(model_b_id, {}).get(k)
                        if b_stat is None:
                            ck_b = source_cache_keys.get(model_b_id, model_b_id)
                            b_norm = stats_cache.get(ck_b, {}).get("key_norms", {}).get(k, 0.0)
                        else:
                            b_norm = b_stat[0] or 0.0

                        a_zero = a_norm <= ZERO_FIX_TOLERANCE
                        b_zero = b_norm <= ZERO_FIX_TOLERANCE
                        if b_zero and not a_zero:
                            runtime_zero_ov = {clean_k: 1.0}
                            stage_zero_fixes.setdefault(s_id, {})[clean_k] = 1.0
                        elif a_zero and not b_zero:
                            runtime_zero_ov = {clean_k: 0.0}
                            stage_zero_fixes.setdefault(s_id, {})[clean_k] = 0.0
                        else:
                            runtime_zero_ov = None
                        ps["runtime_zero_ov"] = runtime_zero_ov

                    if ps.get("out_stage_is_lora"):
                        pt_s, mg_s = eval_dora_scale_for_stage(
                            ps, k, clean_k, b_idx, dora_pt_by_source, dora_mg_by_source, skipped_blocks_by_source
                        )
                        if pt_s is not None:
                            dora_pt_by_source[s_id][k] = pt_s
                        if mg_s is not None:
                            dora_mg_by_source[s_id][k] = mg_s

                    lin_a = sources_lineage[model_a_id].get(k, {})
                    lin_b = sources_lineage[model_b_id].get(k, {})
                    lin_c = sources_lineage[model_c_id].get(k, {}) if has_model_c else None

                    w, op, has_w_override, has_op_override = resolve_weight_and_op_for_key(
                        clean_k, st, runtime_overrides=runtime_zero_ov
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
                            if need_stage_norm:
                                if model_a_id in precomputed_stats and k in precomputed_stats[model_a_id]:
                                    precomputed_stats[s_id][k] = precomputed_stats[model_a_id][k]
                                else:
                                    precomputed_stats[s_id][k] = inspect_tensor_stats(ref_a, device=device)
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
                            if need_stage_norm:
                                if model_b_id in precomputed_stats and k in precomputed_stats[model_b_id]:
                                    precomputed_stats[s_id][k] = precomputed_stats[model_b_id][k]
                                else:
                                    precomputed_stats[s_id][k] = inspect_tensor_stats(ref_b, device=device)
                            if has_downstream_inspector:
                                precomputed_pair_diffs.setdefault((model_b_id, s_id), {})[k] = 0.0
                            continue

                    if ps.get("can_preserve_lowrank"):
                        a_entry = aligned_lora_entries.get(model_a_id, {}).get(k)
                        b_entry = aligned_lora_entries.get(model_b_id, {}).get(k)
                        a_has_dense = (
                            (model_a_id in gpu_calc_tensors)
                            or (cpu_exact_refs.get(model_a_id) is not None)
                            or (k in sources_sd.get(model_a_id, {}))
                        )
                        b_has_dense = (
                            (model_b_id in gpu_calc_tensors)
                            or (cpu_exact_refs.get(model_b_id) is not None)
                            or (k in sources_sd.get(model_b_id, {}))
                        )
                        a_zero = (a_entry is None) and (not a_has_dense)
                        b_zero = (b_entry is None) and (not b_has_dense)

                        lowrank_target = None
                        is_known_zero = False

                        if model_a_id == model_b_id and (not has_model_c or model_c_id == model_a_id):
                            if a_zero:
                                is_known_zero = True
                            elif a_entry is not None:
                                if op == "ws":
                                    sf = 1.0
                                elif op == "add":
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
                                    elif a_entry is not None:
                                        lowrank_target = (model_a_id, a_entry, 1.0, lin_a)
                                elif abs(w) <= 1e-7:
                                    if b_zero:
                                        is_known_zero = True
                                    elif b_entry is not None:
                                        lowrank_target = (model_b_id, b_entry, 1.0, lin_b)
                                elif b_zero and a_entry is not None:
                                    lowrank_target = (model_a_id, a_entry, float(w), lin_a)
                                elif a_zero and b_entry is not None:
                                    lowrank_target = (model_b_id, b_entry, 1.0 - float(w), lin_b)
                            elif op in ("add", "sub"):
                                sign = 1.0 if op == "add" else -1.0
                                if abs(w) <= 1e-7 or b_zero:
                                    if a_zero:
                                        is_known_zero = True
                                    elif a_entry is not None:
                                        lowrank_target = (model_a_id, a_entry, 1.0, lin_a)
                                elif a_zero and b_entry is not None:
                                    lowrank_target = (model_b_id, b_entry, sign * float(w), lin_b)
                            elif op in ("cosine_a", "cosine_b") and abs(1.0 - float(w)) <= 1e-7:
                                if a_zero:
                                    is_known_zero = True
                                elif a_entry is not None:
                                    lowrank_target = (model_a_id, a_entry, 1.0, lin_a)

                        if is_known_zero:
                            dora_pt_by_source[s_id].pop(k, None)
                            dora_mg_by_source[s_id].pop(k, None)
                            if need_stage_norm:
                                precomputed_stats[s_id][k] = (0.0, False)
                            continue

                        if lowrank_target is not None:
                            src_id, src_entry, scale_factor, src_lin = lowrank_target
                            base_str = float(lora_strengths.get(src_id, 1.0))
                            new_scale = float(src_entry.get("scale", 1.0)) * base_str * float(scale_factor)
                            if abs(new_scale) > 1e-7:
                                new_entry = dict(src_entry)
                                new_entry["scale"] = new_scale
                                aligned_lora_entries[s_id][k] = new_entry
                                sources_lineage[s_id][k] = combine_lineage_dicts([(float(scale_factor), src_lin)])
                                direct_stage_lineage[s_id][k] = {src_id: round(float(scale_factor), 6)}
                                if src_id == model_a_id and model_a_id != model_b_id:
                                    pt_a = dora_pt_by_source.get(model_a_id, {}).get(k)
                                    mg_a = dora_mg_by_source.get(model_a_id, {}).get(k)
                                    if pt_a is not None:
                                        dora_pt_by_source[s_id][k] = pt_a
                                    else:
                                        dora_pt_by_source[s_id].pop(k, None)
                                    if mg_a is not None:
                                        dora_mg_by_source[s_id][k] = mg_a
                                    else:
                                        dora_mg_by_source[s_id].pop(k, None)
                                elif src_id == model_b_id and model_a_id != model_b_id:
                                    pt_b = dora_pt_by_source.get(model_b_id, {}).get(k)
                                    mg_b = dora_mg_by_source.get(model_b_id, {}).get(k)
                                    if pt_b is not None:
                                        dora_pt_by_source[s_id][k] = pt_b
                                    else:
                                        dora_pt_by_source[s_id].pop(k, None)
                                    if mg_b is not None:
                                        dora_mg_by_source[s_id][k] = mg_b
                                    else:
                                        dora_mg_by_source[s_id].pop(k, None)

                                if need_stage_norm:
                                    if src_id in precomputed_stats and k in precomputed_stats[src_id]:
                                        sw, snan = precomputed_stats[src_id][k]
                                        precomputed_stats[s_id][k] = (
                                            (sw * abs(float(scale_factor))) if sw is not None else 0.0,
                                            snan,
                                        )
                                    else:
                                        gt_src = get_calc_tensor(src_id)
                                        sw, snan = (
                                            inspect_tensor_stats(gt_src, device=device)
                                            if gt_src is not None
                                            else (0.0, False)
                                        )
                                        precomputed_stats[s_id][k] = (sw * abs(float(scale_factor)), snan)
                                if has_downstream_inspector:
                                    if abs(float(scale_factor) - 1.0) <= 1e-7:
                                        precomputed_pair_diffs.setdefault((src_id, s_id), {})[k] = 0.0
                                    else:
                                        gt_src = get_calc_tensor(src_id)
                                        if gt_src is not None:
                                            precomputed_pair_diffs.setdefault((src_id, s_id), {})[k] = (
                                                inspect_tensor_diff(
                                                    gt_src, gt_src * float(scale_factor), device=device
                                                )
                                            )
                            else:
                                dora_pt_by_source[s_id].pop(k, None)
                                dora_mg_by_source[s_id].pop(k, None)
                                if need_stage_norm:
                                    precomputed_stats[s_id][k] = (0.0, False)
                                if has_downstream_inspector:
                                    gt_src = get_calc_tensor(src_id)
                                    if gt_src is not None:
                                        precomputed_pair_diffs.setdefault((src_id, s_id), {})[k] = (
                                            inspect_tensor_diff(gt_src, torch.zeros_like(gt_src), device=device)
                                        )
                            continue

                    merged_gpu, is_exact_a, is_exact_b = eval_single_key_stage_recipe(
                        ps,
                        k,
                        clean_k,
                        b_idx,
                        get_calc_tensor,
                        skipped_blocks_by_source,
                        get_dora_info_fn=get_dora_info,
                    )
                    if merged_gpu is None:
                        continue

                    if merged_gpu.is_floating_point() and not torch.isfinite(merged_gpu).all():
                        print(f"[KittenMerger] WARNING: Non-finite tensor at stage {s_id}, key {k} — clamping")
                        merged_gpu = torch.nan_to_num(merged_gpu, nan=0.0, posinf=1e6, neginf=-1e6)

                    gpu_calc_tensors[s_id] = merged_gpu
                    store_dtype = calc_dtype

                    if need_stage_norm:
                        precomputed_stats[s_id][k] = inspect_tensor_stats(merged_gpu, device=device)

                    if has_downstream_inspector:
                     out_is_lora = ps.get("out_stage_is_lora", False)
                     ta_g = gpu_calc_tensors.get(model_a_id)
                     if ta_g is not None and ta_g.shape == merged_gpu.shape and (not is_a_lora or out_is_lora):
                         precomputed_pair_diffs.setdefault((model_a_id, s_id), {})[k] = (
                             0.0 if is_exact_a else inspect_tensor_diff(ta_g, merged_gpu, device=device)
                         )
                     tb_g = gpu_calc_tensors.get(model_b_id)
                     if tb_g is not None and tb_g.shape == merged_gpu.shape and (not is_b_lora or out_is_lora):
                         precomputed_pair_diffs.setdefault((model_b_id, s_id), {})[k] = (
                             0.0 if is_exact_b else inspect_tensor_diff(tb_g, merged_gpu, device=device)
                         )
                     if has_model_c and (not is_c_lora or out_is_lora):
                         tc_g = gpu_calc_tensors.get(model_c_id)
                         if tc_g is not None and tc_g.shape == merged_gpu.shape:
                             precomputed_pair_diffs.setdefault((model_c_id, s_id), {})[k] = inspect_tensor_diff(
                                 tc_g, merged_gpu, device=device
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
                        direct_stage_lineage[s_id][k] = combine_lineage_dicts([(1.0, dir_a), (w, dir_b)])
                    elif op == "sub":
                        sources_lineage[s_id][k] = combine_lineage_dicts([(1.0, lin_a), (-w, lin_b)])
                        direct_stage_lineage[s_id][k] = combine_lineage_dicts([(1.0, dir_a), (-w, dir_b)])
                    elif op == "add_diff":
                        if lin_c is not None:
                            sources_lineage[s_id][k] = combine_lineage_dicts([(1.0, lin_a), (w, lin_b), (-w, lin_c)])
                            direct_stage_lineage[s_id][k] = combine_lineage_dicts([(1.0, dir_a), (w, dir_b), (-w, dir_c)])
                        else:
                            sources_lineage[s_id][k] = combine_lineage_dicts([(1.0, lin_a), (w, lin_b)])
                            direct_stage_lineage[s_id][k] = combine_lineage_dicts([(1.0, dir_a), (w, dir_b)])
                    elif op in ("cosine_a", "cosine_b"):
                        sources_lineage[s_id][k] = combine_lineage_dicts([(w, lin_a), (1.0 - w, lin_b)])
                        direct_stage_lineage[s_id][k] = combine_lineage_dicts([(w, dir_a), (1.0 - w, dir_b)])

                gpu_calc_tensors.clear()
                cpu_exact_refs.clear()

                if processed_keys % 256 == 0:
                    gc.collect()
                    comfy.model_management.soft_empty_cache()

        timings[f"Merge ({len(prepared_stages)} st)"] = time.perf_counter() - t_phase
        t_phase = time.perf_counter()
        send_kitten_progress(unique_id, "Step 4/4: Building Outputs", "Wrapping ModelPatchers", 1, 1)
        pbar.update_absolute(92, 100)

        passthrough_mps = {}
        for i in range(1, json_model_output_count + 1):
            m_id = f"m{i}"
            if m_id not in models_dict:
                passthrough_mps[m_id] = None
            elif m_id in aligned_lora_entries:
                passthrough_mps[m_id] = self._build_model_patcher_from_sd(
                    None,
                    None,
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
                cloned._kitten_display_name = getattr(models_dict[m_id], "_kitten_display_name", None)
                passthrough_mps[m_id] = cloned
            elif source_is_lora[m_id]:
                passthrough_mps[m_id] = self._build_model_patcher_from_sd(
                    aligned_sds[m_id],
                    None,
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
                    merged_flag=False,
                    source_id=m_id,
                    display_name=getattr(models_dict[m_id], "_kitten_display_name", None),
                )

        stage_custom_names = {
            s_id: (stage_meta_by_id[s_id]["st"].get("name") or "").strip()
            for s_id in stage_ids_in_order
        }
        stage_mps = {}
        virtual_stage_mps = {}
        for s_id in stage_ids_in_order:
            disp_name = stage_custom_names.get(s_id) or s_id
            stage_sd = sources_sd.pop(s_id, {})
            if s_id not in active_stage_ids:
                stage_mps[s_id] = None
                virtual_stage_mps[s_id] = None
            elif s_id in materialized_stage_ids and (stage_sd or s_id in aligned_lora_entries):
                stage_template = None if source_is_lora.get(s_id, False) else template_mp
                mp_out = self._build_model_patcher_from_sd(
                    stage_sd,
                    stage_template,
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
                    is_lora=source_is_lora.get(s_id, False),
                )
            del stage_sd

        sources_sd.clear()
        aligned_sds.clear()
        aligned_lora_entries.clear()
        gc.collect()
        comfy.model_management.soft_empty_cache()

        palette = []
        palette_map = {}
        stage_key_maps = {}
        stage_direct_maps = {}

        for s_id in enabled_in_order:
            s_kmap = {}
            for k, lin_dict in sources_lineage.get(s_id, {}).items():
                sig_str = json.dumps(lin_dict, sort_keys=True)
                if sig_str not in palette_map:
                    palette_map[sig_str] = len(palette)
                    palette.append(lin_dict)
                s_kmap[k] = palette_map[sig_str]
            stage_key_maps[s_id] = s_kmap

            d_kmap = {}
            for k, d_dict in direct_stage_lineage.get(s_id, {}).items():
                d_sig_str = json.dumps(d_dict, sort_keys=True)
                if d_sig_str not in palette_map:
                    palette_map[d_sig_str] = len(palette)
                    palette.append(d_dict)
                d_kmap[k] = palette_map[d_sig_str]
            stage_direct_maps[s_id] = d_kmap

        inspector_m_ids = set()
        for s_id in enabled_in_order:
            meta = stage_meta_by_id[s_id]
            for dep in (meta["model_a_id"], meta["model_b_id"], meta["model_c_id"] if meta["has_model_c"] else None):
                if dep in models_dict:
                    inspector_m_ids.add(dep)
        if not inspector_m_ids:
            inspector_m_ids = set(m_ids)

        bundled_models = []
        for i in range(1, json_model_output_count + 1):
            m_id = f"m{i}"
            if m_id in inspector_m_ids and passthrough_mps.get(m_id) is not None:
                bundled_models.append((m_id, passthrough_mps[m_id]))
        for s_id in enabled_in_order:
            if virtual_stage_mps.get(s_id) is not None:
                bundled_models.append((s_id, virtual_stage_mps[s_id]))

        output_slot_order = [f"m{i}" for i in range(1, json_model_output_count + 1)] + list(stage_ids_in_order)
        all_passthrough_and_stages = dict(passthrough_mps)
        all_passthrough_and_stages.update(stage_mps)

        last_active_stage_id = enabled_in_order[-1] if enabled_in_order else None
        schema_payload = MergerSchemaPayload(
            json.dumps({
                "kitten_merge_schema": 1,
                "target_tier": resolved_tier,
                "stages_summary": " | ".join(stage_summaries) if stage_summaries else "passthrough",
                "stage_summaries_by_id": stage_summaries_by_id,
                "palette": palette,
                "key_map": stage_key_maps.get(last_active_stage_id, {}) if last_active_stage_id else {},
                "stage_key_maps": stage_key_maps,
                "stage_direct_maps": stage_direct_maps,
            }),
            bundled_models=bundled_models,
            stage_recipes=prepared_stages,
            is_lora_map=source_is_lora,
            output_slot_order=output_slot_order,
            passthrough_models=all_passthrough_and_stages,
            precomputed_stats=precomputed_stats,
            precomputed_pair_diffs=precomputed_pair_diffs,
        )
        AnimaModelMerger._allocated_schemas.append(weakref.ref(schema_payload))

        ordered_model_outputs = []
        for i in range(1, json_model_output_count + 1):
            ordered_model_outputs.append(passthrough_mps.get(f"m{i}", None))
        for s_id in stage_ids_in_order:
            ordered_model_outputs.append(stage_mps.get(s_id, None))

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
            AnimaModelMerger._last_merge_sig = merge_sig
            AnimaModelMerger._last_merge_result = ret
        return ret
