import contextlib
import math
import re
from typing import Any

import comfy.lora
import torch

EPSILON = 1e-8
MAX_DYNAMIC_MODELS = 32

_FP8_DTYPES: tuple[torch.dtype, ...] = tuple(
    dt
    for name in ("float8_e4m3fn", "float8_e5m2", "float8_e4m3fnuz", "float8_e5m2fnuz")
    if (dt := getattr(torch, name, None)) is not None
)

MANIFEST_28_TO_40: dict[str, Any] = {
    "old_block_count": 28,
    "new_block_count": 40,
    "insertion_positions": [2, 5, 8, 11, 14, 17, 21, 24, 27, 30, 33, 36],
    "inserted_to_source": {
        "2": 1,
        "5": 3,
        "8": 5,
        "11": 7,
        "14": 9,
        "17": 11,
        "21": 14,
        "24": 16,
        "27": 18,
        "30": 20,
        "33": 22,
        "36": 24,
    },
}

MANIFEST_40_TO_52: dict[str, Any] = {
    "old_block_count": 40,
    "new_block_count": 52,
    "insertion_positions": [3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47],
    "inserted_to_source": {
        "3": 2,
        "7": 5,
        "11": 8,
        "15": 11,
        "19": 14,
        "23": 17,
        "27": 20,
        "31": 23,
        "35": 26,
        "39": 29,
        "43": 32,
        "47": 35,
    },
}

TIER_SPECS: dict[int, str] = {
    28: "Anima 2B (28 blocks)",
    40: "Anima 2.9B (40 blocks)",
    52: "Anima 3.8B Pro52 (52 blocks)",
}

ZERO_INIT_SUFFIXES: tuple[str, ...] = (
    "adaln_modulation_self_attn.2.weight",
    "adaln_modulation_cross_attn.2.weight",
    "adaln_modulation_mlp.2.weight",
    "self_attn.output_proj.weight",
    "cross_attn.output_proj.weight",
    "mlp.layer2.weight",
    "norm1_linear_2.weight",
    "norm2_linear_2.weight",
    "norm3_linear_2.weight",
    "attn1_to_out.weight",
    "attn2_to_out.weight",
    "ff_net_2.weight",
)

SUBSPACE_PROJECTION_TRIPLETS: tuple[tuple[str, str, str | None, str | None, str], ...] = (
    (
        ".self_attn.output_proj.weight",
        ".self_attn.v_proj.weight",
        ".self_attn.q_proj.weight",
        ".self_attn.k_proj.weight",
        "self_attn",
    ),
    (
        ".cross_attn.output_proj.weight",
        ".cross_attn.v_proj.weight",
        ".cross_attn.q_proj.weight",
        ".cross_attn.k_proj.weight",
        "cross_attn",
    ),
    (
        ".mlp.layer2.weight",
        ".mlp.layer1.weight",
        None,
        None,
        "mlp",
    ),
)


def send_kitten_progress(
    node_id: Any,
    phase: str,
    detail: str = "",
    current: int = 0,
    total: int = 100,
) -> None:
    if not node_id:
        return
    with contextlib.suppress(Exception):
        from server import PromptServer

        if getattr(PromptServer, "instance", None) is not None:
            PromptServer.instance.send_sync(
                "kitten_merger_progress",
                {
                    "node_id": str(node_id),
                    "phase": phase,
                    "detail": detail,
                    "current": int(current),
                    "total": int(max(1, total)),
                },
            )


class MergerSchemaPayload(str):
    """
    String subclass for merge_schema that behaves like a normal JSON string for any text node,
    while carrying bundled models, stage recipes, and precomputed stats to ModelMergeInspector.
    """

    _kitten_bundled_models: list[tuple[str, Any]]
    _kitten_stage_recipes: list[dict[str, Any]]
    _kitten_is_lora_map: dict[str, bool]
    _kitten_output_slot_order: list[str]
    _kitten_passthrough_models: dict[str, Any]
    _kitten_precomputed_stats: dict[str, dict[str, tuple[float | None, bool]]]
    _kitten_precomputed_pair_diffs: dict[tuple[str, str], dict[str, float]]
    _kitten_skipped_blocks_by_source: dict[str, set[int]]
    _kitten_dora_pt_by_source: dict[str, dict[str, torch.Tensor]]
    _kitten_dora_mg_by_source: dict[str, dict[str, torch.Tensor]]
    _kitten_lora_strengths: dict[str, float]
    _kitten_calc_dtype: torch.dtype | None

    def __new__(
        cls,
        content: str,
        bundled_models: list[tuple[str, Any]] | None = None,
        stage_recipes: list[dict[str, Any]] | None = None,
        is_lora_map: dict[str, bool] | None = None,
        output_slot_order: list[str] | None = None,
        passthrough_models: dict[str, Any] | None = None,
        precomputed_stats: dict[str, dict[str, tuple[float | None, bool]]] | None = None,
        precomputed_pair_diffs: dict[tuple[str, str], dict[str, float]] | None = None,
        skipped_blocks_by_source: dict[str, set[int]] | None = None,
        dora_pt_by_source: dict[str, dict[str, torch.Tensor]] | None = None,
        dora_mg_by_source: dict[str, dict[str, torch.Tensor]] | None = None,
        lora_strengths: dict[str, float] | None = None,
        calc_dtype: torch.dtype | None = None,
    ) -> "MergerSchemaPayload":
        obj = super().__new__(cls, content)
        obj._kitten_bundled_models = bundled_models or []
        obj._kitten_stage_recipes = stage_recipes or []
        obj._kitten_is_lora_map = is_lora_map or {}
        obj._kitten_output_slot_order = output_slot_order or []
        obj._kitten_passthrough_models = passthrough_models or {}
        obj._kitten_precomputed_stats = precomputed_stats or {}
        obj._kitten_precomputed_pair_diffs = precomputed_pair_diffs or {}
        obj._kitten_skipped_blocks_by_source = skipped_blocks_by_source or {}
        obj._kitten_dora_pt_by_source = dora_pt_by_source or {}
        obj._kitten_dora_mg_by_source = dora_mg_by_source or {}
        obj._kitten_lora_strengths = lora_strengths or {}
        obj._kitten_calc_dtype = calc_dtype
        return obj

    def __copy__(self) -> "MergerSchemaPayload":
        return self

    def __deepcopy__(self, memo: dict[int, Any]) -> "MergerSchemaPayload":
        memo[id(self)] = self
        return self


class DynamicModelInputs(dict):
    """Allows ComfyUI's validator to accept dynamically created model_1..model_N inputs."""

    def __contains__(self, key: object) -> bool:
        if super().__contains__(key):
            return True
        return isinstance(key, str) and bool(re.match(r"^model_\d+$", key))

    def __getitem__(self, key: str) -> Any:
        if super().__contains__(key):
            return super().__getitem__(key)
        if isinstance(key, str) and re.match(r"^model_\d+$", key):
            return ("MODEL",)
        raise KeyError(key)


class WildcardType(str):
    """Universal wildcard type '*' that matches any ComfyUI socket type."""

    def __ne__(self, other: object) -> bool:
        return False


ANY_TYPE = WildcardType("*")


class DynamicUniversalInputs(dict):
    """Allows ComfyUI's validator to accept dynamically created input_1..input_N universal inputs."""

    def __contains__(self, key: object) -> bool:
        if super().__contains__(key):
            return True
        return isinstance(key, str) and bool(re.match(r"^input_\d+$", key))

    def __getitem__(self, key: str) -> Any:
        if super().__contains__(key):
            return super().__getitem__(key)
        if isinstance(key, str) and re.match(r"^input_\d+$", key):
            return (ANY_TYPE,)
        raise KeyError(key)


def natural_sort_key(s: str) -> list[int | str]:
    return [int(text) if text.isdigit() else text.lower() for text in re.split(r"(\d+)", s)]


def strip_diffusion_prefix(key: str) -> str:
    for prefix in ("model.diffusion_model.", "diffusion_model.", "net."):
        if key.startswith(prefix):
            return key[len(prefix) :]
    return key


def parse_key_for_block(key: str) -> tuple[str | None, int | None, str | None]:
    if "llm_adapter" in key:
        return None, None, None
    match = re.search(r"^(.*(?:net|diffusion_model)\.blocks\.)(\d+)(\..*)$", key)
    if match:
        return match.group(1), int(match.group(2)), match.group(3)
    match = re.search(r"^(.*_blocks_)(\d+)(_.*)$", key)
    if match:
        return match.group(1), int(match.group(2)), match.group(3)
    match = re.search(r"^(.*?blocks\.)(block)?(\d+)(\..*)", key)
    if match:
        return match.group(1) + (match.group(2) or ""), int(match.group(3)), match.group(4)
    return None, None, None


def detect_block_tier(keys: Any) -> tuple[int | None, int]:
    max_block = -1
    for k in keys:
        _, b_idx, _ = parse_key_for_block(k)
        if b_idx is not None:
            max_block = max(max_block, b_idx)
    if max_block < 0:
        return None, -1
    if max_block <= 27:
        return 28, max_block
    if max_block <= 39:
        return 40, max_block
    if max_block <= 51:
        return 52, max_block
    return max_block + 1, max_block


def resolve_patched_tensor(
    model_patcher: Any,
    base_sd: dict[str, torch.Tensor],
    key: str,
    device: torch.device | str | None = None,
) -> torch.Tensor | None:
    if model_patcher is None:
        return None

    forced_dtype = getattr(model_patcher, "_kitten_forced_dtype", None)

    if getattr(model_patcher, "_kitten_is_lora", False) and hasattr(
        model_patcher, "materialize_key"
    ):
        target_dev = device if device is not None else "cpu"
        compute_dt = torch.float64 if forced_dtype == torch.float64 else torch.float32
        delta = model_patcher.materialize_key(key, dtype=compute_dt, device=target_dev)
        if (
            delta is not None
            and forced_dtype is not None
            and delta.is_floating_point()
            and delta.dtype != forced_dtype
        ):
            return delta.detach().to(dtype=forced_dtype)
        return delta

    if key not in base_sd:
        return None

    weight = base_sd[key]
    patches = getattr(model_patcher, "patches", {})
    if key not in patches:
        if forced_dtype is not None and weight.is_floating_point() and weight.dtype != forced_dtype:
            return weight.detach().to(dtype=forced_dtype)
        return weight

    patch_list = patches[key]
    if len(patch_list) == 1:
        p = patch_list[0]
        if (
            isinstance(p, tuple)
            and len(p) >= 3
            and p[0] == 1.0
            and p[2] == 0.0
            and (len(p) < 4 or p[3] is None)
            and (len(p) < 5 or p[4] is None)
            and isinstance(p[1], tuple)
            and len(p[1]) >= 2
            and p[1][0] == "diff"
            and isinstance(p[1][1], tuple | list)
            and len(p[1][1]) >= 1
        ):
            diff_t = p[1][1][0]
            if (
                forced_dtype is not None
                and diff_t.is_floating_point()
                and diff_t.dtype != forced_dtype
            ):
                return diff_t.detach().to(dtype=forced_dtype)
            return diff_t

    target_dev = device if device is not None else weight.device
    calc_dt = torch.float64 if forced_dtype == torch.float64 else torch.float32
    try:
        w_clone = weight.detach().to(device=target_dev, dtype=calc_dt).clone()
        if hasattr(comfy.lora, "calculate_weight"):
            patched = comfy.lora.calculate_weight(
                patch_list, w_clone, key, intermediate_dtype=calc_dt
            )
        elif hasattr(model_patcher, "calculate_weight"):
            patched = model_patcher.calculate_weight(patch_list, w_clone, key)
        else:
            patched = w_clone
        if forced_dtype is not None and patched.is_floating_point():
            patched = patched.to(dtype=forced_dtype)
        return patched
    except Exception as exc:
        print(f"[KittenMerger] WARNING: Failed to resolve patches for '{key}': {exc}")
        return weight


def materialize_patched_state_dict(
    model_patcher: Any,
    device: torch.device | str | None = None,
) -> dict[str, torch.Tensor]:
    """
    Returns a dict of resolved tensors (on CPU) for a ModelPatcher.
    Preserves forced or merged stage precision (e.g. fp32 / fp64) when present.
    """
    raw_base_sd = model_patcher.model.state_dict()
    base_sd = {
        k: v
        for k, v in raw_base_sd.items()
        if not strip_diffusion_prefix(k).startswith("model_sampling.")
    }
    patches = getattr(model_patcher, "patches", {})
    forced_dtype = getattr(model_patcher, "_kitten_forced_dtype", None)
    preserve_patch_dtype = bool(getattr(model_patcher, "_kitten_merged", False)) or (
        forced_dtype is not None
    )

    if not patches and forced_dtype is None:
        return base_sd

    out: dict[str, torch.Tensor] = {}
    for k, base_t in base_sd.items():
        if k not in patches:
            if (
                forced_dtype is not None
                and base_t.is_floating_point()
                and base_t.dtype != forced_dtype
            ):
                out[k] = base_t.detach().to(device="cpu", dtype=forced_dtype).contiguous()
            else:
                out[k] = base_t
        else:
            t = resolve_patched_tensor(model_patcher, base_sd, k, device=device)
            if t is not None:
                target_dt = forced_dtype or (t.dtype if preserve_patch_dtype else base_t.dtype)
                if t.device.type == "cpu" and t.dtype == target_dt:
                    out[k] = t
                else:
                    out[k] = t.detach().to(device="cpu", dtype=target_dt).contiguous()
    return out


def is_tensor_zero_fast(tensor: torch.Tensor | None, zero_tol: float = 1e-3) -> bool:
    """
    Fast CPU-first check for whether a tensor is effectively zero.
    Samples the first 64 elements before scanning the full tensor, and handles CPU FP8
    tensors in float32 chunks to avoid unsupported FP8 CPU kernels.
    """
    if tensor is None or not tensor.is_floating_point() or tensor.numel() == 0:
        return True

    flat = tensor.detach().reshape(-1)
    sample = flat[:64].float()
    if not bool(torch.isfinite(sample).all().item()):
        return False
    if float(sample.abs().max().item()) > zero_tol:
        return False

    if flat.numel() <= 64:
        return True

    if flat.dtype in _FP8_DTYPES and flat.device.type == "cpu":
        chunk_size = 4_194_304
        for start in range(64, flat.numel(), chunk_size):
            chunk = flat[start : start + chunk_size].float()
            if not bool(torch.isfinite(chunk).all().item()):
                return False
            if float(chunk.abs().max().item()) > zero_tol:
                return False
        return True

    full_max = float(flat.abs().max().item())
    if not math.isfinite(full_max):
        return False
    return full_max <= zero_tol


def inspect_tensor_stats(
    tensor: torch.Tensor | None,
    device: torch.device | str | None = None,
) -> tuple[float | None, bool]:
    if tensor is None:
        return None, False
    if not tensor.is_floating_point() or tensor.numel() == 0:
        return 0.0, False

    target_dev = device if device is not None else tensor.device
    t = tensor.detach().to(device=target_dev, dtype=torch.float32)
    norm = torch.linalg.norm(t).item()

    if not math.isfinite(norm):
        has_bad = not bool(torch.isfinite(t).all().item())
        if has_bad:
            return 0.0, True
        norm = torch.linalg.norm(t.double()).item()

    if norm < EPSILON * 10:
        return 0.0, False
    return (norm / (t.numel() ** 0.5)) * 100.0, False


def inspect_tensor_diff(
    t1: torch.Tensor | None,
    t2: torch.Tensor | None,
    device: torch.device | str | None = None,
) -> float:
    if t1 is None or t2 is None or t1.shape != t2.shape:
        return 0.0
    if not t1.is_floating_point() or t1.numel() == 0:
        return 0.0

    target_dev = device if device is not None else t1.device
    diff = t1.detach().to(device=target_dev, dtype=torch.float32) - t2.detach().to(
        device=target_dev, dtype=torch.float32
    )
    norm = torch.linalg.norm(diff).item()
    if not math.isfinite(norm) or norm < 1e-7:
        return 0.0
    return (norm / (diff.numel() ** 0.5)) * 100.0


def fmt_val(val: float | None, zero_tol: float = 1e-4) -> str:
    if val is None:
        return "MISSING"
    if abs(val) <= zero_tol:
        return "0"
    return f"{val:.3f}"


def get_model_signature(mp: Any) -> tuple[Any, ...] | None:
    if mp is None:
        return None
    forced_dt = str(getattr(mp, "_kitten_forced_dtype", None))
    is_lora = bool(getattr(mp, "_kitten_is_lora", False))
    lora_str = round(float(getattr(mp, "strength", 1.0)), 6) if is_lora else None
    instance_id = getattr(mp, "_kitten_instance_id", None)
    patches = getattr(mp, "patches", {})
    patch_sig = tuple(
        (
            k,
            len(v),
            tuple(
                (
                    p[0],
                    id(p[1][1][0])
                    if (
                        isinstance(p[1], tuple)
                        and len(p[1]) >= 2
                        and isinstance(p[1][1], tuple | list)
                        and len(p[1][1]) >= 1
                    )
                    else id(p[1]),
                )
                for p in v
                if isinstance(p, tuple) and len(p) >= 2
            ),
        )
        for k, v in sorted(patches.items())
    )
    return (
        id(getattr(mp, "model", mp)),
        instance_id,
        getattr(mp, "patches_uuid", None),
        forced_dt,
        is_lora,
        lora_str,
        hash(patch_sig),
    )


def build_source_to_target_map(manifest: dict[str, Any]) -> dict[int, int]:
    total_old = int(manifest["old_block_count"])
    total_new = int(manifest["new_block_count"])
    inserted_to_source = {int(k): int(v) for k, v in manifest.get("inserted_to_source", {}).items()}
    inserted_new_indices = set(manifest.get("insertion_positions", inserted_to_source))

    source_to_target: dict[int, int] = {}
    old_idx = 0
    for new_idx in range(total_new):
        if new_idx in inserted_new_indices:
            continue
        source_to_target[old_idx] = new_idx
        old_idx += 1
        if old_idx >= total_old:
            break
    return source_to_target


def compute_matrix_cosine(mat_a: torch.Tensor, mat_b: torch.Tensor) -> float:
    norm_a = torch.linalg.norm(mat_a).item()
    norm_b = torch.linalg.norm(mat_b).item()
    if norm_a < 1e-8 or norm_b < 1e-8:
        return 0.0
    cos = torch.sum(mat_a * mat_b).item() / (norm_a * norm_b)
    return max(0.0, min(1.0, cos))


def analyze_inserted_blocks(
    state_dict: dict[str, torch.Tensor],
    manifest: dict[str, Any],
    device: torch.device | str = "cpu",
) -> float:
    source_to_target = build_source_to_target_map(manifest)
    inserted_to_source = {int(k): int(v) for k, v in manifest.get("inserted_to_source", {}).items()}

    block_tensors: dict[int, dict[str, torch.Tensor]] = {}
    for k, v in state_dict.items():
        _, b_idx, suffix = parse_key_for_block(k)
        if b_idx is not None and suffix is not None and v.is_floating_point():
            block_tensors.setdefault(b_idx, {})[suffix] = v

    gate_ratios: list[float] = []
    drift_ratios: list[float] = []
    cos_sims: list[float] = []

    for ins_high_idx, src_low_idx in sorted(inserted_to_source.items()):
        parent_high_idx = source_to_target.get(src_low_idx)
        if ins_high_idx not in block_tensors or parent_high_idx not in block_tensors:
            continue

        ins_map = block_tensors[ins_high_idx]
        par_map = block_tensors[parent_high_idx]

        for suffix, ins_t in ins_map.items():
            if suffix not in par_map or ins_t.shape != par_map[suffix].shape:
                continue
            if "adaln_modulation" in suffix:
                continue

            ins_f = ins_t.detach().to(device=device, dtype=torch.float32)
            par_f = par_map[suffix].detach().to(device=device, dtype=torch.float32)
            par_norm = torch.linalg.norm(par_f).item()
            ins_norm = torch.linalg.norm(ins_f).item()
            if par_norm < 1e-8:
                continue

            is_zero_init = any(suffix.endswith(z) for z in ZERO_INIT_SUFFIXES)
            if is_zero_init:
                gate_ratios.append(ins_norm / par_norm)
            else:
                diff_norm = torch.linalg.norm(ins_f - par_f).item()
                drift_ratios.append(diff_norm / par_norm)
                if ins_norm > 1e-8:
                    cos = torch.sum(ins_f * par_f).item() / (par_norm * ins_norm)
                    cos_sims.append(max(0.0, cos))

    mean_gate = sum(gate_ratios) / len(gate_ratios) if gate_ratios else 0.0
    mean_drift = sum(drift_ratios) / len(drift_ratios) if drift_ratios else 0.0
    mean_cos = sum(cos_sims) / len(cos_sims) if cos_sims else 0.0

    if mean_gate < 0.02:
        return 0.0
    if mean_drift < 0.10 and mean_gate < 0.25:
        return round(min(0.18, mean_gate * 0.35), 3)
    return round(min(0.22, max(0.12, 0.25 * mean_cos)), 3)


def compute_subspace_aligned_block_deltas(
    ins_suffix_map: dict[str, torch.Tensor],
    nat_suffix_map: dict[str, torch.Tensor],
    weight: float,
    device: torch.device | str,
) -> dict[str, torch.Tensor]:
    if weight <= 0.0:
        return {}

    block_deltas: dict[str, torch.Tensor] = {}
    for out_sfx, in_sfx, q_sfx, k_sfx, subblock_type in SUBSPACE_PROJECTION_TRIPLETS:
        if out_sfx not in ins_suffix_map or out_sfx not in nat_suffix_map:
            continue
        if in_sfx not in ins_suffix_map or in_sfx not in nat_suffix_map:
            continue

        w_out_ins = ins_suffix_map[out_sfx].detach().to(device=device, dtype=torch.float32)
        w_out_nat = nat_suffix_map[out_sfx].detach().to(device=device, dtype=torch.float32)
        w_in_ins = ins_suffix_map[in_sfx].detach().to(device=device, dtype=torch.float32)
        w_in_nat = nat_suffix_map[in_sfx].detach().to(device=device, dtype=torch.float32)

        if w_out_ins.shape != w_out_nat.shape or w_in_ins.shape != w_in_nat.shape:
            continue

        ins_out_norm = torch.linalg.norm(w_out_ins).item()
        nat_out_norm = torch.linalg.norm(w_out_nat).item()
        ins_in_norm = torch.linalg.norm(w_in_ins).item()
        nat_in_norm = torch.linalg.norm(w_in_nat).item()
        if ins_out_norm < 1e-8 or nat_out_norm < 1e-8 or ins_in_norm < 1e-8 or nat_in_norm < 1e-8:
            continue

        try:
            if subblock_type in ("self_attn", "cross_attn"):
                q_align = 1.0
                k_align = 1.0
                if q_sfx and q_sfx in ins_suffix_map and q_sfx in nat_suffix_map:
                    q_align = compute_matrix_cosine(
                        ins_suffix_map[q_sfx].detach().to(device=device, dtype=torch.float32),
                        nat_suffix_map[q_sfx].detach().to(device=device, dtype=torch.float32),
                    )
                if k_sfx and k_sfx in ins_suffix_map and k_sfx in nat_suffix_map:
                    k_align = compute_matrix_cosine(
                        ins_suffix_map[k_sfx].detach().to(device=device, dtype=torch.float32),
                        nat_suffix_map[k_sfx].detach().to(device=device, dtype=torch.float32),
                    )

                qk_gate = math.sqrt(max(0.0, q_align * k_align))
                if subblock_type == "cross_attn":
                    qk_gate *= 0.50 * k_align

                if qk_gate < 0.03:
                    continue

                gram_nat = w_in_nat @ w_in_nat.T
                reg = max(1e-2 * (torch.trace(gram_nat).item() / max(1, gram_nat.shape[0])), 1e-6)
                gram_reg = gram_nat + reg * torch.eye(
                    gram_nat.shape[0], device=device, dtype=torch.float32
                )
                cross_cov = w_in_ins @ w_in_nat.T
                proj_basis = torch.linalg.solve(gram_reg, cross_cov.T).T
                projected_out = qk_gate * (w_out_ins @ proj_basis)
            else:
                in_ins_row_norm = torch.linalg.norm(w_in_ins, dim=1).clamp(min=1e-8)
                in_nat_row_norm = torch.linalg.norm(w_in_nat, dim=1).clamp(min=1e-8)
                row_cos = torch.sum(w_in_ins * w_in_nat, dim=1) / (
                    in_ins_row_norm * in_nat_row_norm
                )
                diag_gate = torch.clamp(row_cos, min=0.0) ** 2
                scale_ratio = (in_ins_row_norm / in_nat_row_norm).clamp(max=1.5)
                proj_diag = w_out_ins * (diag_gate * scale_ratio).unsqueeze(0)

                gram_in = w_in_nat.T @ w_in_nat
                reg_in = max(1e-2 * (torch.trace(gram_in).item() / max(1, gram_in.shape[0])), 1e-6)
                gram_in_reg = gram_in + reg_in * torch.eye(
                    gram_in.shape[0], device=device, dtype=torch.float32
                )
                circuit_ins = w_out_ins @ w_in_ins
                z_sol = torch.linalg.solve(gram_in_reg, circuit_ins.T)
                proj_woodbury = z_sol.T @ w_in_nat.T

                mean_diag_align = torch.mean(torch.clamp(row_cos, min=0.0)).item()
                projected_out = (mean_diag_align * proj_diag) + (
                    (1.0 - mean_diag_align) * proj_woodbury
                )
        except torch.linalg.LinAlgError:
            continue

        proj_norm = torch.linalg.norm(projected_out).item()
        if not math.isfinite(proj_norm) or proj_norm < 1e-8:
            continue

        if proj_norm > nat_out_norm:
            projected_out = projected_out * (nat_out_norm / proj_norm)

        nat_row_norm_sq = torch.sum(w_out_nat * w_out_nat, dim=1, keepdim=True).clamp(min=1e-12)
        dot_row = torch.sum(projected_out * w_out_nat, dim=1, keepdim=True)
        p_para = (dot_row / nat_row_norm_sq) * w_out_nat
        p_perp = projected_out - p_para

        effective_update = weight * (
            p_perp + 0.35 * torch.clamp(dot_row, min=0.0) / nat_row_norm_sq * w_out_nat
        )
        combined = w_out_nat + effective_update

        nat_row_norm = torch.sqrt(nat_row_norm_sq)
        max_allowed_row_norm = math.sqrt(1.0 + (weight**2)) * nat_row_norm
        comb_row_norm = torch.linalg.norm(combined, dim=1, keepdim=True).clamp(min=1e-8)
        clamp_scale = torch.clamp(max_allowed_row_norm / comb_row_norm, max=1.0)
        target_out = combined * clamp_scale

        block_deltas[out_sfx] = (target_out - w_out_nat).contiguous().cpu()

    return block_deltas


def downscale_dict_single_stage(
    state_dict: dict[str, torch.Tensor],
    manifest: dict[str, Any],
    absorb_arg: str | float,
    ratio: float,
    device: torch.device | str,
) -> dict[str, torch.Tensor]:
    low_count = int(manifest["old_block_count"])
    source_to_target = build_source_to_target_map(manifest)
    target_to_source = {v: k for k, v in source_to_target.items()}
    inserted_to_source = {int(k): int(v) for k, v in manifest.get("inserted_to_source", {}).items()}
    insertion_positions = set(manifest.get("insertion_positions", inserted_to_source))

    if str(absorb_arg).lower() == "auto":
        absorb_factor = analyze_inserted_blocks(state_dict, manifest, device=device)
    elif str(absorb_arg).startswith("surgical"):
        absorb_factor = 0.0
    else:
        try:
            absorb_factor = float(absorb_arg)
        except ValueError:
            absorb_factor = 0.0

    new_state_dict: dict[str, torch.Tensor] = {}
    keys_by_high_block: dict[int, list[tuple[str, str, str]]] = {}

    for k, v in state_dict.items():
        prefix, b_idx, suffix = parse_key_for_block(k)
        if b_idx is not None and prefix is not None and suffix is not None:
            keys_by_high_block.setdefault(b_idx, []).append((prefix, suffix, k))
        else:
            new_state_dict[k] = v

    if not keys_by_high_block and state_dict:
        raise ValueError(
            f"Downscale {manifest['new_block_count']}->{manifest['old_block_count']}: "
            "no block keys found. Check model architecture."
        )

    for high_idx, keys in sorted(keys_by_high_block.items()):
        if high_idx in insertion_positions or high_idx not in target_to_source:
            continue
        low_idx = target_to_source[high_idx]
        for prefix, suffix, orig_key in keys:
            new_key = f"{prefix}{low_idx}{suffix}"
            new_state_dict[new_key] = state_dict[orig_key]

    if absorb_factor > 0.0:
        for ins_high_idx in sorted(insertion_positions):
            if ins_high_idx not in keys_by_high_block:
                continue
            front_low_idx = inserted_to_source.get(ins_high_idx)
            if front_low_idx is None:
                continue
            back_low_idx = front_low_idx + 1

            ins_entries = keys_by_high_block[ins_high_idx]
            if not ins_entries:
                continue
            block_prefix = ins_entries[0][0]
            ins_suffix_map = {suffix: state_dict[ins_key] for _, suffix, ins_key in ins_entries}

            front_nat_map = {
                suffix: new_state_dict[f"{block_prefix}{front_low_idx}{suffix}"]
                for suffix in ins_suffix_map
                if f"{block_prefix}{front_low_idx}{suffix}" in new_state_dict
            }
            back_nat_map = (
                {
                    suffix: new_state_dict[f"{block_prefix}{back_low_idx}{suffix}"]
                    for suffix in ins_suffix_map
                    if f"{block_prefix}{back_low_idx}{suffix}" in new_state_dict
                }
                if back_low_idx < low_count
                else {}
            )

            front_absorb = absorb_factor * ratio
            back_absorb = absorb_factor * (1.0 - ratio)

            if front_absorb > 0.0 and front_nat_map:
                f_deltas = compute_subspace_aligned_block_deltas(
                    ins_suffix_map, front_nat_map, front_absorb, device
                )
                for out_sfx, d_tensor in f_deltas.items():
                    target_k = f"{block_prefix}{front_low_idx}{out_sfx}"
                    orig_t = new_state_dict[target_k]
                    if orig_t.is_floating_point():
                        new_state_dict[target_k] = (
                            (orig_t.float() + d_tensor).to(dtype=orig_t.dtype).contiguous().cpu()
                        )

            if back_absorb > 0.0 and back_nat_map:
                b_deltas = compute_subspace_aligned_block_deltas(
                    ins_suffix_map, back_nat_map, back_absorb, device
                )
                for out_sfx, d_tensor in b_deltas.items():
                    target_k = f"{block_prefix}{back_low_idx}{out_sfx}"
                    orig_t = new_state_dict[target_k]
                    if orig_t.is_floating_point():
                        new_state_dict[target_k] = (
                            (orig_t.float() + d_tensor).to(dtype=orig_t.dtype).contiguous().cpu()
                        )

    return new_state_dict


def upscale_dict_single_stage(
    state_dict: dict[str, torch.Tensor],
    manifest: dict[str, Any],
    fill_mode: str,
    ratio: float,
    device: torch.device | str,
    is_lora: bool = False,
) -> tuple[dict[str, torch.Tensor], set[int]]:
    source_to_target = build_source_to_target_map(manifest)
    inserted_to_source = {int(k): int(v) for k, v in manifest.get("inserted_to_source", {}).items()}
    insertion_positions = manifest.get("insertion_positions", list(inserted_to_source))

    new_state_dict: dict[str, torch.Tensor] = {}
    keys_by_old_block: dict[int, list[tuple[str, str, str]]] = {}

    for k, v in state_dict.items():
        prefix, b_idx, suffix = parse_key_for_block(k)
        if b_idx is not None and prefix is not None and suffix is not None:
            keys_by_old_block.setdefault(b_idx, []).append((prefix, suffix, k))
        else:
            new_state_dict[k] = v

    for old_idx, keys in keys_by_old_block.items():
        if old_idx not in source_to_target:
            continue
        new_idx = source_to_target[old_idx]
        for prefix, suffix, orig_key in keys:
            new_key = f"{prefix}{new_idx}{suffix}"
            new_state_dict[new_key] = state_dict[orig_key]

    zero_gates = fill_mode in ("skip_inserted", "zero_gates")

    for new_idx in insertion_positions:
        front_old_idx = inserted_to_source.get(new_idx)
        if front_old_idx is None:
            continue
        back_old_idx = front_old_idx + 1
        back_lookup = {(p, s): orig_k for p, s, orig_k in keys_by_old_block.get(back_old_idx, [])}

        for prefix, suffix, orig_front_key in keys_by_old_block.get(front_old_idx, []):
            new_key = f"{prefix}{new_idx}{suffix}"
            orig_t = state_dict[orig_front_key]

            is_gate_sfx = any(suffix.endswith(z) for z in ZERO_INIT_SUFFIXES)
            should_zero = zero_gates and ((is_lora and fill_mode == "skip_inserted") or is_gate_sfx)
            if should_zero:
                if not is_lora:
                    new_state_dict[new_key] = torch.zeros_like(orig_t).cpu()
                continue

            if not orig_t.is_floating_point():
                new_state_dict[new_key] = orig_t.detach().cpu().contiguous()
                continue

            front_tensor = orig_t.detach().to(device=device, dtype=torch.float32)
            orig_back_key = back_lookup.get((prefix, suffix))

            if orig_back_key and orig_back_key in state_dict:
                back_tensor = (
                    state_dict[orig_back_key].detach().to(device=device, dtype=torch.float32)
                )
                blended = (front_tensor * ratio) + (back_tensor * (1.0 - ratio))
            else:
                blended = front_tensor

            new_state_dict[new_key] = blended.to(dtype=orig_t.dtype).contiguous().cpu()

    skipped_blocks = set(insertion_positions) if fill_mode == "skip_inserted" else set()
    return new_state_dict, skipped_blocks


def convert_state_dict_to_tier(
    state_dict: dict[str, torch.Tensor],
    current_tier: int | None,
    target_tier: int,
    absorb_mode: str = "auto",
    upscale_fill_mode: str = "skip_inserted",
    ratio: float = 0.5,
    device: torch.device | str = "cpu",
    is_lora: bool = False,
) -> tuple[dict[str, torch.Tensor], set[int]]:
    if current_tier == target_tier or current_tier is None:
        return state_dict, set()

    if not isinstance(state_dict, dict) or not state_dict:
        raise ValueError(
            f"convert_state_dict_to_tier: empty or invalid state_dict for tier {current_tier} -> {target_tier}"
        )

    sd = state_dict
    skipped: set[int] = set()

    if current_tier > target_tier:
        if current_tier == 52 and target_tier in (40, 28):
            sd = downscale_dict_single_stage(sd, MANIFEST_40_TO_52, absorb_mode, ratio, device)
            current_tier = 40
        if current_tier == 40 and target_tier == 28:
            sd = downscale_dict_single_stage(sd, MANIFEST_28_TO_40, absorb_mode, ratio, device)
            current_tier = 28
        return sd, skipped

    if current_tier == 28 and target_tier == 40:
        sd, skipped = upscale_dict_single_stage(
            sd, MANIFEST_28_TO_40, upscale_fill_mode, ratio, device, is_lora=is_lora
        )

    return sd, skipped


def _blend_two_lora_entries(front_entry: Any, back_entry: Any, ratio: float) -> Any:
    r = float(ratio)
    if front_entry is None and back_entry is None:
        return None

    if back_entry is None or abs(r - 1.0) <= 1e-7:
        if front_entry is None:
            return None
        if not isinstance(front_entry, dict):
            return front_entry
        out = dict(front_entry)
        out.pop("dora_scale", None)
        scale_mult = 1.0 if back_entry is None else r
        out["scale"] = float(front_entry.get("scale", 1.0)) * scale_mult
        out["interpolated"] = True
        return out

    if front_entry is None or abs(r) <= 1e-7:
        if not isinstance(back_entry, dict):
            return back_entry
        out = dict(back_entry)
        out.pop("dora_scale", None)
        scale_mult = 1.0 if front_entry is None else (1.0 - r)
        out["scale"] = float(back_entry.get("scale", 1.0)) * scale_mult
        out["interpolated"] = True
        return out

    if not isinstance(front_entry, dict) or not isinstance(back_entry, dict):
        return dict(front_entry) if isinstance(front_entry, dict) else front_entry

    # Do NOT synthesize a fake dora_scale for inserted expansion blocks (their base W_0 norms
    # in the 40-block checkpoint differ from the 28-block native neighbor blocks).
    out: dict[str, Any] = {}

    if (
        front_entry.get("up") is not None
        and front_entry.get("down") is not None
        and back_entry.get("up") is not None
        and back_entry.get("down") is not None
    ):
        up_f, down_f = front_entry["up"].detach(), front_entry["down"].detach()
        up_b, down_b = back_entry["up"].detach(), back_entry["down"].detach()

        if up_f.shape[0] == up_b.shape[0] and down_f.shape[1:] == down_b.shape[1:]:
            rk_f = down_f.shape[0]
            rk_b = down_b.shape[0]
            alpha_f = float(front_entry["alpha"] if front_entry.get("alpha") is not None else rk_f)
            alpha_b = float(back_entry["alpha"] if back_entry.get("alpha") is not None else rk_b)
            sc_f = float(front_entry.get("scale", 1.0)) * (alpha_f / max(1, rk_f)) * r
            sc_b = float(back_entry.get("scale", 1.0)) * (alpha_b / max(1, rk_b)) * (1.0 - r)

            sign_f = -1.0 if sc_f < 0.0 else 1.0
            sign_b = -1.0 if sc_b < 0.0 else 1.0
            sqrt_f = math.sqrt(abs(sc_f))
            sqrt_b = math.sqrt(abs(sc_b))

            orig_dt = up_f.dtype
            up_cat = (
                torch.cat(
                    [
                        (up_f.float() * (sign_f * sqrt_f)).to(dtype=orig_dt),
                        (up_b.float() * (sign_b * sqrt_b)).to(dtype=orig_dt),
                    ],
                    dim=1,
                )
                .contiguous()
                .cpu()
            )
            down_cat = (
                torch.cat(
                    [
                        (down_f.float() * sqrt_f).to(dtype=orig_dt),
                        (down_b.float() * sqrt_b).to(dtype=orig_dt),
                    ],
                    dim=0,
                )
                .contiguous()
                .cpu()
            )

            out["up"] = up_cat
            out["down"] = down_cat
            out["alpha"] = float(rk_f + rk_b)
            out["scale"] = 1.0
            out["interpolated"] = True
            return out

    if front_entry.get("diff") is not None and back_entry.get("diff") is not None:
        df = front_entry["diff"].detach().float() * float(front_entry.get("scale", 1.0))
        db = back_entry["diff"].detach().float() * float(back_entry.get("scale", 1.0))
        if df.shape == db.shape:
            out["diff"] = (
                torch.lerp(db, df, r).to(dtype=front_entry["diff"].dtype).contiguous().cpu()
            )
            out["scale"] = 1.0
            out["interpolated"] = True
            return out

    out.update(front_entry)
    out.pop("dora_scale", None)
    out["interpolated"] = True
    return out


def _remap_lora_entries_single_stage(
    lora_entries: dict[str, Any],
    manifest: dict[str, Any],
    is_downscale: bool,
    fill_mode: str = "skip_inserted",
    ratio: float = 0.5,
) -> dict[str, Any]:
    source_to_target = build_source_to_target_map(manifest)
    target_to_source = {v: k for k, v in source_to_target.items()}
    inserted_to_source = {int(k): int(v) for k, v in manifest.get("inserted_to_source", {}).items()}
    insertion_positions = set(manifest.get("insertion_positions", list(inserted_to_source)))

    out_entries: dict[str, Any] = {}
    entries_by_old_block: dict[int, list[tuple[str, str, str, Any]]] = {}

    for k, entry in lora_entries.items():
        prefix, b_idx, suffix = parse_key_for_block(k)
        if b_idx is None or prefix is None or suffix is None:
            out_entries[k] = entry
            continue
        if is_downscale:
            if b_idx in insertion_positions or b_idx not in target_to_source:
                continue
            new_idx = target_to_source[b_idx]
            out_entries[f"{prefix}{new_idx}{suffix}"] = entry
        else:
            entries_by_old_block.setdefault(b_idx, []).append((prefix, suffix, k, entry))
            if b_idx not in source_to_target:
                continue
            new_idx = source_to_target[b_idx]
            out_entries[f"{prefix}{new_idx}{suffix}"] = entry

    if not is_downscale and fill_mode in ("interpolate_neighbors", "zero_gates"):
        for new_idx in sorted(insertion_positions):
            front_old_idx = inserted_to_source.get(new_idx)
            if front_old_idx is None:
                continue
            back_old_idx = front_old_idx + 1
            back_lookup = {(p, s): e for p, s, _, e in entries_by_old_block.get(back_old_idx, [])}
            for prefix, suffix, _, front_entry in entries_by_old_block.get(front_old_idx, []):
                if "adaln_modulation" in suffix:
                    continue
                if fill_mode == "zero_gates" and any(
                    suffix.endswith(z) for z in ZERO_INIT_SUFFIXES
                ):
                    continue
                back_entry = back_lookup.get((prefix, suffix))
                blended = _blend_two_lora_entries(front_entry, back_entry, ratio)
                if blended is not None:
                    out_entries[f"{prefix}{new_idx}{suffix}"] = blended

    return out_entries


def convert_lora_entries_to_tier(
    lora_entries: dict[str, Any],
    current_tier: int | None,
    target_tier: int,
    upscale_fill_mode: str = "skip_inserted",
    ratio: float = 0.5,
) -> tuple[dict[str, Any], set[int]]:
    if current_tier == target_tier or current_tier is None:
        return dict(lora_entries), set()

    entries = dict(lora_entries)
    skipped: set[int] = set()

    if current_tier > target_tier:
        if current_tier == 52 and target_tier in (40, 28):
            entries = _remap_lora_entries_single_stage(
                entries, MANIFEST_40_TO_52, is_downscale=True
            )
            current_tier = 40
        if current_tier == 40 and target_tier == 28:
            entries = _remap_lora_entries_single_stage(
                entries, MANIFEST_28_TO_40, is_downscale=True
            )
            current_tier = 28
        return entries, skipped

    if current_tier == 28 and target_tier == 40:
        entries = _remap_lora_entries_single_stage(
            entries,
            MANIFEST_28_TO_40,
            is_downscale=False,
            fill_mode=upscale_fill_mode,
            ratio=ratio,
        )
        if upscale_fill_mode == "skip_inserted":
            skipped = set(MANIFEST_28_TO_40["insertion_positions"])

    return entries, skipped
