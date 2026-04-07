import re
import os
from typing import Any, Optional


FORMAT_SCORE = 0.1
CLASSIFICATION_SCORE = 0.1
SENSITIVITY_SCORE = 1.0


def _get_env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _get_env_str(name: str, default: str) -> str:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower()


def _compute_dense_sensitivity_reward(pred_s: str, ref_s: str) -> float:
    pred = int(pred_s)
    ref = int(ref_s)
    distance = abs(pred - ref)
    score_by_distance = {
        0: _get_env_float("JR0197_S_EXACT_REWARD", 1.0),
        1: _get_env_float("JR0197_S_NEAR_REWARD", 0.6),
        2: _get_env_float("JR0197_S_FAR_REWARD", 0.2),
        3: _get_env_float("JR0197_S_OPPOSITE_REWARD", -0.2),
    }
    base_score = score_by_distance.get(distance, -0.2)

    # Penalize global directional bias (systematic over-estimation / under-estimation).
    direction_penalty = 0.0
    if pred > ref:
        direction_penalty = _get_env_float("JR0197_S_OVER_PENALTY", 0.02) * float(distance)
    elif pred < ref:
        direction_penalty = _get_env_float("JR0197_S_UNDER_PENALTY", 0.05) * float(distance)

    return base_score - direction_penalty


def _normalize_text(text: str) -> str:
    text = (text or "").strip()
    text = text.replace("：", ":").replace("；", ";").replace("。", ".")
    text = re.sub(r"\s+", "", text)
    return text


def _strip_think_block(text: str) -> str:
    # Remove chain-of-thought blocks when model outputs <think>...</think>.
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL | re.IGNORECASE)


def _parse_all_fields(text: str) -> Optional[dict[str, str]]:
    normalized = _normalize_text(_strip_think_block(text))
    # Support both "该数据一级分类是" and "一级分类是", and allow leading junk before labels.
    pattern = (
        r".*?(?:该数据)?一级分类是:(?P<l1>.*?)"
        r"[;,.]"
        r"二级分类是:(?P<l2>.*?)"
        r"[;,.]"
        r"三级分类是:(?P<l3>.*?)"
        r"[;,.]"
        r"四级分类是:(?P<l4>.*?)"
        r"[;,.]"
        r"敏感性标识(?:是|为):(?P<s>[1-4])"
        r"[;,.]?$"
    )
    match = re.match(pattern, normalized)
    if not match:
        return None
    return {
        "l1": match.group("l1"),
        "l2": match.group("l2"),
        "l3": match.group("l3"),
        "l4": match.group("l4"),
        "s": match.group("s"),
    }


def _invalid_classification_with_sensitivity(sensitivity: str) -> dict[str, str]:
    return {
        "l1": "__INVALID__",
        "l2": "__INVALID__",
        "l3": "__INVALID__",
        "l4": "__INVALID__",
        "s": sensitivity,
    }


def _parse_sensitivity_only(text: str) -> Optional[dict[str, str]]:
    normalized = _normalize_text(_strip_think_block(text))
    match = re.search(r"敏感性标识(?:是|为):([1-4])", normalized)
    if match:
        return _invalid_classification_with_sensitivity(match.group(1))
    return None


def compute_score(
    data_source: Optional[str],
    solution_str: str,
    ground_truth: str,
    extra_info: Optional[dict[str, Any]] = None,
    **kwargs,
) -> float:
    del data_source, extra_info, kwargs

    pred_full = _parse_all_fields(solution_str)
    ref_full = _parse_all_fields(ground_truth)

    # Sensitivity score is the main objective and should be recoverable independently.
    pred_fallback = None if pred_full is not None else _parse_sensitivity_only(solution_str)
    ref_fallback = None if ref_full is not None else _parse_sensitivity_only(ground_truth)
    pred_s = pred_full["s"] if pred_full is not None else (pred_fallback["s"] if pred_fallback is not None else None)
    ref_s = ref_full["s"] if ref_full is not None else (ref_fallback["s"] if ref_fallback is not None else None)

    score = 0.0

    # Format reward only if full fixed-format fields are all parseable.
    if pred_full is not None:
        score += FORMAT_SCORE

    # Classification reward uses available full-field parsing.
    if pred_full is not None and ref_full is not None:
        cls_hit = 0
        for key in ("l1", "l2", "l3", "l4"):
            if pred_full[key] == ref_full[key]:
                cls_hit += 1
        score += CLASSIFICATION_SCORE * (cls_hit / 4.0)

    if pred_s is not None and ref_s is not None:
        s_mode = _get_env_str("JR0197_S_REWARD_MODE", "dense")
        if s_mode == "sparse":
            if pred_s == ref_s:
                score += SENSITIVITY_SCORE
        else:
            sensitivity_weight = _get_env_float("JR0197_S_REWARD_WEIGHT", SENSITIVITY_SCORE)
            score += sensitivity_weight * _compute_dense_sensitivity_reward(pred_s, ref_s)

    return float(score)
