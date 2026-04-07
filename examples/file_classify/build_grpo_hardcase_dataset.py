import argparse
import asyncio
import json
import math
import os
import random
import re
from typing import Any, Optional

import datasets
import requests


S_PATTERN = re.compile(r"敏感性标识(?:是|为)[:：]\s*([1-4])")


def read_rows(path: str) -> list[dict[str, Any]]:
    if path.endswith(".parquet"):
        ds = datasets.load_dataset("parquet", data_files=path)["train"]
        return [dict(x) for x in ds]
    if path.endswith(".json") or path.endswith(".jsonl"):
        ds = datasets.load_dataset("json", data_files=path)["train"]
        return [dict(x) for x in ds]
    raise ValueError(f"Unsupported input format: {path}")


def read_jsonl(path: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def write_jsonl(path: str, rows: list[dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def parse_s(text: str) -> str:
    m = S_PATTERN.search(text or "")
    return m.group(1) if m else "__INVALID__"


def call_chat_completion(
    api_base: str,
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int,
    temperature: float,
    timeout: int,
    with_logprobs: bool,
    top_logprobs: int,
) -> dict[str, Any]:
    url = f"{api_base.rstrip('/')}/v1/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if with_logprobs:
        payload["logprobs"] = True
        payload["top_logprobs"] = top_logprobs
    resp = requests.post(url, json=payload, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def safe_exp(v: float) -> float:
    if v < -80:
        return 0.0
    return math.exp(v)


def estimate_s_confidence(
    pred_s: str,
    choice_obj: dict[str, Any],
) -> Optional[float]:
    if pred_s not in {"1", "2", "3", "4"}:
        return None
    logprobs_obj = choice_obj.get("logprobs") or {}
    content = logprobs_obj.get("content") or []
    if not isinstance(content, list) or not content:
        return None

    probs: list[float] = []
    for token_info in content:
        token = str(token_info.get("token", ""))
        if token.strip() != pred_s:
            continue
        lp = token_info.get("logprob")
        if isinstance(lp, (int, float)):
            probs.append(safe_exp(float(lp)))

        for top_item in token_info.get("top_logprobs") or []:
            top_token = str(top_item.get("token", ""))
            top_lp = top_item.get("logprob")
            if top_token.strip() == pred_s and isinstance(top_lp, (int, float)):
                probs.append(safe_exp(float(top_lp)))

    if probs:
        return max(probs)

    # Fallback: average token probability (not class probability, only a weak proxy).
    # token_probs: list[float] = []
    # for token_info in content:
    #     lp = token_info.get("logprob")
    #     if isinstance(lp, (int, float)):
    #         token_probs.append(safe_exp(float(lp)))
    # if not token_probs:
    #     return None
    # return sum(token_probs) / len(token_probs)
    return 0


async def infer_one(
    row_idx: int,
    row: dict[str, Any],
    args: argparse.Namespace,
    semaphore: asyncio.Semaphore,
) -> dict[str, Any]:
    messages = row.get("prompt", [])
    gt_text = str(row.get("reward_model", {}).get("ground_truth", ""))
    gt_s = parse_s(gt_text)
    error_msg = ""
    output_text = ""
    confidence = None

    try:
        async with semaphore:
            resp = await asyncio.to_thread(
                call_chat_completion,
                args.api_base,
                args.model,
                messages,
                args.max_tokens,
                args.temperature,
                args.timeout,
                True,
                args.top_logprobs,
            )
        choice = resp["choices"][0]
        output_text = str(choice["message"]["content"])
        pred_s = parse_s(output_text)
        confidence = estimate_s_confidence(pred_s, choice)
    except Exception as e:  # noqa: PERF203
        pred_s = "__INVALID__"
        error_msg = str(e)
        output_text = f"API请求出错: {error_msg}"

    mismatch_s = pred_s != gt_s
    low_conf = (confidence is not None) and (confidence < args.confidence_threshold)
    gt_is_s4 = gt_s == "4"
    reasons = []
    if mismatch_s:
        reasons.append("mismatch_s")
    if low_conf:
        reasons.append("low_confidence")
    if gt_is_s4:
        reasons.append("gt_s4")

    out = {
        "row_idx": row_idx,
        "data_source": row.get("data_source", ""),
        "prompt": row.get("prompt", []),
        "ability": row.get("ability", ""),
        "reward_model": row.get("reward_model", {}),
        "extra_info": row.get("extra_info", {}),
        "model_output": output_text,
        "pred_s": pred_s,
        "gt_s": gt_s,
        "s_confidence": confidence,
        "mismatch_s": mismatch_s,
        "low_confidence": low_conf,
        "gt_is_s4": gt_is_s4,
        "hard_reasons": reasons,
        "request_error": error_msg,
    }
    return out


async def run_inference(rows: list[dict[str, Any]], args: argparse.Namespace) -> list[dict[str, Any]]:
    sem = asyncio.Semaphore(max(1, args.concurrency))
    tasks = [asyncio.create_task(infer_one(i, row, args, sem)) for i, row in enumerate(rows)]
    results: list[dict[str, Any]] = []
    done = 0
    total = len(tasks)
    for fut in asyncio.as_completed(tasks):
        results.append(await fut)
        done += 1
        if done % 200 == 0 or done == total:
            print(f"[infer] {done}/{total}")
    return results


def dedupe_by_row_idx(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen = set()
    out = []
    for r in rows:
        k = int(r["row_idx"])
        if k in seen:
            continue
        seen.add(k)
        out.append(r)
    return out


def select_final_rows(
    infer_rows: list[dict[str, Any]],
    source_rows: list[dict[str, Any]],
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    n_total = len(infer_rows)
    mismatch_rows = [r for r in infer_rows if r["mismatch_s"]]

    low_conf_rows = [r for r in infer_rows if (not r["mismatch_s"]) and r["low_confidence"]]
    s4_rows = [r for r in infer_rows if r["gt_is_s4"]]

    hard_union = dedupe_by_row_idx(mismatch_rows + low_conf_rows + s4_rows)
    hard_idx = {int(r["row_idx"]) for r in hard_union}

    # Mix a small amount of general data to avoid catastrophic forgetting.
    general_pool = [r for r in infer_rows if int(r["row_idx"]) not in hard_idx]
    rng = random.Random(args.seed)
    general_take = int(len(hard_union) * args.general_mix_ratio)
    if general_take > 0 and general_pool:
        if general_take > len(general_pool):
            general_rows = rng.choices(general_pool, k=general_take)
        else:
            general_rows = rng.sample(general_pool, k=general_take)
    else:
        general_rows = []

    selected_infer_rows = hard_union + general_rows

    # Optional oversampling on gt_s=4 in selected set.
    if args.enable_oversample_s4 and selected_infer_rows:
        selected_s4 = [r for r in selected_infer_rows if r["gt_s"] == "4"]
        target_s4 = int(len(selected_infer_rows) * args.s4_target_ratio)
        if target_s4 > len(selected_s4) and selected_s4:
            add_n = target_s4 - len(selected_s4)
            selected_infer_rows.extend(rng.choices(selected_s4, k=add_n))

    # Build final training rows in the same schema as original verl rows.
    final_rows = []
    for item in selected_infer_rows:
        src = source_rows[int(item["row_idx"])]
        row = dict(src)
        ex = dict(row.get("extra_info", {}))
        ex["hard_reasons"] = item.get("hard_reasons", [])
        ex["s_confidence"] = item.get("s_confidence")
        ex["mismatch_s"] = item.get("mismatch_s", False)
        ex["low_confidence"] = item.get("low_confidence", False)
        ex["gt_is_s4"] = item.get("gt_is_s4", False)
        ex['pred_s'] = item.get("pred_s", 0)
        ex.pop('instruction', 'not find')
        row["extra_info"] = ex
        final_rows.append(row)

    return hard_union, selected_infer_rows, final_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Build GRPO hardcase dataset from SFT model inference.")
    parser.add_argument("--dataset_path", required=True, help="Input train dataset path (parquet/json/jsonl, verl schema).")
    parser.add_argument("--output_dir", required=True, help="Output directory.")
    parser.add_argument("--api_base", default="http://127.0.0.1:8455", help="vLLM OpenAI-compatible base URL.")
    parser.add_argument("--model", default='local-model', help="Model name served by vLLM.")
    parser.add_argument("--max_tokens", type=int, default=512, help="Generation max tokens.")
    parser.add_argument("--temperature", type=float, default=0.7, help="Inference temperature.")
    parser.add_argument("--timeout", type=int, default=300, help="Request timeout seconds.")
    parser.add_argument("--concurrency", type=int, default=128, help="Concurrent requests.")
    parser.add_argument("--top_logprobs", type=int, default=5, help="top_logprobs for confidence estimate.")
    parser.add_argument("--limit", type=int, default=-1, help="Only process first N rows, -1 means all.")

    parser.add_argument("--mismatch_ratio", type=float, default=0.10, help="Select top mismatch rows by ratio of total rows.")
    parser.add_argument("--confidence_threshold", type=float, default=0.6, help="Low-confidence threshold.")
    parser.add_argument("--general_mix_ratio", type=float, default=0.15, help="General-data mix ratio against hard union size.")
    parser.add_argument("--enable_oversample_s4", action="store_true", help="Enable oversampling gt_s=4 in final dataset.")
    parser.add_argument("--s4_target_ratio", type=float, default=0.25, help="Target gt_s=4 ratio after oversampling.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    source_rows = read_rows(args.dataset_path)
    if args.limit > 0:
        source_rows = source_rows[: args.limit]
    print(f"[data] loaded rows: {len(source_rows)}")

    infer_rows = asyncio.run(run_inference(source_rows, args))
    infer_path = os.path.join(args.output_dir, "sft_infer_full.jsonl")
    write_jsonl(infer_path, infer_rows)
    print(f"[save] inference rows: {infer_path}")

    hard_union, selected_infer_rows, final_rows = select_final_rows(infer_rows, source_rows, args)

    hard_path = os.path.join(args.output_dir, "hard_union.jsonl")
    selected_path = os.path.join(args.output_dir, "selected_for_grpo.jsonl")
    final_jsonl = os.path.join(args.output_dir, "grpo_train_mixed.jsonl")
    final_parquet = os.path.join(args.output_dir, "grpo_train_mixed.parquet")

    write_jsonl(hard_path, hard_union)
    write_jsonl(selected_path, selected_infer_rows)
    write_jsonl(final_jsonl, final_rows)
    datasets.Dataset.from_list(final_rows).to_parquet(final_parquet)

    gt_counter: dict[str, int] = {}
    for r in final_rows:
        gt = parse_s(str(r.get("reward_model", {}).get("ground_truth", "")))
        gt_counter[gt] = gt_counter.get(gt, 0) + 1

    summary = {
        "input_rows": len(source_rows),
        "hard_union_rows": len(hard_union),
        "selected_rows_before_format": len(selected_infer_rows),
        "final_rows": len(final_rows),
        "gt_s_distribution_final": gt_counter,
        "paths": {
            "infer_full": infer_path,
            "hard_union": hard_path,
            "selected_for_grpo": selected_path,
            "final_jsonl": final_jsonl,
            "final_parquet": final_parquet,
        },
    }
    summary_path = os.path.join(args.output_dir, "build_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"[save] summary: {summary_path}")


if __name__ == "__main__":
    main()
