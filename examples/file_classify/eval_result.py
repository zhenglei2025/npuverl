import argparse
import asyncio
import json
import os
import random
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any, Optional

import datasets
import requests
from tqdm import tqdm


INVALID_LABEL = "__INVALID__"


def read_dataset_rows(path: str) -> list[dict[str, Any]]:
    if path.endswith(".parquet"):
        ds = datasets.load_dataset("parquet", data_files=path)["train"]
    elif path.endswith(".json") or path.endswith(".jsonl"):
        ds = datasets.load_dataset("json", data_files=path)["train"]
    else:
        raise ValueError(f"Unsupported dataset format: {path}")
    return [dict(item) for item in ds]


def read_jsonl(path: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSON at {path}:{line_num}") from e
    return rows


def normalize_text(text: str) -> str:
    text = (text or "").strip()
    text = text.replace("：", ":").replace("；", ";").replace("。", ".")
    text = re.sub(r"\s+", "", text)
    return text


def strip_think_block(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL | re.IGNORECASE)


def parse_all_fields(text: str) -> Optional[dict[str, str]]:
    normalized = normalize_text(strip_think_block(text))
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


def parse_sensitivity_only(text: str) -> Optional[str]:
    normalized = normalize_text(strip_think_block(text))
    match = re.search(r"敏感性标识(?:是|为):([1-4])", normalized)
    if match:
        return match.group(1)
    return None


def parse_record(text: str) -> dict[str, str]:
    parsed = parse_all_fields(text)
    if parsed is not None:
        return parsed

    s = parse_sensitivity_only(text)
    return {
        "l1": INVALID_LABEL,
        "l2": INVALID_LABEL,
        "l3": INVALID_LABEL,
        "l4": INVALID_LABEL,
        "s": s if s is not None else INVALID_LABEL,
    }


def safe_div(n: float, d: float) -> float:
    return 0.0 if d == 0 else n / d


def compute_multiclass_metrics(y_true: list[str], y_pred: list[str], labels: list[str]) -> dict[str, Any]:
    per_class: dict[str, dict[str, float]] = {}
    total_tp = 0
    total_fp = 0
    total_fn = 0
    supports: dict[str, int] = {}
    n_total = len(y_true)

    confusion_matrix: dict[str, dict[str, int]] = {}
    for t_label in labels:
        confusion_matrix[t_label] = {}
        for p_label in labels:
            confusion_matrix[t_label][p_label] = sum(
                1 for t, p in zip(y_true, y_pred, strict=True) if t == t_label and p == p_label
            )

    for label in tqdm(labels, total=len(labels), desc="Counting lables"):
        tp = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t == label and p == label)
        fp = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t != label and p == label)
        fn = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t == label and p != label)
        tn = n_total - tp - fp - fn
        support = sum(1 for t in y_true if t == label)

        precision = safe_div(tp, tp + fp)
        recall = safe_div(tp, tp + fn)
        f1 = safe_div(2 * precision * recall, precision + recall)

        per_class[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
        }
        supports[label] = support
        total_tp += tp
        total_fp += fp
        total_fn += fn

    micro_precision = safe_div(total_tp, total_tp + total_fp)
    micro_recall = safe_div(total_tp, total_tp + total_fn)
    micro_f1 = safe_div(2 * micro_precision * micro_recall, micro_precision + micro_recall)

    macro_precision = sum(per_class[l]["precision"] for l in labels) / len(labels) if labels else 0.0
    macro_recall = sum(per_class[l]["recall"] for l in labels) / len(labels) if labels else 0.0
    macro_f1 = sum(per_class[l]["f1"] for l in labels) / len(labels) if labels else 0.0

    total_support = sum(supports.values())
    weighted_precision = (

        sum(per_class[l]["precision"] * supports[l] for l in labels) / total_support if total_support > 0 else 0.0
    )
    weighted_recall = (
        sum(per_class[l]["recall"] * supports[l] for l in labels) / total_support if total_support > 0 else 0.0
    )
    weighted_f1 = sum(per_class[l]["f1"] * supports[l] for l in labels) / total_support if total_support > 0 else 0.0

    return {
        "per_class": per_class,
        "micro": {"precision": micro_precision, "recall": micro_recall, "f1": micro_f1},
        "macro": {"precision": macro_precision, "recall": macro_recall, "f1": macro_f1},
        "weighted": {"precision": weighted_precision, "recall": weighted_recall, "f1": weighted_f1},
        "confusion_matrix": confusion_matrix,
    }


def call_vllm_chat(api_base: str, model: str, messages: list[dict[str, str]], max_tokens: int, temperature: float, timeout: int) -> str:
    url = f"{api_base.rstrip('/')}/v1/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    resp = requests.post(url, headers={"Content-Type": "application/json"}, data=json.dumps(payload), timeout=timeout)
    resp.raise_for_status()
    data = resp.json()
    return data["choices"][0]["message"]["content"]


async def call_vllm_chat_with_retry(
    api_base: str,
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int,
    temperature: float,
    timeout: int,
    max_retries: int,
    retry_base_delay: float,
) -> str:
    last_error: Optional[Exception] = None
    for attempt in range(max_retries):
        try:
            return await asyncio.to_thread(
                call_vllm_chat,
                api_base,
                model,
                messages,
                max_tokens,
                temperature,
                timeout,
            )
        except Exception as e:  # noqa: PERF203
            last_error = e
            if attempt + 1 >= max_retries:
                break
            delay = retry_base_delay * (2**attempt) + random.uniform(0, 0.5)
            await asyncio.sleep(delay)
    raise RuntimeError(f"vLLM request failed after {max_retries} retries: {last_error}") from last_error


async def run_inference_and_save_async(
    rows: list[dict[str, Any]],
    output_predictions_path: str,
    api_base: str,
    model: str,
    max_tokens: int,
    temperature: float,
    timeout: int,
    concurrency: int,
    max_retries: int,
    retry_base_delay: float,
) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(output_predictions_path)), exist_ok=True)
    semaphore = asyncio.Semaphore(max(1, concurrency))

    async def infer_one(idx: int, item: dict[str, Any]) -> dict[str, Any]:
        messages = item.get("prompt", [])
        ground_truth = item.get("reward_model", {}).get("ground_truth", "")
        error_msg = ""
        try:
            async with semaphore:
                model_output = await call_vllm_chat_with_retry(
                    api_base=api_base,
                    model=model,
                    messages=messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    timeout=timeout,
                    max_retries=max_retries,
                    retry_base_delay=retry_base_delay,
                )
        except Exception as e:
            error_msg = str(e)
            model_output = f"API请求出错: {error_msg}"

        pred_parsed = parse_record(model_output)
        gt_parsed = parse_record(ground_truth)
        return {
            "index": item.get("extra_info", {}).get("index", idx),
            "data_source": item.get("data_source", ""),
            "messages": messages,
            "model_output": model_output,
            "ground_truth": ground_truth,
            "pred_parsed": pred_parsed,
            "gt_parsed": gt_parsed,
            "request_error": error_msg,
        }

    tasks = [asyncio.create_task(infer_one(idx, item)) for idx, item in enumerate(rows)]
    total = len(tasks)
    completed = 0

    with open(output_predictions_path, "w", encoding="utf-8") as fw:
        for fut in asyncio.as_completed(tasks):
            out_row = await fut
            fw.write(json.dumps(out_row, ensure_ascii=False) + "\n")
            completed += 1
            if completed % 20 == 0 or completed == total:
                print(f"[inference] completed {completed}/{total}")

    return output_predictions_path


def run_inference_and_save(
    dataset_path: str,
    output_predictions_path: str,
    api_base: str,
    model: str,
    max_tokens: int,
    temperature: float,
    timeout: int,
    concurrency: int = 32,
    max_retries: int = 3,
    retry_base_delay: float = 1.0,
    limit: int = -1,
) -> str:
    rows = read_dataset_rows(dataset_path)
    if limit is not None and limit > 0:
        rows = rows[:limit]
    return asyncio.run(
        run_inference_and_save_async(
            rows=rows,
            output_predictions_path=output_predictions_path,
            api_base=api_base,
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
            timeout=timeout,
            concurrency=concurrency,
            max_retries=max_retries,
            retry_base_delay=retry_base_delay,
        )
    )


def _parse_row_for_eval(row: dict[str, Any]) -> dict[str, str]:
    pred = row.get("pred_parsed") or parse_record(row.get("model_output", ""))
    gt = row.get("gt_parsed") or parse_record(row.get("ground_truth", ""))
    return {"pred_s": pred["s"], "gt_s": gt["s"], "pred_l1": pred["l1"], "gt_l1": gt["l1"], "pred_l2": pred["l2"], "gt_l2": gt["l2"], "pred_l3": pred["l3"], "gt_l3": gt["l3"], "pred_l4": pred["l4"], "gt_l4": gt["l4"]}


def evaluate_from_predictions(predictions_path: str, limit: int = -1, num_proc: int = 32) -> dict[str, Any]:
    rows = read_jsonl(predictions_path)
    if limit is not None and limit > 0:
        rows = rows[:limit]
    if not rows:
        raise ValueError(f"No rows found in predictions file: {predictions_path}")

    y_true_s: list[str] = []
    y_pred_s: list[str] = []
    y_true_l1: list[str] = []
    y_pred_l1: list[str] = []
    y_true_l2: list[str] = []
    y_pred_l2: list[str] = []
    y_true_l3: list[str] = []
    y_pred_l3: list[str] = []
    y_true_l4: list[str] = []
    y_pred_l4: list[str] = []

    parse_fail_pred = 0
    parse_fail_gt = 0

    parsed_rows: list[dict[str, str]] = []
    worker_num = max(1, int(num_proc))
    if worker_num == 1:
        for row in tqdm(rows, total=len(rows), desc="Evaluating"):
            parsed_rows.append(_parse_row_for_eval(row))
    else:
        with ProcessPoolExecutor(max_workers=worker_num) as executor:
            futures = [executor.submit(_parse_row_for_eval, row) for row in rows]
            for future in tqdm(as_completed(futures), total=len(futures), desc=f"Evaluating ({worker_num} proc)"):
                parsed_rows.append(future.result())

    for parsed in tqdm(parsed_rows, total=len(parsed_rows), desc="Counting"):
        if parsed["pred_s"] == INVALID_LABEL:
            parse_fail_pred += 1
        if parsed["gt_s"] == INVALID_LABEL:
            parse_fail_gt += 1

        y_true_s.append(parsed["gt_s"])
        y_pred_s.append(parsed["pred_s"])
        y_true_l1.append(parsed["gt_l1"])
        y_pred_l1.append(parsed["pred_l1"])
        y_true_l2.append(parsed["gt_l2"])
        y_pred_l2.append(parsed["pred_l2"])
        y_true_l3.append(parsed["gt_l3"])
        y_pred_l3.append(parsed["pred_l3"])
        y_true_l4.append(parsed["gt_l4"])
        y_pred_l4.append(parsed["pred_l4"])

    sensitivity_labels = ["1", "2", "3", "4"]
    sens_metrics = compute_multiclass_metrics(y_true_s, y_pred_s, sensitivity_labels)

    # cls1_labels = sorted(set(y_true_l1) | set(y_pred_l1))
    # cls2_labels = sorted(set(y_true_l2) | set(y_pred_l2))
    # cls3_labels = sorted(set(y_true_l3) | set(y_pred_l3))
    # cls4_labels = sorted(set(y_true_l4) | set(y_pred_l4))

    # cls1 = compute_multiclass_metrics(y_true_l1, y_pred_l1, cls1_labels)
    # cls2 = compute_multiclass_metrics(y_true_l2, y_pred_l2, cls2_labels)
    # cls3 = compute_multiclass_metrics(y_true_l3, y_pred_l3, cls3_labels)
    # cls4 = compute_multiclass_metrics(y_true_l4, y_pred_l4, cls4_labels)

    # f1_cls1 = cls1["weighted"]["f1"]
    # f1_cls2 = cls2["weighted"]["f1"]
    # f1_cls3 = cls3["weighted"]["f1"]
    # f1_cls4 = cls4["weighted"]["f1"]
    # f1_average = (f1_cls1 + f1_cls2 + f1_cls3 + f1_cls4) / 4.0

    return {
        "num_samples": len(rows),
        "parse_failures": {"pred_sensitivity_invalid": parse_fail_pred, "gt_sensitivity_invalid": parse_fail_gt},
        "sensitivity_metrics": sens_metrics,
        # "classification_metrics": {
        #     "F1_cls1_weighted": f1_cls1,
        #     "F1_cls2_weighted": f1_cls2,
        #     "F1_cls3_weighted": f1_cls3,
        #     "F1_cls4_weighted": f1_cls4,
        #     "F1_average": f1_average,
        # },
        "sensitivity_confusion_counts": {
            "y_true": dict(Counter(y_true_s)),
            "y_pred": dict(Counter(y_pred_s)),
        },
    }


def write_metrics(metrics: dict[str, Any], predictions_path: str) -> str:
    metrics_path = os.path.join(os.path.dirname(os.path.abspath(predictions_path)), "metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as fw:
        json.dump(metrics, fw, ensure_ascii=False, indent=2)
    return metrics_path


def _is_s_error_row(row: dict[str, Any]) -> bool:
    pred = row.get("pred_parsed") or parse_record(row.get("model_output", ""))
    gt = row.get("gt_parsed") or parse_record(row.get("ground_truth", ""))
    return pred.get("s") != gt.get("s")


def write_error_cases(
    predictions_path: str,
    error_cases_path: Optional[str] = None,
    num_proc: int = 32,
) -> tuple[str, int]:
    rows = read_jsonl(predictions_path)
    if error_cases_path is None:
        error_cases_path = os.path.join(os.path.dirname(os.path.abspath(predictions_path)), "prediction_errors.jsonl")
    os.makedirs(os.path.dirname(os.path.abspath(error_cases_path)), exist_ok=True)

    worker_num = max(1, int(num_proc))
    error_rows: list[dict[str, Any]] = []

    if worker_num == 1:
        for row in rows:
            if _is_s_error_row(row):
                error_rows.append(row)
    else:
        with ProcessPoolExecutor(max_workers=worker_num) as executor:
            futures = {executor.submit(_is_s_error_row, row): row for row in rows}
            for future in as_completed(futures):
                if future.result():
                    error_rows.append(futures[future])

    with open(error_cases_path, "w", encoding="utf-8") as fw:
        for row in error_rows:
            out_row = dict(row)
            out_row["mismatch_fields"] = ["s"]
            out_row["is_error"] = True
            fw.write(json.dumps(out_row, ensure_ascii=False) + "\n")

    return error_cases_path, len(error_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="JR0197 evaluation script (inference + metrics or eval-only).")
    parser.add_argument("--dataset_path", default=None, help="Path to eval dataset (parquet/jsonl/json). Required for full mode.")
    parser.add_argument("--predictions_path", default=None, help="Existing predictions jsonl path for eval-only mode.")
    parser.add_argument("--output_predictions_path", default="./jr0197_predictions.jsonl", help="Output predictions jsonl path.")
    parser.add_argument(
        "--error_cases_path",
        default=None,
        help="Optional output jsonl path for mispredicted samples. Defaults to sibling file prediction_errors.jsonl.",
    )
    parser.add_argument("--eval_only", action="store_true", help="Skip inference and evaluate from predictions file.")

    parser.add_argument("--api_base", default="http://127.0.0.1:8455", help="vLLM OpenAI-compatible base URL.")
    parser.add_argument("--model", default="local-model", help="Model name used in /v1/chat/completions.")
    parser.add_argument("--max_tokens", type=int, default=512, help="Max generation tokens for each sample.")
    parser.add_argument("--temperature", type=float, default=0.7, help="Inference temperature.")
    parser.add_argument("--timeout", type=int, default=300, help="HTTP timeout seconds.")
    parser.add_argument("--eval_num_proc", type=int, default=32, help="Number of processes for eval parsing.")
    parser.add_argument(
        "--concurrency",
        type=int,
        default=256,
        help="Concurrent in-flight requests to vLLM during inference.",
    )
    parser.add_argument(
        "--max_retries",
        type=int,
        default=3,
        help="Retry attempts per request when vLLM call fails.",
    )
    parser.add_argument(
        "--retry_base_delay",
        type=float,
        default=1.0,
        help="Base seconds for exponential backoff between retries.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=-1,
        help="Limit sample count. >0 means only process first N samples (both full mode and eval-only mode).",
    )
    args = parser.parse_args()

    if args.eval_only:
        if not args.predictions_path:
            raise ValueError("--predictions_path is required when --eval_only is set.")
        predictions_path = args.predictions_path
    else:
        if not args.dataset_path:
            raise ValueError("--dataset_path is required in full mode.")
        predictions_path = run_inference_and_save(
            dataset_path=args.dataset_path,
            output_predictions_path=args.output_predictions_path,
            api_base=args.api_base,
            model=args.model,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            timeout=args.timeout,
            concurrency=args.concurrency,
            max_retries=args.max_retries,
            retry_base_delay=args.retry_base_delay,
            limit=args.limit,
        )
        print(f"Saved predictions: {predictions_path}")

    metrics = evaluate_from_predictions(predictions_path, limit=args.limit, num_proc=args.eval_num_proc)
    metrics_path = write_metrics(metrics, predictions_path)
    error_cases_path, error_count = write_error_cases(
        predictions_path=predictions_path,
        error_cases_path=args.error_cases_path,
        num_proc=args.eval_num_proc,
    )

    print("=== Evaluation Metrics ===")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"Saved metrics: {metrics_path}")
    print(f"Saved error cases: {error_cases_path} (count={error_count})")


if __name__ == "__main__":
    main()
