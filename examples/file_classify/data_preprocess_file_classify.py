"""
Preprocess JR/T 0197-2020 financial data classification dataset to verl parquet format.
"""

import argparse
import json
import os
from typing import Any

import datasets

from verl.utils.hdfs_io import copy, makedirs

SYSTEM_PROMPT = """你是一位严格的金融数据分类分级专家。你的任务是根据提供的业务信息，对数据项进行四级分类（一级子类、二级子类、三级子类、四级子类）和敏感度分级（1-4级，级别越高敏感度越高）。

【答案示例】
该数据一级分类是：客户；二级分类是：个人；三级分类是：个人标签信息；四级分类是：交易类标签信息；敏感性标识是：2。

【敏感度分级核心原则】
1级：公开信息或低敏感度内部信息
2级：一般内部信息，机构运营相关非敏感数据
3级：重要业务数据、个人敏感信息（如身份证号、账号、银行卡号等）
4级：核心业务数据、高敏感个人信息或可能危害国家安全的数据

【输出要求】
严格按固定格式输出："该数据一级分类是：...；二级分类是：...；三级分类是：...；四级分类是：...；敏感性标识是：..."
不要输出任何额外解释、备注或说明
敏感性标识只能是1、2、3或4
请基于以上规则进行准确分类分级，保持判断一致性与专业性。"""

RAW_PREFIX = "你是一个数据分类分级的专家，请根据下述信息进行四级分类和敏感等级分级(即敏感性标识），其中敏感性标识只能输出1，2，3，4"
RAW_SUFFIX = "请严格按以下固定格式输出，不要输出任何解释或多余内容：该数据一级分类是：...；二级分类是：...；三级分类是：...；四级分类是：...；敏感性标识是：...。"


def _read_jsonl(path: str) -> list[dict[str, Any]]:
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


def _extract_core_instruction(instruction: str) -> str:
    text = (instruction or "").strip()
    if not text:
        return ""

    if text.startswith(RAW_PREFIX):
        text = text[len(RAW_PREFIX) :].strip()

    suffix_pos = text.find(RAW_SUFFIX)
    if suffix_pos >= 0:
        text = text[:suffix_pos].strip()

    # Prefer the core business block if present.
    begin_marker = "业务相关描述："
    begin_pos = text.find(begin_marker)
    if begin_pos >= 0:
        text = text[begin_pos:].strip()

    return text


def _build_user_prompt(instruction: str, input_text: str) -> str:
    # core_instruction = _extract_core_instruction(instruction)
    # core_instruction = core_instruction + " /no_think" 
    core_instruction = instruction
    input_text = (input_text or "").strip()
    if core_instruction and input_text:
        return f"{core_instruction}\n{input_text}"
    return core_instruction or input_text


def _to_verl_row(example: dict[str, Any], split: str, idx: int, data_source: str) -> dict[str, Any]:
    instruction = str(example.get("instruction", ""))
    input_text = str(example.get("input", ""))
    output_text = str(example.get("output", ""))
    user_prompt = _build_user_prompt(instruction, input_text)

    return {
        "data_source": data_source,
        "prompt": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        "ability": "financial_data_classification",
        "reward_model": {"style": "rule", "ground_truth": output_text},
        "extra_info": {
            "split": split,
            "index": idx,
            "instruction": instruction,
            "input": input_text,
            "raw_output": output_text,
        },
    }


def _convert_split(rows: list[dict[str, Any]], split: str, data_source: str) -> datasets.Dataset:
    mapped = [_to_verl_row(example=row, split=split, idx=i, data_source=data_source) for i, row in enumerate(rows)]
    return datasets.Dataset.from_list(mapped)


def _save_preview_jsonl(dataset: datasets.Dataset, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for row in dataset:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_jsonl", default="/trainer_env/classify_and_grading/data/train_dataset_v4_update_merged_clean_for_sft_train_upsampled_level4_02280248.jsonl", help="Path to train jsonl.")
    parser.add_argument("--val_jsonl", default="/trainer_env/classify_and_grading/data/train_dataset_v4_update_merged_clean_for_sft_test.jsonl", help="Path to val jsonl.")
    parser.add_argument("--output_dir", default="/trainer_env/ruoyu/data/file_classify_v3", help="Output directory for parquet/jsonl artifacts.")
    parser.add_argument("--hdfs_dir", default=None, help="Optional HDFS directory to copy artifacts.")
    parser.add_argument("--data_source", default="jr0197/internal", help="data_source field for reward routing.")
    args = parser.parse_args()

    output_dir = os.path.expanduser(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)

    train_rows = _read_jsonl(args.train_jsonl)
    val_rows = _read_jsonl(args.val_jsonl)

    train_dataset = _convert_split(train_rows, split="train", data_source=args.data_source)
    val_dataset = _convert_split(val_rows, split="val", data_source=args.data_source)

    train_parquet = os.path.join(output_dir, "train.parquet")
    val_parquet = os.path.join(output_dir, "val.parquet")
    train_jsonl = os.path.join(output_dir, "train.processed.jsonl")
    val_jsonl = os.path.join(output_dir, "val.processed.jsonl")

    train_dataset.to_parquet(train_parquet)
    val_dataset.to_parquet(val_parquet)
    _save_preview_jsonl(train_dataset, train_jsonl)
    _save_preview_jsonl(val_dataset, val_jsonl)

    if args.hdfs_dir:
        makedirs(args.hdfs_dir)
        copy(src=output_dir, dst=args.hdfs_dir)

    print(f"Saved: {train_parquet}")
    print(f"Saved: {val_parquet}")
    print(f"Saved: {train_jsonl}")
    print(f"Saved: {val_jsonl}")
