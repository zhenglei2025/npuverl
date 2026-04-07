from __future__ import annotations

from collections.abc import Sized
from typing import Any

import numpy as np
import torch
from omegaconf import DictConfig

from verl import DataProto
from verl.experimental.dataset.sampler import AbstractCurriculumSampler


def _as_bool(value: Any, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        v = value.strip().lower()
        if v in {"1", "true", "yes", "on"}:
            return True
        if v in {"0", "false", "no", "off"}:
            return False
    return bool(value)


class HardCaseReplayCurriculumSampler(AbstractCurriculumSampler):
    """Online hard-case sampler driven by per-step reward scores.

    This sampler keeps an EMA hardness score per dataset index. Samples with lower
    reward scores are treated as harder and receive higher probability in future
    iterations. Sampling mixes uniform exploration with hard-case replay.
    """

    def __init__(self, data_source: Sized, data_config: DictConfig):
        self.data_size = len(data_source)
        if self.data_size <= 0:
            raise ValueError("HardCaseReplayCurriculumSampler requires non-empty dataset.")

        sampler_cfg = data_config.get("sampler", {})

        self.hard_ratio = float(sampler_cfg.get("hard_ratio", 0.3))
        self.ema_decay = float(sampler_cfg.get("ema_decay", 0.9))
        self.hard_score_threshold = float(sampler_cfg.get("hard_score_threshold", 1.0))
        self.score_scale = max(float(sampler_cfg.get("score_scale", 1.0)), 1e-6)
        self.temperature = max(float(sampler_cfg.get("temperature", 1.0)), 1e-6)
        self.min_weight = max(float(sampler_cfg.get("min_weight", 0.05)), 1e-8)
        self.replacement = _as_bool(sampler_cfg.get("replacement", True), default=True)

        seed: Any = sampler_cfg.get("seed", data_config.get("seed", None))
        self.generator = torch.Generator()
        if seed is not None:
            self.generator.manual_seed(int(seed))

        self.hardness = torch.zeros(self.data_size, dtype=torch.float32)

    def __len__(self) -> int:
        return self.data_size

    def _build_sampling_probs(self) -> torch.Tensor:
        uniform = torch.full((self.data_size,), 1.0 / float(self.data_size), dtype=torch.float32)

        hard = self.hardness + self.min_weight
        hard = hard / hard.sum().clamp(min=1e-8)

        mix_ratio = min(max(self.hard_ratio, 0.0), 1.0)
        probs = (1.0 - mix_ratio) * uniform + mix_ratio * hard

        # Lower temperature sharpens hard-case focus.
        probs = torch.pow(probs.clamp(min=1e-12), 1.0 / self.temperature)
        probs = probs / probs.sum().clamp(min=1e-8)
        return probs

    def __iter__(self):
        probs = self._build_sampling_probs()
        sampled = torch.multinomial(
            probs,
            num_samples=self.data_size,
            replacement=self.replacement,
            generator=self.generator,
        )
        return iter(sampled.tolist())

    def update(self, batch: DataProto) -> None:
        if "index" not in batch.non_tensor_batch:
            return
        if "token_level_scores" not in batch.batch:
            return

        indices_np = batch.non_tensor_batch["index"]
        if isinstance(indices_np, np.ndarray):
            indices = torch.from_numpy(indices_np).long()
        else:
            indices = torch.as_tensor(indices_np, dtype=torch.long)

        sample_scores = batch.batch["token_level_scores"].detach()
        if sample_scores.ndim > 1:
            sample_scores = sample_scores.sum(dim=-1)
        sample_scores = sample_scores.float().cpu()

        valid = (indices >= 0) & (indices < self.data_size)
        if not torch.any(valid):
            return
        indices = indices[valid]
        sample_scores = sample_scores[valid]

        # Lower score -> higher hardness.
        hard_signal = ((self.hard_score_threshold - sample_scores) / self.score_scale).clamp(min=0.0, max=5.0)

        unique_idx, inverse = torch.unique(indices, return_inverse=True)
        hard_sum = torch.zeros_like(unique_idx, dtype=torch.float32)
        hard_cnt = torch.zeros_like(unique_idx, dtype=torch.float32)
        hard_sum.scatter_add_(0, inverse, hard_signal)
        hard_cnt.scatter_add_(0, inverse, torch.ones_like(hard_signal))
        hard_mean = hard_sum / hard_cnt.clamp(min=1.0)

        prev = self.hardness[unique_idx]
        self.hardness[unique_idx] = self.ema_decay * prev + (1.0 - self.ema_decay) * hard_mean
