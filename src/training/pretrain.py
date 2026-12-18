"""Explicit scratch-training entry point using the shared recipe engine."""
from __future__ import annotations

from pathlib import Path

from minimodel.core.config import ConfigError, load_config
from minimodel.training.recipe import run_pretrain_recipe
from minimodel.training.trainer import TrainingResult


def run_full_pretrain(config: str | Path) -> TrainingResult:
    """Reject checkpoint initialization for a scratch-training recipe."""
    cfg = load_config(config)
    if cfg.section("model").get("checkpoint"):
        raise ConfigError("full pretraining must not specify model.checkpoint")
    return run_pretrain_recipe(cfg)
