"""Explicit continued-pretraining entry point for native MiniModel checkpoints."""
from __future__ import annotations

from pathlib import Path

from minimodel.core.config import ConfigError, load_config
from minimodel.training.recipe import run_pretrain_recipe
from minimodel.training.trainer import TrainingResult


def run_continued_pretrain(config: str | Path) -> TrainingResult:
    """Require a starting checkpoint instead of silently initializing a new model."""
    cfg = load_config(config)
    if not cfg.section("model").get("checkpoint"):
        raise ConfigError("continued pretraining requires model.checkpoint")
    return run_pretrain_recipe(cfg)
