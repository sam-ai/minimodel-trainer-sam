"""Prevent accidental confusion between scratch and continued initialization."""
from __future__ import annotations

import pytest

from minimodel.core.config import ConfigError
from minimodel.training.continued_pretrain import run_continued_pretrain
from minimodel.training.pretrain import run_full_pretrain


def test_scratch_rejects_checkpoint(tmp_path):
    """Scratch training must not load a pretrained checkpoint."""
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text("model:\n  checkpoint: missing\n")
    with pytest.raises(ConfigError, match="must not"):
        run_full_pretrain(recipe)


def test_continued_requires_checkpoint(tmp_path):
    """Continued training must not silently start from random weights."""
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text("model:\n  template: dense_3m\n")
    with pytest.raises(ConfigError, match="requires"):
        run_continued_pretrain(recipe)
