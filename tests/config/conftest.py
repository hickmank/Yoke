"""Shared fixtures for the ``yoke.config`` tests."""

import copy

import pytest

#: A structurally valid v1 config. Component names are placeholders: Phase 1
#: checks structure only, and the registry checks names.
_VALID = {
    "yoke_config": 1,
    "description": "A tiny tabular run.",
    "data": {
        "train": {"dataset": "TabularCSV_DataSet", "args": {"csv": "train.csv"}},
        "validation": {"like": "train", "set": {"args.csv": "val.csv"}},
    },
    "model": {"name": "SwiGLU_mlp", "args": {"width": 8}},
    "loss": {"name": "VectorLpLoss", "args": {}},
    "training": {
        "epoch_fn": "train_array_epoch",
        "optimizer": {"name": "AdamW", "args": {"lr": 1.0e-3}},
        "scheduler": None,
        "ema": None,
        "grad_clip": None,
        "batch_size": 4,
        "epochs": {"total": 2, "cycle": 1},
        "batches": {"train": 3, "val": 2, "train_per_val": 1},
    },
    "execution": {"device_type": "cpu", "num_workers": 0},
}


@pytest.fixture
def valid_config() -> dict:
    """Return a fresh copy of a structurally valid config.

    Returns:
        dict: The config; tests may change it freely.
    """
    return copy.deepcopy(_VALID)
