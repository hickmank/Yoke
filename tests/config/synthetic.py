"""Synthetic data and configs for the config-driven training tests.

Tests never use real datasets. :func:`write_table` writes a small, seeded,
random table that :class:`~yoke.datasets.tabular_csv.TabularCSV_DataSet` can
read, and :func:`tabular_config` returns a valid config that trains a tiny
``SwiGLU_mlp`` on it, on the CPU, in well under a second per epoch.
"""

from pathlib import Path

import numpy as np
import pandas as pd

#: Column names of the synthetic table.
INPUTS = ["x0", "x1", "x2"]
TARGETS = ["y0", "y1"]


def write_table(directory: Path, n_rows: int = 40, seed: int = 0) -> Path:
    """Write a seeded random regression table to ``directory/table.csv``.

    The targets are fixed linear and quadratic functions of the inputs plus a
    little noise, so a model has something to learn. ``keep`` is ``False`` for
    two rows (to exercise ``require_true``), and ``group`` alternates two
    labels (for ``stratify_col``).

    Args:
        directory (Path): Where to write.
        n_rows (int): Number of rows.
        seed (int): Seed of the ``numpy`` generator.

    Returns:
        Path: The CSV file.
    """
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n_rows, len(INPUTS)))
    noise = 0.05 * rng.normal(size=(n_rows, len(TARGETS)))
    table = pd.DataFrame(
        {
            "name": [f"row{i:03d}" for i in range(n_rows)],
            "group": ["a" if i % 2 else "b" for i in range(n_rows)],
            "keep": [i >= 2 for i in range(n_rows)],
            **{col: x[:, i] for i, col in enumerate(INPUTS)},
            "y0": 2.0 * x[:, 0] - x[:, 1] + noise[:, 0],
            "y1": x[:, 2] ** 2 + 0.5 * x[:, 0] + noise[:, 1],
        }
    )
    path = directory / "table.csv"
    table.to_csv(path, index=False)
    return path


def tabular_config(csv_path: str, total: int = 2, cycle: int | None = None) -> dict:
    """Return a valid config training a tiny MLP on the synthetic table.

    Args:
        csv_path (str): The table, as written by :func:`write_table`.
        total (int): ``training.epochs.total``.
        cycle (int | None): ``training.epochs.cycle``; defaults to ``total``.

    Returns:
        dict: The config.
    """
    epochs = {"total": total} if cycle is None else {"total": total, "cycle": cycle}
    return {
        "yoke_config": 1,
        "description": "Synthetic regression smoke test.",
        "data": {
            "train": {
                "dataset": "TabularCSV_DataSet",
                "args": {
                    "csv_path": csv_path,
                    "input_cols": list(INPUTS),
                    "target_cols": list(TARGETS),
                    "require_true": ["keep"],
                    "stratify_col": "group",
                    "n_folds": 4,
                },
            },
            "validation": {"like": "train", "set": {"args.split": "holdout"}},
        },
        "model": {
            "name": "SwiGLU_mlp",
            "args": {"input_dim": 3, "output_dim": 2, "hidden_dims": [8, 8]},
        },
        "loss": {"name": "VectorLpLoss", "args": {"reduction": "none"}},
        "training": {
            "epoch_fn": "train_DDP_array_epoch",
            "optimizer": {"name": "AdamW", "args": {"lr": 1.0e-3}},
            "scheduler": {
                "name": "CosineWithWarmupScheduler",
                "args": {"anchor_lr": 1.0e-3, "warmup_steps": 2, "terminal_steps": 20},
            },
            "batch_size": 4,
            "epochs": epochs,
            "batches": {"train": 3, "val": 2, "train_per_val": 1},
        },
        "execution": {"device_type": "cpu", "num_workers": 0},
    }
