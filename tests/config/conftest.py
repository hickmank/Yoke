"""Shared fixtures for the ``yoke.config`` tests."""

import copy

import pytest

#: A valid v1 config: a small tabular run (``ro_tpbf_mlp``-like) on the CPU.
_VALID = {
    "yoke_config": 1,
    "description": "A tiny tabular run.",
    "data": {
        "train": {
            "dataset": "TabularCSV_DataSet",
            "args": {
                "csv_path": "table.csv",
                "input_cols": ["power_W", "speed"],
                "target_cols": ["depth_um"],
            },
        },
        "validation": {"like": "train", "set": {"args.split": "holdout"}},
    },
    "model": {"name": "SwiGLU_mlp", "args": {"input_dim": 2, "output_dim": 1}},
    "loss": {"name": "VectorLpLoss", "args": {"reduction": "none"}},
    "training": {
        "epoch_fn": "train_DDP_array_epoch",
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


#: A valid varchan fine-tune like ``ch_ldrViT_lsc_cyl`` (Cylex only).
_VARCHAN = {
    "yoke_config": 1,
    "data": {
        "train": {
            "mixture": [
                {
                    "weight": 1.0,
                    "dataset": "CYL_2frame_canonical_DataSet",
                    "args": {
                        "npz_dir": "/data/cx/",
                        "csv_filepath": "/data/design.csv",
                        "file_prefix_list": {"series": ["cx_id00001", "cx_id00002"]},
                        "max_timeIDX_offset": 1,
                        "max_file_checks": 10,
                        "thermo_kinds": ["density", "energy", "pressure"],
                    },
                }
            ]
        },
        "validation": {
            "like": "train",
            "set": {"mixture.0.args.file_prefix_list": {"series": ["cx_id00004"]}},
        },
    },
    "model": {
        "name": "LodeRunnerViT",
        "args": {
            "default_vars": {"const": "CANONICAL_FIELDS"},
            "image_size": [1120, 400],
            "patch_size": [10, 5],
            "embed_dim": 512,
            "num_attention_heads": 8,
            "attention_head_dim": 64,
            "num_input_frames": 2,
        },
    },
    "loss": {
        "name": "LpLoss",
        "args": {"d": 2, "p": 2, "method": "abs", "eps": 1.0e-4, "reduction": "none"},
    },
    "training": {
        "epoch_fn": "train_DDP_loderunner_multidataset_epoch",
        "optimizer": {"name": "AdamW", "args": {"lr": 1.0e-5, "weight_decay": 0.01}},
        "scheduler": {
            "name": "CosineWithWarmupScheduler",
            "args": {"anchor_lr": 1.0e-5, "warmup_steps": 100, "terminal_steps": 1000},
        },
        "ema": {"max_decay": 0.9999, "update_after_step": 1000},
        "grad_clip": 1.0,
        "batch_size": 1,
        "epochs": {"total": 10},
        "batches": {"train": 400, "val": 50, "train_per_val": 4},
    },
    "execution": {"device_type": "cpu", "num_workers": 0},
}


@pytest.fixture
def varchan_config() -> dict:
    """Return a fresh copy of a valid variable-channel LodeRunnerViT config.

    Returns:
        dict: The config; tests may change it freely.
    """
    return copy.deepcopy(_VARCHAN)


@pytest.fixture
def valid_config() -> dict:
    """Return a fresh copy of a structurally valid config.

    Returns:
        dict: The config; tests may change it freely.
    """
    return copy.deepcopy(_VALID)
