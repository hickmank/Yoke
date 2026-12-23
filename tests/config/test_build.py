"""Tests for :mod:`yoke.config.build` and the ``check_paths`` validation.

All data is synthetic (:mod:`tests.config.synthetic`, fake NPZ file names, or
tiny checkpoints written here). Nothing is trained in this file; the CLI tests
(``tests/cli/test_train.py``) run the trainer.
"""

import argparse
from pathlib import Path

import numpy as np
import pytest
import torch

from tests.config.synthetic import tabular_config, write_table
from yoke.config import build, load, registry, resolve, validate
from yoke.config.build import (
    EXTRA_STATE_CONFIG,
    EXTRA_STATE_SHA256,
    _FilelistWriter,
    component_kwargs,
    inspect_model,
)
from yoke.datasets.mixed_dataset import MixedDataSet
from yoke.losses.lp_loss import VectorLpLoss
from yoke.lr_schedulers import CosineWithWarmupScheduler
from yoke.models.mlp import SwiGLU_mlp


def _run(**changes: object) -> argparse.Namespace:
    """Return ``yoke-train`` run-identity flags, with defaults.

    Args:
        **changes (object): Flags to change.

    Returns:
        argparse.Namespace: The flags.
    """
    flags = {
        "studyIDX": 3,
        "continuation": False,
        "checkpoint": None,
        "submissionType": "shell",
        "trn_rcrd_filename": "./trn_<epochIDX>.csv",
        "val_rcrd_filename": "./val_<epochIDX>.csv",
        "preflight": False,
    }
    return argparse.Namespace(**{**flags, **changes})


def _save_checkpoint(path: Path, model_class: str, model_args: dict) -> Path:
    """Write a minimal checkpoint holding only a class name and model args.

    :func:`yoke.config.validate.read_checkpoint_model` reads nothing else.

    Args:
        path (Path): Target file.
        model_class (str): Saved class name.
        model_args (dict): Saved model args.

    Returns:
        Path: The file.
    """
    torch.save({"model_class": model_class, "model_args": model_args}, path)
    return path


@pytest.fixture
def table_cfg(tmp_path: Path) -> dict:
    """Return a valid synthetic tabular config with its table written.

    Args:
        tmp_path (Path): Pytest's temporary directory.

    Returns:
        dict: The config.
    """
    return tabular_config(str(write_table(tmp_path)))


# --- build ---------------------------------------------------------------------


def test_build_tabular(table_cfg: dict, tmp_path: Path) -> None:
    """The tabular config maps onto the trainer's builders and args."""
    built = build(resolve(load(table_cfg)), _run(), filelist_dir=tmp_path / "fl")
    args = built.args
    assert (args.studyIDX, args.batch_size, args.total_epochs, args.cycle_epochs) == (
        3,
        4,
        2,
        2,
    )
    assert (args.train_batches, args.val_batches, args.TRAIN_PER_VAL) == (3, 2, 1)
    assert args.pretrained_model is None
    kwargs = built.trainer_kwargs
    assert kwargs["device_type"] == "cpu"
    assert kwargs["epoch_kwargs"] == {}  # The array epoch takes no extras.
    assert kwargs["hooks"].on_after_ddp_wrap is None

    model, model_args, model_class, start, optimizer = kwargs["model_builder"](
        args, torch.device("cpu")
    )
    assert isinstance(model, SwiGLU_mlp) and model_class is SwiGLU_mlp
    assert (start, optimizer) == (0, None)
    assert model_args["hidden_dims"] == [8, 8]
    opt = kwargs["optimizer_builder"](model, args)
    assert isinstance(opt, torch.optim.AdamW)
    assert opt.defaults["lr"] == 1e-3 and opt.defaults["betas"] == (0.9, 0.999)
    sched = kwargs["scheduler_builder"](opt, args, -1)
    assert isinstance(sched, CosineWithWarmupScheduler)
    loss = kwargs["loss_builder"]()
    assert isinstance(loss, VectorLpLoss) and loss.reduction == "none"
    train, val = kwargs["dataset_builder"](args)
    assert len(train) + len(val) == 38  # 40 rows, two with keep=False.
    assert not (tmp_path / "fl").exists()  # No inline series, nothing written.


def test_trainer_is_constructed(table_cfg: dict, tmp_path: Path) -> None:
    """``BuiltRun.trainer`` makes a CPU ``HarnessTrainer``."""
    built = build(resolve(load(table_cfg)), _run(), filelist_dir=tmp_path)
    trainer = built.trainer()
    assert trainer.device_type == "cpu"
    assert trainer.steps_per_epoch == 3


def test_no_scheduler(table_cfg: dict, tmp_path: Path) -> None:
    """``scheduler: null`` gives no scheduler builder."""
    table_cfg["training"]["scheduler"] = None
    built = build(resolve(load(table_cfg)), _run(), filelist_dir=tmp_path)
    assert built.trainer_kwargs["scheduler_builder"] is None


def test_mixture_build(table_cfg: dict, tmp_path: Path) -> None:
    """A mixture becomes a ``MixedDataSet`` with the members' weights."""
    member = table_cfg["data"]["train"]
    table_cfg["data"]["train"] = {
        "mixture": [{"weight": 1.0, **member}, {"weight": 3.0, **member}],
        "length": 50,
    }
    table_cfg["data"]["validation"] = {
        "like": "train",
        "set": {"mixture.0.args.split": "holdout", "mixture.1.args.split": "holdout"},
    }
    built = build(resolve(load(table_cfg)), _run(), filelist_dir=tmp_path)
    train, _ = built.trainer_kwargs["dataset_builder"](built.args)
    assert isinstance(train, MixedDataSet)
    assert len(train) == 50


def test_weight_zero_member_is_not_built(table_cfg: dict, tmp_path: Path) -> None:
    """Weight 0 leaves a member out of the mixture, and its paths unchecked."""
    member = table_cfg["data"]["train"]
    gone = {
        "weight": 0,
        "dataset": "TabularCSV_DataSet",
        "args": {**member["args"], "csv_path": str(tmp_path / "missing.csv")},
    }
    table_cfg["data"]["train"] = {"mixture": [gone, {"weight": 1.0, **member}]}
    table_cfg["data"]["validation"] = {
        "like": "train",
        "set": {"mixture.1.args.split": "holdout"},
    }
    cfg = resolve(load(table_cfg))
    assert validate(cfg, check_paths=True) == []
    built = build(cfg, _run(), filelist_dir=tmp_path)
    train, _ = built.trainer_kwargs["dataset_builder"](built.args)
    assert isinstance(train, MixedDataSet)
    assert len(train.datasets) == 1


def test_provenance_hook(table_cfg: dict, tmp_path: Path) -> None:
    """``on_before_save`` adds the resolved config and its hash."""
    cfg = resolve(load(table_cfg))
    built = build(cfg, _run(), filelist_dir=tmp_path)
    extra = built.trainer_kwargs["hooks"].on_before_save(None, 1)
    assert extra == {EXTRA_STATE_CONFIG: cfg.data, EXTRA_STATE_SHA256: cfg.sha256()}


def test_ema_companion_gets_provenance(
    varchan_config: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The EMA hooks get the config and hash to save into each ``_ema.pth``."""
    import functools

    import yoke.utils.ema as ema_module

    calls: list[dict] = []
    real = ema_module.make_ema_hooks

    # wraps keeps the real signature, which resolve reads for the EMA defaults.
    @functools.wraps(real)
    def spy(*args: object, **kwargs: object) -> tuple:
        calls.append(kwargs)
        return real(*args, **kwargs)

    # build imports make_ema_hooks when it runs, so it picks up the spy.
    monkeypatch.setattr(ema_module, "make_ema_hooks", spy)
    cfg = resolve(load(varchan_config))
    build(cfg, _run(), filelist_dir=tmp_path)
    assert len(calls) == 1
    assert calls[0]["companion_extra_state"] == {
        EXTRA_STATE_CONFIG: cfg.data,
        EXTRA_STATE_SHA256: cfg.sha256(),
    }


def test_ema_provenance_is_not_a_config_key(varchan_config: dict) -> None:
    """Yoke supplies the EMA companion's provenance; a config cannot set it."""
    errors = validate(load(varchan_config, ["training.ema.companion_extra_state={}"]))
    assert [path for path, _ in _pairs(errors)] == ["training.ema.companion_extra_state"]


def test_ema_grad_clip_and_series(varchan_config: dict, tmp_path: Path) -> None:
    """EMA, gradient clipping, and inline series build as the scripts do."""
    built = build(resolve(load(varchan_config)), _run(), filelist_dir=tmp_path / "fl")
    kwargs = built.trainer_kwargs
    assert kwargs["epoch_kwargs"] == {"grad_clip": 1.0, "ema_update_after_step": 1000}
    hooks = kwargs["hooks"]
    assert hooks.on_after_ddp_wrap is not None and hooks.on_before_save is not None
    assert set(built.filelists) == {"train_0", "validation_0"}
    train_list = Path(built.filelists["train_0"])
    assert train_list.parent == (tmp_path / "fl").resolve()
    assert train_list.read_text() == "cx_id00001\ncx_id00002\n"
    assert Path(built.filelists["validation_0"]).read_text() == "cx_id00004\n"


def test_component_kwargs_adapters_and_constants(tmp_path: Path) -> None:
    """Constants expand, adapters convert, and series become filelist paths."""
    vit = registry.get("model", "LodeRunnerViT")
    kwargs = component_kwargs(
        vit, {"default_vars": {"const": "THERMO_KINDS"}, "image_size": [8, 4]}
    )
    assert kwargs == {
        "default_vars": ["density", "energy", "pressure"],
        "image_size": (8, 4),
    }
    lsc = registry.get("dataset", "LSC_rho2rho_temporal_DataSet")
    writer = _FilelistWriter(tmp_path)
    kwargs = component_kwargs(
        lsc,
        {"hydro_fields": ["a", "b"], "file_prefix_list": {"series": ["p1"]}},
        writer,
        "train_0",
    )
    assert isinstance(kwargs["hydro_fields"], np.ndarray)
    assert Path(kwargs["file_prefix_list"]).read_text() == "p1\n"
    with pytest.raises(ValueError, match="no writer"):
        component_kwargs(lsc, {"file_prefix_list": {"series": ["p1"]}})


def test_filelist_writer_is_atomic(tmp_path: Path) -> None:
    """Rewrites replace the file and leave no temporary files behind."""
    writer = _FilelistWriter(tmp_path / "lists")
    first = writer.write("train_0", ["a", "b"])
    second = writer.write("train_0", ["a", "b"])
    assert first == second
    assert sorted(p.name for p in (tmp_path / "lists").iterdir()) == ["train_0.txt"]


# --- model args from checkpoints -------------------------------------------------


def test_from_pretrained_args(table_cfg: dict, tmp_path: Path) -> None:
    """``from_pretrained`` takes the checkpoint's args; continuation its own."""
    saved = {"input_dim": 3, "output_dim": 2, "hidden_dims": [4]}
    ckpt = _save_checkpoint(tmp_path / "pre.pth", "SwiGLU_mlp", saved)
    table_cfg["model"] = {
        "name": "SwiGLU_mlp",
        "args": "from_pretrained",
        "init": {"pretrained": str(ckpt)},
    }
    cfg = resolve(load(table_cfg))
    report = inspect_model(cfg)
    assert report["model_args"] == saved
    assert report["args_source"] == "pretrained checkpoint"
    assert report["parameters"] == sum(
        p.numel() for p in SwiGLU_mlp(**saved).parameters()
    )
    built = build(cfg, _run(), filelist_dir=tmp_path)
    assert built.args.pretrained_model == str(ckpt)


def test_explicit_args_must_match_pretrained(table_cfg: dict, tmp_path: Path) -> None:
    """Explicit args are checked against the checkpoint, defaults filled."""
    # Saved with fewer keys than the config states; defaults make them equal.
    saved = {"input_dim": 3, "output_dim": 2, "hidden_dims": [8, 8]}
    ckpt = _save_checkpoint(tmp_path / "pre.pth", "SwiGLU_mlp", saved)
    table_cfg["model"]["init"] = {"pretrained": str(ckpt)}
    cfg = resolve(load(table_cfg))
    assert validate(cfg, check_paths=True) == []
    assert inspect_model(cfg)["model_args"] == saved

    table_cfg["model"]["args"]["hidden_dims"] = [16]
    cfg = resolve(load(table_cfg))
    errors = validate(cfg, check_paths=True)
    assert [(e.path, e.code) for e in errors] == [("model.args", "incompatible")]
    assert "hidden_dims" in errors[0].message
    with pytest.raises(ValueError, match="hidden_dims"):
        inspect_model(cfg)


def test_pretrained_tuple_args_match_lists(table_cfg: dict, tmp_path: Path) -> None:
    """Checkpoints store tuples where configs have lists; those still match."""
    vit = {
        "default_vars": ["a", "b"],
        "image_size": (8, 4),
        "patch_size": (2, 2),
        "rope_scale": (1.0, 1.0),
    }
    ckpt = _save_checkpoint(tmp_path / "vit.pth", "LodeRunnerViT", vit)
    entry = registry.get("model", "LodeRunnerViT")
    explicit = {**vit, "image_size": [8, 4], "patch_size": [2, 2]}
    from yoke.config.validate import model_args_differences, read_checkpoint_model

    assert model_args_differences(entry, explicit, read_checkpoint_model(ckpt)[1]) == []
    assert model_args_differences(entry, {**explicit, "image_size": [8, 8]}, vit) == [
        "image_size"
    ]


def test_inspect_model_from_config(table_cfg: dict) -> None:
    """``inspect_model`` counts parameters of the configured model."""
    report = inspect_model(resolve(load(table_cfg)))
    expected = SwiGLU_mlp(input_dim=3, output_dim=2, hidden_dims=[8, 8])
    assert report["parameters"] == sum(p.numel() for p in expected.parameters())
    assert report["args_source"] == "config"
    assert report["model_args"]["residual"] is True


# --- check_paths ---------------------------------------------------------------


def _pairs(errors: list) -> list[tuple[str, str]]:
    """Return ``(path, code)`` pairs.

    Args:
        errors (list): ConfigErrors.

    Returns:
        list[tuple[str, str]]: One pair per error.
    """
    return [(err.path, err.code) for err in errors]


def test_check_paths_tabular(table_cfg: dict, tmp_path: Path) -> None:
    """Existing paths pass; a missing table is reported per split."""
    assert validate(load(table_cfg), check_paths=True) == []
    table_cfg["data"]["train"]["args"]["csv_path"] = str(tmp_path / "nope.csv")
    errors = validate(load(table_cfg), check_paths=True)
    assert _pairs(errors) == [
        ("data.train.args.csv_path", "path_not_found"),
        ("data.validation.args.csv_path", "path_not_found"),
    ]
    # Without check_paths the same config is valid: no file system access.
    assert validate(load(table_cfg)) == []


@pytest.fixture
def cyl_paths(varchan_config: dict, tmp_path: Path) -> dict:
    """Point the varchan config at a fake data directory of empty NPZ names.

    Args:
        varchan_config (dict): The varchan fixture.
        tmp_path (Path): Pytest's temporary directory.

    Returns:
        dict: The config. Frames exist for ``cx_id00001`` (index 3) and
            ``cx_id00004`` (index 0), not for ``cx_id00002``.
    """
    npz = tmp_path / "npz"
    npz.mkdir()
    (npz / "cx_id00001_pvi_idx00003.npz").touch()
    (npz / "cx_id00004_pvi_idx00000.npz").touch()
    (tmp_path / "design.csv").touch()
    args = varchan_config["data"]["train"]["mixture"][0]["args"]
    args["npz_dir"] = str(npz)
    args["csv_filepath"] = str(tmp_path / "design.csv")
    return varchan_config


def test_check_paths_frames(cyl_paths: dict, tmp_path: Path) -> None:
    """Each listed prefix needs a frame file among the first few indices."""
    errors = validate(load(cyl_paths), check_paths=True)
    assert _pairs(errors) == [
        ("data.train.mixture.0.args.file_prefix_list", "path_not_found")
    ]
    assert "'cx_id00002'" in errors[0].message
    assert "_pvi_idx00009.npz" in errors[0].message


def test_check_paths_filelist_file(cyl_paths: dict, tmp_path: Path) -> None:
    """A filelist given as a path must exist; only its first entries are read."""
    filelist = tmp_path / "train.txt"
    filelist.write_text("cx_id00001\n\ncx_id00004\n" + "missing\n" * 50)
    cyl_paths["data"]["train"]["mixture"][0]["args"]["file_prefix_list"] = str(filelist)
    cyl_paths["data"]["validation"]["set"] = {
        "mixture.0.args.file_prefix_list": str(tmp_path / "val.txt")
    }
    errors = validate(load(cyl_paths), check_paths=True)
    # The train list's third entry ("missing") is probed; the other 49 are not.
    assert _pairs(errors) == [
        ("data.train.mixture.0.args.file_prefix_list", "path_not_found"),
        ("data.validation.mixture.0.args.file_prefix_list", "path_not_found"),
    ]
    assert "'missing'" in errors[0].message
    assert "not found" in errors[1].message


def test_check_paths_missing_dirs(cyl_paths: dict, tmp_path: Path) -> None:
    """Missing data directories are reported once each, without frame probes."""
    args = cyl_paths["data"]["train"]["mixture"][0]["args"]
    args["npz_dir"] = str(tmp_path / "gone")
    errors = validate(load(cyl_paths), check_paths=True)
    assert _pairs(errors) == [
        ("data.train.mixture.0.args.npz_dir", "path_not_found"),
        ("data.validation.mixture.0.args.npz_dir", "path_not_found"),
    ]


def test_check_paths_pretrained(cyl_paths: dict, tmp_path: Path) -> None:
    """The pretrained checkpoint must exist and hold the configured class."""
    cyl_paths["data"]["train"]["mixture"][0]["args"]["file_prefix_list"] = {
        "series": ["cx_id00001"]
    }
    cyl_paths["model"] = {
        "name": "LodeRunnerViT",
        "args": "from_pretrained",
        "init": {"pretrained": str(tmp_path / "missing.pth")},
    }
    errors = validate(load(cyl_paths), check_paths=True)
    assert _pairs(errors) == [("model.init.pretrained", "path_not_found")]

    ckpt = _save_checkpoint(tmp_path / "mlp.pth", "SwiGLU_mlp", {})
    cyl_paths["model"]["init"]["pretrained"] = str(ckpt)
    errors = validate(load(cyl_paths), check_paths=True)
    assert _pairs(errors) == [("model.name", "incompatible")]
    assert "holds a SwiGLU_mlp" in errors[0].message


def test_check_paths_pretrained_args_constraints(
    cyl_paths: dict, tmp_path: Path
) -> None:
    """``from_pretrained`` args from the checkpoint go through the constraints."""
    cyl_paths["data"]["train"]["mixture"][0]["args"]["file_prefix_list"] = {
        "series": ["cx_id00001"]
    }
    one_frame = {
        "default_vars": registry.constant("CANONICAL_FIELDS"),
        "embed_dim": 64,
        "num_attention_heads": 4,
        "attention_head_dim": 16,
        "num_input_frames": 1,
    }
    ckpt = _save_checkpoint(tmp_path / "vit.pth", "LodeRunnerViT", one_frame)
    cyl_paths["model"] = {
        "name": "LodeRunnerViT",
        "args": "from_pretrained",
        "init": {"pretrained": str(ckpt)},
    }
    errors = validate(load(cyl_paths), check_paths=True)
    assert _pairs(errors) == [("model.args.num_input_frames", "incompatible")]
    assert "pretrained checkpoint" in errors[0].message
    # Without path checks the checkpoint is never opened.
    assert validate(load(cyl_paths)) == []


def test_check_paths_pretrained_constraints_not_repeated(
    cyl_paths: dict, tmp_path: Path
) -> None:
    """A constraint that does not read model args is reported once, unhinted.

    With ``from_pretrained`` the constraints run again on the checkpoint's
    args; ``batch_size_one`` fails both times, but only the first counts.
    """
    cyl_paths["data"]["train"]["mixture"][0]["args"]["file_prefix_list"] = {
        "series": ["cx_id00001"]
    }
    two_frame = {
        "default_vars": registry.constant("CANONICAL_FIELDS"),
        "embed_dim": 64,
        "num_attention_heads": 4,
        "attention_head_dim": 16,
        "num_input_frames": 2,
    }
    ckpt = _save_checkpoint(tmp_path / "vit.pth", "LodeRunnerViT", two_frame)
    cyl_paths["model"] = {
        "name": "LodeRunnerViT",
        "args": "from_pretrained",
        "init": {"pretrained": str(ckpt)},
    }
    cyl_paths["training"]["batch_size"] = 4
    errors = validate(load(cyl_paths), check_paths=True)
    assert _pairs(errors) == [("training.batch_size", "constraint")]
    assert "pretrained checkpoint" not in errors[0].message


def test_lsc_dir_needs_trailing_slash(varchan_config: dict) -> None:
    """The LSC_rho2rho datasets join paths as strings, so the '/' matters."""
    varchan_config["data"] = {
        "train": {
            "dataset": "LSC_rho2rho_temporal_2frame_DataSet",
            "args": {
                "LSC_NPZ_DIR": "/data/lsc",
                "file_prefix_list": "train.txt",
                "max_timeIDX_offset": 2,
                "max_file_checks": 10,
            },
        },
        "validation": {"like": "train"},
    }
    varchan_config["training"]["epoch_fn"] = "train_DDP_loderunner_epoch"
    varchan_config["training"]["epoch_args"] = {
        "dataset": "pli_2frame_lp",
        "channel_map": [0],
    }
    varchan_config["training"]["batch_size"] = 2
    errors = validate(load(varchan_config))
    assert _pairs(errors) == [
        ("data.train.args.LSC_NPZ_DIR", "constraint"),
        ("data.validation.args.LSC_NPZ_DIR", "constraint"),
    ]
    assert errors[0].hint == "Use /data/lsc/"
