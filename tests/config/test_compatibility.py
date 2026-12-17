"""Tests for the registry-aware checks in :func:`yoke.config.validate`.

Each test breaks one of the two valid fixture configs in a single way and
checks the error an agent would get back: its path, its code, and a hint that
says how to fix it.
"""

import pytest

from yoke.config import ConfigError, load, validate


def _errors(cfg: dict, overrides: list[str] | None = None) -> list[ConfigError]:
    """Load (with overrides) and validate a config.

    Args:
        cfg (dict): The config.
        overrides (list[str] | None): ``--set`` style overrides.

    Returns:
        list[ConfigError]: The validation errors.
    """
    return validate(load(cfg, overrides or []))


def _pairs(errors: list[ConfigError]) -> list[tuple[str, str]]:
    """Return ``(path, code)`` pairs.

    Args:
        errors (list[ConfigError]): The errors.

    Returns:
        list[tuple[str, str]]: One pair per error.
    """
    return [(err.path, err.code) for err in errors]


def test_fixtures_are_valid(valid_config: dict, varchan_config: dict) -> None:
    """Both fixture configs pass every check."""
    assert _errors(valid_config) == []
    assert _errors(varchan_config) == []


# --- names and arguments -------------------------------------------------------


def test_unknown_names_get_suggestions(varchan_config: dict) -> None:
    """Misspelled names are ``unknown_name`` with a did-you-mean hint."""
    errors = _errors(
        varchan_config,
        [
            "model.name=LodeRunnerVit",
            "training.optimizer.name=Adam",
            "data.train.mixture.0.dataset=CYL_2frame_DataSet",
        ],
    )
    assert _pairs(errors) == [
        ("data.train.mixture.0.dataset", "unknown_name"),
        # The validation split is ``like: train``, so it has the typo too.
        ("data.validation.mixture.0.dataset", "unknown_name"),
        ("model.name", "unknown_name"),
        ("training.optimizer.name", "unknown_name"),
    ]
    assert "Did you mean 'LodeRunnerViT'?" in errors[2].hint
    assert "AdamW" in errors[3].hint
    assert "yoke-config catalog" in errors[3].hint


def test_unknown_name_skips_compatibility(varchan_config: dict) -> None:
    """An unknown name does not cascade into compatibility errors."""
    errors = _errors(
        varchan_config, ["training.epoch_fn=train_epoch", "training.batch_size=4"]
    )
    assert _pairs(errors) == [("training.epoch_fn", "unknown_name")]


@pytest.mark.parametrize(
    ("override", "expected", "hint"),
    [
        (
            "model.args.embed_dimm=3",
            ("model.args.embed_dimm", "unknown_arg"),
            "'embed_dim'",
        ),
        ("model.args.image_size=[1, 2, 3]", ("model.args.image_size", "type"), "tuple"),
        ("model.args.embed_dim=big", ("model.args.embed_dim", "type"), "int"),
        (
            "training.epoch_args.rank=0",
            ("training.epoch_args.rank", "unknown_arg"),
            "Remove",
        ),
        (
            "training.epoch_args.grad_clip=1.0",
            ("training.epoch_args.grad_clip", "unknown_arg"),
            "Remove",
        ),
        (
            "training.optimizer.args.params=1",
            ("training.optimizer.args.params", "unknown_arg"),
            "",
        ),
        (
            "training.optimizer.args.fused=true",
            ("training.optimizer.args.fused", "unknown_arg"),
            "Allowed arguments",
        ),
        (
            "training.scheduler.args.last_epoch=3",
            ("training.scheduler.args.last_epoch", "unknown_arg"),
            "Remove",
        ),
        ("loss.args.method=abs", None, ""),
    ],
)
def test_argument_errors(
    varchan_config: dict, override: str, expected: tuple | None, hint: str
) -> None:
    """Arguments are checked against signatures; Yoke-supplied ones are locked."""
    errors = _errors(varchan_config, [override])
    if expected is None:
        assert errors == []
        return
    assert expected in _pairs(errors)
    assert hint in errors[_pairs(errors).index(expected)].hint


def test_missing_required_argument(varchan_config: dict) -> None:
    """A required constructor argument left out is ``missing``."""
    del varchan_config["model"]["args"]["default_vars"]
    errors = _errors(varchan_config)
    assert _pairs(errors) == [("model.args.default_vars", "missing")]
    assert errors[0].hint == "Add default_vars: <list[str]>."


def test_directives(varchan_config: dict) -> None:
    """``const`` must name a constant; ``series`` only fills filelist args."""
    errors = _errors(
        varchan_config,
        [
            "model.args.default_vars={const: CANONICAL_FIELD}",
            "data.train.mixture.0.args.npz_dir={series: [a]}",
            "data.train.mixture.0.args.file_prefix_list={series: []}",
        ],
    )
    pairs = _pairs(errors)
    assert ("model.args.default_vars.const", "unknown_name") in pairs
    assert ("data.train.mixture.0.args.npz_dir", "constraint") in pairs
    assert ("data.train.mixture.0.args.file_prefix_list.series", "type") in pairs
    const = errors[pairs.index(("model.args.default_vars.const", "unknown_name"))]
    assert "CANONICAL_FIELDS" in const.hint
    series = errors[pairs.index(("data.train.mixture.0.args.npz_dir", "constraint"))]
    assert "file_prefix_list" in series.hint


def test_from_pretrained_skips_model_args(varchan_config: dict) -> None:
    """With ``from_pretrained`` the checkpoint supplies the model args."""
    varchan_config["model"]["args"] = "from_pretrained"
    varchan_config["model"]["init"] = {"pretrained": "lsc.pth"}
    assert _errors(varchan_config) == []


# --- compatibility -------------------------------------------------------------


def test_dataset_epoch_contract_mismatch(valid_config: dict) -> None:
    """A dataset whose contract the epoch function does not consume."""
    errors = _errors(
        valid_config, ["training.epoch_fn=train_DDP_loderunner_multidataset_epoch"]
    )
    pairs = _pairs(errors)
    assert ("data.train.dataset", "incompatible") in pairs
    assert ("data.validation.dataset", "incompatible") in pairs
    err = errors[pairs.index(("data.train.dataset", "incompatible"))]
    assert "'array'" in err.message
    assert "train_DDP_array_epoch" in err.hint
    assert "CYL_2frame_canonical_DataSet" in err.hint


def test_model_family_mismatch(varchan_config: dict) -> None:
    """A model called differently from what the contract's datasteps do."""
    errors = _errors(varchan_config, ["model.name=SwiGLU_mlp", "model.args={}"])
    assert ("model.name", "incompatible") in _pairs(errors)
    err = errors[_pairs(errors).index(("model.name", "incompatible"))]
    assert "LodeRunnerViT" in err.hint


def test_loss_reduction_fix_is_suggested(valid_config: dict) -> None:
    """A scalar-reducing loss gets the reduction that fits as the hint."""
    errors = _errors(valid_config, ["loss.name=MSELoss", "loss.args={}"])
    assert _pairs(errors) == [("loss.args.reduction", "incompatible")]
    assert "returns scalar" in errors[0].message
    assert errors[0].hint == "Use reduction: none."


def test_loss_shape_mismatch_suggests_losses(varchan_config: dict) -> None:
    """A loss with no fitting reduction gets the losses that fit as the hint."""
    errors = _errors(varchan_config, ["loss.name=VectorLpLoss", "loss.args={}"])
    assert _pairs(errors) == [("loss.name", "incompatible")]
    assert errors[0].hint == "Losses that fit: LpLoss (reduction: none)."


def test_unknown_reduction(varchan_config: dict) -> None:
    """A reduction the loss does not have is a ``constraint`` error."""
    errors = _errors(varchan_config, ["loss.args.reduction=batch"])
    assert _pairs(errors) == [("loss.args.reduction", "constraint")]
    assert "'channel_mean'" in errors[0].hint


def test_mixture_members_share_contract(varchan_config: dict) -> None:
    """Mixture members with different contracts are reported."""
    member = {
        "weight": 1.0,
        "dataset": "TabularCSV_DataSet",
        "args": {"csv_path": "t.csv", "input_cols": ["a"], "target_cols": ["b"]},
    }
    varchan_config["data"]["train"]["mixture"].append(member)
    errors = _errors(varchan_config)
    assert ("data.train.mixture.1.dataset", "incompatible") in _pairs(errors)


def test_ema_and_grad_clip_support(valid_config: dict, varchan_config: dict) -> None:
    """EMA and clipping are only accepted by epoch functions that do them."""
    assert _errors(varchan_config) == []
    errors = _errors(valid_config, ["training.ema={}", "training.grad_clip=1.0"])
    assert _pairs(errors) == [
        ("training.ema", "incompatible"),
        ("training.grad_clip", "incompatible"),
    ]
    assert "training.ema: null" in errors[0].hint


# --- the train_DDP_loderunner_epoch variants -----------------------------------


@pytest.fixture
def pli_config(varchan_config: dict) -> dict:
    """Return a valid ``train_DDP_loderunner_epoch`` (``pli_2frame_lp``) config.

    Args:
        varchan_config (dict): The varchan fixture, reused for model and loss.

    Returns:
        dict: The config.
    """
    varchan_config["data"] = {
        "train": {
            "dataset": "LSC_rho2rho_temporal_2frame_DataSet",
            "args": {
                "LSC_NPZ_DIR": "/data/lsc/",
                "file_prefix_list": "train.txt",
                "max_timeIDX_offset": 2,
                "max_file_checks": 10,
                "hydro_fields": ["density_case", "density_throw"],
            },
        },
        "validation": {"like": "train", "set": {"args.file_prefix_list": "val.txt"}},
    }
    varchan_config["model"]["args"]["default_vars"] = ["density_case", "density_throw"]
    varchan_config["training"]["epoch_fn"] = "train_DDP_loderunner_epoch"
    varchan_config["training"]["epoch_args"] = {
        "dataset": "pli_2frame_lp",
        "channel_map": [0, 1],
    }
    varchan_config["training"]["batch_size"] = 8
    return varchan_config


def test_pli_config_is_valid(pli_config: dict) -> None:
    """The tag-selected 2-frame variant validates, with an array adapter arg."""
    assert _errors(pli_config) == []


def test_unknown_variant(pli_config: dict) -> None:
    """An unknown ``dataset`` tag lists the allowed tags."""
    errors = _errors(pli_config, ["training.epoch_args.dataset=pli2"])
    assert _pairs(errors) == [("training.epoch_args.dataset", "constraint")]
    assert "'pli_2frame_lp'" in errors[0].hint


def test_variant_contract_and_shape(pli_config: dict) -> None:
    """The default ``pli`` tag needs a 1-step dataset and an elementwise loss."""
    del pli_config["training"]["epoch_args"]["dataset"]
    pairs = _pairs(_errors(pli_config))
    assert ("data.train.dataset", "incompatible") in pairs
    assert ("loss.name", "incompatible") in pairs
    # LodeRunnerViT takes 2 frames; the 1-step contract feeds 1.
    assert ("model.args.num_input_frames", "incompatible") in pairs


def test_variant_requires_channel_map(pli_config: dict) -> None:
    """The ``pli`` tags need ``epoch_args.channel_map``."""
    del pli_config["training"]["epoch_args"]["channel_map"]
    errors = _errors(pli_config)
    assert _pairs(errors) == [("training.epoch_args.channel_map", "missing")]


def test_channel_map_in_range(pli_config: dict) -> None:
    """``channel_map`` must index into the model's ``default_vars``."""
    errors = _errors(pli_config, ["training.epoch_args.channel_map=[0, 2]"])
    assert _pairs(errors) == [("training.epoch_args.channel_map", "constraint")]
    assert "0 to 1" in errors[0].hint


# --- component constraints -------------------------------------------------------


def test_varchan_constraints(varchan_config: dict) -> None:
    """Varchan data needs batch size 1 and the canonical vocabulary."""
    errors = _errors(
        varchan_config,
        ["training.batch_size=2", "model.args.default_vars=[density_case]"],
    )
    assert _pairs(errors) == [
        ("training.batch_size", "constraint"),
        ("model.args.default_vars", "constraint"),
    ]
    assert errors[1].hint == "Use default_vars: {const: CANONICAL_FIELDS}."


def test_vit_head_dims(varchan_config: dict) -> None:
    """``embed_dim`` must equal heads times head dim; the hint gives the value."""
    errors = _errors(varchan_config, ["model.args.attention_head_dim=32"])
    assert _pairs(errors) == [("model.args.attention_head_dim", "constraint")]
    assert errors[0].hint.endswith("= 64.")


def test_vit_frames(varchan_config: dict) -> None:
    """``num_input_frames`` must be 1 or 2 and match the contract."""
    errors = _errors(varchan_config, ["model.args.num_input_frames=3"])
    assert _pairs(errors) == [("model.args.num_input_frames", "constraint")]
    errors = _errors(varchan_config, ["model.args.num_input_frames=1"])
    assert _pairs(errors) == [("model.args.num_input_frames", "incompatible")]
    assert "num_input_frames: 2" in errors[0].hint


def test_vit_default_frames_checked(varchan_config: dict) -> None:
    """Constraints see filled defaults: leaving out frames means 1."""
    del varchan_config["model"]["args"]["num_input_frames"]
    errors = _errors(varchan_config)
    assert _pairs(errors) == [("model.args.num_input_frames", "incompatible")]


def test_tabular_constraints(valid_config: dict) -> None:
    """Model sizes must match the column lists; the fold must be in range."""
    errors = _errors(valid_config, ["model.args.input_dim=3", "data.train.args.fold=5"])
    assert _pairs(errors) == [
        ("model.args.input_dim", "constraint"),
        ("data.train.args.fold", "constraint"),
        ("data.validation.args.fold", "constraint"),
    ]
    assert errors[0].hint == "Set model.args.input_dim: 2."
