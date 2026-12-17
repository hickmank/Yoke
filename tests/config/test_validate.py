"""Tests for :mod:`yoke.config.validate` and :mod:`yoke.config.errors`."""

from pathlib import Path
from typing import Literal

import numpy as np
import pytest

from yoke.config import ERROR_CODES, ConfigError, check_call_args, load, validate
from yoke.config.errors import suggest
from yoke.config.validate import is_directive


def _pairs(errors: list[ConfigError]) -> list[tuple[str, str]]:
    """Return ``(path, code)`` pairs for a list of errors.

    Args:
        errors (list[ConfigError]): The errors.

    Returns:
        list[tuple[str, str]]: One pair per error, in order.
    """
    return [(err.path, err.code) for err in errors]


def _errors(cfg: dict) -> list[ConfigError]:
    """Load a config dict and validate it.

    Args:
        cfg (dict): The config.

    Returns:
        list[ConfigError]: The validation errors.
    """
    return validate(load(cfg))


# --- ConfigError --------------------------------------------------------------


def test_config_error_to_dict_and_str() -> None:
    """Errors serialize to JSON-ready dicts and format as one line."""
    err = ConfigError("model.args.x", "type", "Bad.", "Expected: int.")
    assert err.to_dict() == {
        "path": "model.args.x",
        "code": "type",
        "message": "Bad.",
        "hint": "Expected: int.",
    }
    assert str(err) == "model.args.x: [type] Bad. Hint: Expected: int."
    assert str(ConfigError("", "missing", "Gone.")) == "<config>: [missing] Gone."


def test_config_error_rejects_unknown_code() -> None:
    """Only the documented codes are accepted."""
    with pytest.raises(ValueError, match="Unknown ConfigError code"):
        ConfigError("x", "bogus", "msg")
    assert "unknown_name" in ERROR_CODES


def test_suggest() -> None:
    """Hints name close matches first, then all allowed values."""
    assert suggest("embd_dim", ["embed_dim", "depth"], "arguments") == (
        "Did you mean 'embed_dim'? Allowed arguments: depth, embed_dim."
    )
    assert suggest("zzz", ["a", "b"]) == "Allowed values: a, b."
    assert suggest("x", []) == ""


# --- structure ---------------------------------------------------------------


def test_valid_config_has_no_errors(valid_config: dict) -> None:
    """The shared fixture is structurally valid."""
    assert _errors(valid_config) == []


def test_validate_accepts_plain_mapping(valid_config: dict) -> None:
    """``validate`` takes a mapping as well as a ``ResolvedConfig``."""
    assert validate(load(valid_config).data) == []
    assert _pairs(validate([1, 2])) == [("", "type")]


def test_errors_are_all_collected(valid_config: dict) -> None:
    """One pass reports every problem, in config order."""
    valid_config["yoke_config"] = 2
    valid_config["modle"] = valid_config.pop("model")
    valid_config["training"]["batch_size"] = 0
    valid_config["training"]["epochs"]["totl"] = 3
    del valid_config["training"]["batches"]["val"]
    assert _pairs(_errors(valid_config)) == [
        ("yoke_config", "constraint"),
        ("training.batch_size", "constraint"),
        ("training.epochs.totl", "unknown_key"),
        ("training.batches.val", "missing"),
        ("modle", "unknown_key"),
        ("model", "missing"),
    ]


def test_unknown_key_hint(valid_config: dict) -> None:
    """Unknown keys get a did-you-mean hint and the allowed keys."""
    valid_config["training"]["optimiser"] = valid_config["training"].pop("optimizer")
    errors = _errors(valid_config)
    assert _pairs(errors) == [
        ("training.optimiser", "unknown_key"),
        ("training.optimizer", "missing"),
    ]
    assert errors[0].hint.startswith("Did you mean 'optimizer'?")
    assert errors[1].hint == "Add optimizer: <map>."


@pytest.mark.parametrize(
    ("dotted", "value", "code", "hint"),
    [
        ("training.batch_size", "four", "type", "Expected: int."),
        ("training.batch_size", True, "type", "Expected: int."),
        ("training.batch_size", 2.0, "type", "Expected: int."),
        ("training.grad_clip", "big", "type", "Expected: number or null."),
        ("training.grad_clip", -1.0, "constraint", "Use a value >= 0."),
        ("execution.device_type", "gpu", "constraint", "'cuda', 'cpu'"),
        ("execution.num_workers", -1, "constraint", ">= 0"),
        ("model.init.method", "lora", "constraint", "'full'"),
        ("training.ema.power", "x", "type", "Expected: number."),
        ("training.scheduler.name", 3, "type", "Expected: str."),
        ("description", ["a"], "type", "Expected: str."),
    ],
)
def test_value_errors(
    valid_config: dict, dotted: str, value: object, code: str, hint: str
) -> None:
    """Type, range, and choice violations are reported with hints."""
    # Give the nullable blocks a body so the override has somewhere to land.
    valid_config["training"]["ema"] = {}
    valid_config["training"]["scheduler"] = {"name": "CosineWithWarmupScheduler"}
    # ``repr`` gives YAML that parses back to the same Python value.
    errors = validate(load(valid_config, [f"{dotted}={value!r}"]))
    # The array epoch rejects the EMA block above; look for the targeted error.
    matching = [e for e in errors if (e.path, e.code) == (dotted, code)]
    assert len(matching) == 1, _pairs(errors)
    assert hint in matching[0].hint


def test_number_accepts_int(valid_config: dict) -> None:
    """A ``number`` key accepts an int, and nullable blocks accept a body."""
    valid_config["training"]["grad_clip"] = 1
    valid_config["training"]["ema"] = {"max_decay": 1, "update_after_step": 10}
    sched = {"name": "CosineWithWarmupScheduler", "args": {}}
    valid_config["training"]["scheduler"] = sched
    # The array epoch supports neither EMA nor clipping; only that is reported.
    assert _pairs(_errors(valid_config)) == [
        ("training.ema", "incompatible"),
        ("training.grad_clip", "incompatible"),
    ]


def test_optional_sections_may_be_absent(valid_config: dict) -> None:
    """``description``, ``execution``, and the nullable blocks are optional."""
    for key in ("description", "execution"):
        del valid_config[key]
    for key in ("scheduler", "ema", "grad_clip"):
        del valid_config["training"][key]
    assert _errors(valid_config) == []


def test_component_blocks_need_name(valid_config: dict) -> None:
    """``loss`` and ``optimizer`` blocks require ``name``."""
    valid_config["loss"] = {"args": {}}
    valid_config["training"]["optimizer"] = {"name": "AdamW", "argz": {}}
    assert _pairs(_errors(valid_config)) == [
        ("loss.name", "missing"),
        ("training.optimizer.argz", "unknown_key"),
    ]


def test_epochs_cycle_le_total(valid_config: dict) -> None:
    """``epochs.cycle`` may not exceed ``epochs.total``."""
    valid_config["training"]["epochs"] = {"total": 2, "cycle": 3}
    errors = _errors(valid_config)
    assert _pairs(errors) == [("training.epochs.cycle", "constraint")]
    assert "cycle <= total" in errors[0].hint


# --- dataset specs -----------------------------------------------------------


_TABLE = {"csv_path": "t.csv", "input_cols": ["a", "b"], "target_cols": ["c"]}


def _mixture(*weights: float) -> dict:
    """Build a mixture dataset spec with the given member weights.

    Args:
        *weights (float): One weight per member.

    Returns:
        dict: The spec.
    """
    return {
        "mixture": [
            {"weight": w, "dataset": "TabularCSV_DataSet", "args": dict(_TABLE)}
            for w in weights
        ],
        "length": 100,
    }


def _structural(errors: list[ConfigError]) -> list[ConfigError]:
    """Drop errors about component names and args, keeping structure errors.

    Args:
        errors (list[ConfigError]): Validation errors.

    Returns:
        list[ConfigError]: Errors not under an ``args`` path and not
            ``unknown_name``.
    """
    return [e for e in errors if e.code != "unknown_name" and ".args" not in e.path]


def test_weight_zero_member_is_allowed(valid_config: dict) -> None:
    """A weight-0 member is valid while another member has weight > 0."""
    valid_config["data"]["train"] = _mixture(0.0, 1.0)
    valid_config["data"]["validation"] = {"like": "train"}
    assert _errors(valid_config) == []


def test_mixture_is_valid(valid_config: dict) -> None:
    """A weighted mixture is an accepted dataset spec."""
    valid_config["data"]["train"] = _mixture(1.0, 2)
    valid_config["data"]["validation"] = {"like": "train"}
    assert _errors(valid_config) == []


@pytest.mark.parametrize(
    ("spec", "expected", "hint"),
    [
        (_mixture(), [("data.train.mixture", "constraint")], "Add a member"),
        (_mixture(0.0), [("data.train.mixture", "constraint")], "weight > 0"),
        (
            _mixture(1.0, -1.0),
            [("data.train.mixture.1.weight", "constraint")],
            "leaves the member out",
        ),
        (
            {"mixture": [{"dataset": "D"}]},
            [("data.train.mixture.0.weight", "missing")],
            "Add weight",
        ),
        ({"mixture": ["D"]}, [("data.train.mixture.0", "type")], "weight"),
        ({"mixture": "D"}, [("data.train.mixture", "type")], "list"),
        (
            {"mixture": [], "dataset": "D"},
            [
                ("data.train.dataset", "unknown_key"),
                ("data.train.mixture", "constraint"),
            ],
            "Allowed keys: length, mixture.",
        ),
        ({"args": {}}, [("data.train.dataset", "missing")], "Add dataset"),
        ({"dataset": "D", "length": 3}, [("data.train.length", "unknown_key")], ""),
    ],
)
def test_dataset_spec_errors(
    valid_config: dict, spec: dict, expected: list, hint: str
) -> None:
    """Malformed dataset and mixture specs are reported per member."""
    valid_config["data"]["train"] = spec
    valid_config["data"]["validation"] = {"dataset": "D"}
    errors = _structural(_errors(valid_config))
    assert _pairs(errors) == expected
    assert hint in errors[0].hint


# --- model block --------------------------------------------------------------


def test_from_pretrained(valid_config: dict) -> None:
    """``model.args: from_pretrained`` with a checkpoint is valid."""
    valid_config["model"]["args"] = "from_pretrained"
    valid_config["model"]["init"] = {"pretrained": "m.pth", "method": "full"}
    assert _errors(valid_config) == []


@pytest.mark.parametrize(
    ("model", "expected", "hint"),
    [
        (
            {"name": "SwiGLU_mlp", "args": "from_pretrained"},
            [("model.init.pretrained", "missing")],
            "Add model.init.pretrained",
        ),
        (
            {"name": "SwiGLU_mlp", "args": "from_checkpoint"},
            [("model.args", "constraint")],
            "'from_pretrained'",
        ),
        (
            {
                "name": "SwiGLU_mlp",
                "args": {"input_dim": 2, "output_dim": 1},
                "init": {"pretrained": "m.pth", "trainable": ["head"]},
            },
            [("model.init.trainable", "constraint")],
            "all parameters",
        ),
    ],
)
def test_model_errors(
    valid_config: dict, model: dict, expected: list, hint: str
) -> None:
    """``model.args`` and ``model.init`` rules are enforced."""
    valid_config["model"] = model
    errors = _errors(valid_config)
    assert _pairs(errors) == expected
    assert hint in errors[0].hint


# --- check_call_args ---------------------------------------------------------


def _target(
    width: int,
    act: Literal["gelu", "relu"] = "gelu",
    dims: tuple[int, int] = (1, 2),
    names: list[str] | None = None,
    lr: float = 1e-3,
    path: str | Path = ".",
    flag: bool = False,
    table: np.ndarray | None = None,
    scale: int = None,  # A sloppy ``None`` default, common in Yoke.
) -> None:
    """Accept a spread of annotated arguments for the signature checks.

    Args:
        width (int): Required int.
        act (Literal): Choice.
        dims (tuple[int, int]): Fixed-length tuple.
        names (list[str] | None): Optional list.
        lr (float): Float.
        path (str | Path): Path-like.
        flag (bool): Bool.
        table (np.ndarray | None): Uncheckable type.
        scale (int): Int with a ``None`` default.
    """


class _Component:
    """A class whose ``__init__`` is checked."""

    def __init__(self, params: object, size: int, *args: int, **extra: int) -> None:
        """Accept a supplied argument, a required int, and any extras.

        Args:
            params (object): Supplied by Yoke.
            size (int): Required.
            *args (int): Ignored.
            **extra (int): Anything else.
        """


def test_call_args_valid() -> None:
    """Matching arguments, lists for tuples, ints for floats all pass."""
    args = {
        "width": 3,
        "act": "relu",
        "dims": [4, 5],
        "names": ["a"],
        "lr": 1,
        "path": "/x",
        "flag": True,
        "table": [[1, 2]],
        "scale": None,
    }
    assert check_call_args("model.args", _target, args) == []
    assert check_call_args("model.args", _target, {"width": {"const": "X"}}) == []
    assert check_call_args("m", _target, {"width": 1, "names": None}) == []


@pytest.mark.parametrize(
    ("args", "expected", "hint"),
    [
        ({}, [("m.width", "missing")], "Add width: <int>."),
        ({"width": 1, "widht": 2}, [("m.widht", "unknown_arg")], "'width'"),
        ({"width": "3"}, [("m.width", "type")], "Expected: int."),
        ({"width": True}, [("m.width", "type")], "Expected: int."),
        ({"width": 1, "act": "tanh"}, [("m.act", "type")], "'gelu', 'relu'"),
        ({"width": 1, "dims": [1, 2, 3]}, [("m.dims", "type")], "tuple"),
        ({"width": 1, "dims": "12"}, [("m.dims", "type")], "Lists stand in"),
        ({"width": 1, "names": [1]}, [("m.names", "type")], "list[str]"),
        ({"width": 1, "flag": 1}, [("m.flag", "type")], "Expected: bool."),
        ({"width": 1, "path": 3}, [("m.path", "type")], "Expected:"),
    ],
)
def test_call_args_errors(args: dict, expected: list, hint: str) -> None:
    """Unknown, missing, and mistyped arguments are reported with hints."""
    errors = check_call_args("m", _target, args)
    assert _pairs(errors) == expected
    assert hint in errors[0].hint


def test_call_args_on_class_with_supplied() -> None:
    """Classes check ``__init__``; supplied args count as present but are locked."""
    assert (
        check_call_args("o", _Component, {"size": 2, "other": 1}, supplied=["params"])
        == []
    )
    errors = check_call_args("o", _Component, {"params": 1}, supplied=["params"])
    assert _pairs(errors) == [("o.params", "unknown_arg"), ("o.size", "missing")]
    assert "supplied by Yoke" in errors[0].message


def test_call_args_ignore() -> None:
    """Ignored parameters are neither required nor accepted."""
    errors = check_call_args("m", _target, {"width": 1}, ignore=["width"])
    assert _pairs(errors) == [("m.width", "unknown_arg")]


def test_is_directive() -> None:
    """Only single-key ``series``/``const`` mappings are directives."""
    assert is_directive({"series": ["a"]})
    assert is_directive({"const": "CANONICAL_FIELDS"})
    assert not is_directive({"series": ["a"], "x": 1})
    assert not is_directive({"other": 1})
    assert not is_directive(["series"])
