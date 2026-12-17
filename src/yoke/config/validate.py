"""Validate a Yoke training config without building anything.

:func:`validate` collects **all** problems in a config and returns them as
:class:`~yoke.config.errors.ConfigError` objects, so an agent can fix them in
one pass. It does no torch work and reads no data.

This module holds the checks that need no component registry:

- **structure**: the known sections and keys, their value types and ranges,
  and the schema version (the :data:`SCHEMA` table below);
- **cross-field rules** inside the config, such as ``epochs.cycle <=
  epochs.total``;
- **call arguments**: :func:`check_call_args` checks a mapping of keyword
  arguments against a callable's signature and type hints. The registry uses it
  to check each component's ``args``.
"""

import inspect
import os
import types
import typing
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from yoke.config.errors import ConfigError, suggest
from yoke.config.loader import SCHEMA_VERSION, ResolvedConfig

#: Single-key mappings with these keys are *directives*, not literal values:
#: ``{series: [...]}`` (inline filelist) and ``{const: NAME}`` (named constant).
#: The registry expands them, so argument type checks skip them.
DIRECTIVE_KEYS = ("series", "const")

#: The value of ``model.args`` that takes the args from the pretrained checkpoint.
FROM_PRETRAINED = "from_pretrained"


@dataclass(frozen=True)
class Key:
    """Schema entry for one config key.

    Args:
        types (tuple[str, ...]): Accepted value types: ``"int"``, ``"number"``,
            ``"str"``, ``"bool"``, ``"null"``, ``"map"``, or ``"list"``.
        required (bool): Whether the key must be present.
        minimum (float | None): Smallest allowed number, if any.
        choices (tuple | None): Allowed values, if restricted.
        children (Mapping[str, Key] | None): For a ``"map"``, the keys it may
            hold. ``None`` means any keys (free-form ``args``).
        doc (str): One-line description, used for the JSON Schema.
    """

    types: tuple[str, ...]
    required: bool = False
    minimum: float | None = None
    choices: tuple | None = None
    children: Mapping[str, "Key"] | None = None
    doc: str = ""


def _component(doc: str, required: bool = True) -> Key:
    """Return the schema for a ``{name: ..., args: {...}}`` component block.

    Args:
        doc (str): Description of the block.
        required (bool): Whether the block must be present.

    Returns:
        Key: The schema entry.
    """
    return Key(
        ("map",),
        required=required,
        doc=doc,
        children={
            "name": Key(("str",), required=True, doc="Registered component name."),
            "args": Key(("map",), doc="Keyword arguments for the component."),
        },
    )


#: Schema of a dataset spec that is neither a mixture nor ``like``. A mixture
#: spec is checked by :func:`_check_dataset_spec`.
_DATASET_KEYS = {
    "dataset": Key(("str",), required=True, doc="Registered dataset name."),
    "args": Key(("map",), doc="Dataset constructor arguments."),
}

_MIXTURE_MEMBER_KEYS = {
    "weight": Key(("number",), required=True, doc="Positive sampling weight."),
    **_DATASET_KEYS,
}

_MIXTURE_KEYS = {
    "mixture": Key(("list",), required=True, doc="Weighted dataset members."),
    "length": Key(("int",), minimum=1, doc="Nominal length of the mixture."),
}

#: The v1 config schema. Dataset specs, ``model.args``, and nullable blocks are
#: further checked by :func:`validate`.
SCHEMA: dict[str, Key] = {
    "yoke_config": Key(
        ("int",), required=True, choices=(SCHEMA_VERSION,), doc="Schema version."
    ),
    "description": Key(("str",), doc="Free-text description of the run."),
    "data": Key(
        ("map",),
        required=True,
        doc="Training and validation datasets.",
        children={
            "train": Key(("map",), required=True, doc="Training dataset spec."),
            "validation": Key(("map",), required=True, doc="Validation dataset spec."),
        },
    ),
    "model": Key(
        ("map",),
        required=True,
        doc="The model to train.",
        children={
            "name": Key(("str",), required=True, doc="Registered model name."),
            "args": Key(
                ("map", "str"),
                doc="Constructor arguments, or 'from_pretrained'.",
            ),
            "init": Key(
                ("map",),
                doc="How to initialize the weights.",
                children={
                    "pretrained": Key(("str",), doc="Checkpoint to load weights from."),
                    "method": Key(("str",), choices=("full",), doc="Fine-tune method."),
                    "trainable": Key(
                        ("list",), doc="Reserved: trainable parameter prefixes."
                    ),
                },
            ),
        },
    ),
    "loss": _component("The loss function."),
    "training": Key(
        ("map",),
        required=True,
        doc="Optimization settings.",
        children={
            "epoch_fn": Key(("str",), required=True, doc="Registered epoch function."),
            "epoch_args": Key(("map",), doc="Extra epoch-function arguments."),
            "optimizer": _component("The optimizer."),
            "scheduler": Key(
                ("map", "null"),
                doc="The LR scheduler, or null for none.",
                children=_component("").children,
            ),
            "ema": Key(
                ("map", "null"),
                doc="Warmup EMA of the weights, or null for none.",
                children={
                    "max_decay": Key(("number",), minimum=0),
                    "inv_gamma": Key(("number",), minimum=0),
                    "power": Key(("number",), minimum=0),
                    "update_after_step": Key(("int",), minimum=0),
                },
            ),
            "grad_clip": Key(
                ("number", "null"), minimum=0, doc="Gradient-norm clip, or null."
            ),
            "batch_size": Key(("int",), required=True, minimum=1),
            "epochs": Key(
                ("map",),
                required=True,
                children={
                    "total": Key(("int",), required=True, minimum=1),
                    "cycle": Key(
                        ("int",), minimum=1, doc="Epochs per job; defaults to total."
                    ),
                },
            ),
            "batches": Key(
                ("map",),
                required=True,
                children={
                    "train": Key(("int",), required=True, minimum=1),
                    "val": Key(("int",), required=True, minimum=1),
                    "train_per_val": Key(("int",), required=True, minimum=1),
                },
            ),
        },
    ),
    "execution": Key(
        ("map",),
        doc="Operator-owned execution settings.",
        children={
            "device_type": Key(("str",), choices=("cuda", "cpu")),
            "num_workers": Key(("int",), minimum=0),
        },
    ),
}


def validate(cfg: ResolvedConfig | Mapping[str, Any]) -> list[ConfigError]:
    """Check a loaded config's structure and return every problem found.

    Args:
        cfg (ResolvedConfig | Mapping[str, Any]): The config, as returned by
            :func:`yoke.config.loader.load` or as a plain mapping.

    Returns:
        list[ConfigError]: The problems, in config order. Empty if valid.
    """
    data = cfg.data if isinstance(cfg, ResolvedConfig) else cfg
    errors: list[ConfigError] = []
    if not isinstance(data, Mapping):
        errors.append(
            ConfigError("", "type", "A config must be a mapping.", "Expected: map.")
        )
        return errors
    _check_mapping(data, SCHEMA, "", errors)

    splits = data.get("data")
    if isinstance(splits, Mapping):
        for name in ("train", "validation"):
            if isinstance(splits.get(name), Mapping):
                _check_dataset_spec(splits[name], f"data.{name}", errors)
    if isinstance(data.get("model"), Mapping):
        _check_model(data["model"], errors)
    training = data.get("training")
    if isinstance(training, Mapping) and isinstance(training.get("epochs"), Mapping):
        _check_epochs(training["epochs"], errors)
    return errors


def check_call_args(
    path: str,
    target: Callable[..., Any],
    args: Mapping[str, Any],
    *,
    supplied: Sequence[str] = (),
    ignore: Sequence[str] = (),
) -> list[ConfigError]:
    """Check keyword arguments against a callable's signature and type hints.

    Reports arguments the callable does not accept (``unknown_arg``), required
    arguments that are absent (``missing``), and values whose type does not
    match the annotation (``type``). Annotations it cannot check, such as
    ``np.ndarray`` or a class, are skipped, as are directive values
    (:data:`DIRECTIVE_KEYS`).

    Args:
        path (str): Dotted path of ``args`` in the config, for error paths.
        target (Callable[..., Any]): The function or class to call. For a class,
            ``__init__`` is checked.
        args (Mapping[str, Any]): The keyword arguments from the config.
        supplied (Sequence[str]): Arguments Yoke passes itself, such as an
            optimizer's ``params``. They count as present and may not be set.
        ignore (Sequence[str]): Parameters to leave out entirely, for example
            those filled by an adapter.

    Returns:
        list[ConfigError]: The problems found.
    """
    errors: list[ConfigError] = []
    params = _parameters(target)
    hints = _type_hints(target)
    accepts_any = any(p.kind is p.VAR_KEYWORD for p in params.values())
    named = {
        name: p
        for name, p in params.items()
        if p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD) and name not in ignore
    }
    label = getattr(target, "__qualname__", repr(target))

    for key, value in args.items():
        where = f"{path}.{key}"
        if key in supplied:
            errors.append(
                ConfigError(
                    where,
                    "unknown_arg",
                    f"{key!r} is supplied by Yoke and cannot be set in the config.",
                    "Remove it.",
                )
            )
            continue
        if key not in named:
            if not accepts_any:
                errors.append(
                    ConfigError(
                        where,
                        "unknown_arg",
                        f"{label} has no argument {key!r}.",
                        suggest(key, set(named) - set(supplied), "arguments"),
                    )
                )
            continue
        param = named[key]
        expected = hints.get(key, param.annotation)
        if value is None and param.default is None:
            continue  # ``x: int = None`` style defaults accept null.
        if _matches(value, expected) is False:
            errors.append(
                ConfigError(
                    where,
                    "type",
                    f"{label} argument {key!r} expects {_describe(expected)}, got "
                    f"{type(value).__name__} {value!r}.",
                    _type_hint(expected),
                )
            )

    for name, param in named.items():
        if param.default is param.empty and name not in args and name not in supplied:
            errors.append(
                ConfigError(
                    f"{path}.{name}",
                    "missing",
                    f"{label} requires argument {name!r}.",
                    f"Add {name}: <{_describe(hints.get(name, param.annotation))}>.",
                )
            )
    return errors


def is_directive(value: object) -> bool:
    """Return whether ``value`` is a directive such as ``{series: [...]}``.

    Args:
        value (Any): A config value.

    Returns:
        bool: ``True`` for a one-key mapping whose key is in
            :data:`DIRECTIVE_KEYS`.
    """
    return (
        isinstance(value, Mapping)
        and len(value) == 1
        and (next(iter(value)) in DIRECTIVE_KEYS)
    )


def _parameters(target: Callable[..., Any]) -> dict[str, inspect.Parameter]:
    """Return a callable's parameters, without ``self`` for classes.

    Args:
        target (Callable[..., Any]): Function or class.

    Returns:
        dict[str, inspect.Parameter]: Parameters by name.
    """
    return dict(inspect.signature(target).parameters)


def _type_hints(target: Callable[..., Any]) -> dict[str, Any]:
    """Return resolved type hints for a function or a class's ``__init__``.

    Args:
        target (Callable[..., Any]): Function or class.

    Returns:
        dict[str, Any]: Hints by parameter name. Empty if they cannot be
            resolved, in which case raw annotations are used instead.
    """
    func = target.__init__ if inspect.isclass(target) else target
    try:
        return typing.get_type_hints(func)
    except Exception:  # Unresolvable forward references: fall back to raw.
        return {}


def _matches(value: object, expected: object) -> bool | None:
    """Decide whether a config value fits a type annotation.

    Args:
        value (Any): The value, using only YAML/JSON types.
        expected (Any): The annotation.

    Returns:
        bool | None: ``True`` or ``False`` if the annotation can be checked,
            ``None`` if it cannot (unknown types, ``Any``, directives).
    """
    if expected is inspect.Parameter.empty or expected is Any or is_directive(value):
        return None
    if expected is None or expected is type(None):
        return value is None
    origin = typing.get_origin(expected)
    if origin in (typing.Union, types.UnionType):
        results = [_matches(value, arm) for arm in typing.get_args(expected)]
        if any(r is True for r in results):
            return True
        return False if all(r is False for r in results) else None
    if origin is typing.Literal:
        return value in typing.get_args(expected)
    if expected is bool:
        return isinstance(value, bool)
    if expected is int:
        return isinstance(value, int) and not isinstance(value, bool)
    if expected is float:
        return isinstance(value, int | float) and not isinstance(value, bool)
    if expected is str:
        return isinstance(value, str)
    if expected in (Path, os.PathLike) or origin is os.PathLike:
        return isinstance(value, str)
    if expected in (dict, Mapping) or origin in (dict, Mapping):
        return isinstance(value, Mapping)
    sequence_types = (list, tuple, Sequence)
    if expected in sequence_types or origin in sequence_types:
        # YAML has no tuples: lists stand in for tuples and the registry's
        # adapters convert them. Strings are not accepted as sequences.
        if not isinstance(value, list):
            return False
        return _matches_items(value, expected, origin)
    return None


def _matches_items(value: list, expected: object, origin: object) -> bool | None:
    """Check the items of a list against a sequence annotation.

    Args:
        value (list): The list from the config.
        expected (Any): A ``list[T]``, ``tuple[...]``, or ``Sequence[T]`` hint.
        origin (Any): ``typing.get_origin(expected)``.

    Returns:
        bool | None: As for :func:`_matches`.
    """
    item_types = typing.get_args(expected)
    if not item_types:
        return True
    if origin is tuple and not (len(item_types) == 2 and item_types[1] is ...):
        if len(value) != len(item_types):
            return False
        pairs = list(zip(value, item_types, strict=True))
    else:
        pairs = [(item, item_types[0]) for item in value]
    results = [_matches(item, item_type) for item, item_type in pairs]
    if any(r is False for r in results):
        return False
    return True if all(r is True for r in results) else None


def _describe(expected: object) -> str:
    """Render an annotation as short text for messages.

    Args:
        expected (Any): The annotation.

    Returns:
        str: For example ``int``, ``list[str]``, or ``'abs' | 'rel'``.
    """
    if expected is inspect.Parameter.empty:
        return "a value"
    if typing.get_origin(expected) is typing.Literal:
        return " | ".join(repr(arg) for arg in typing.get_args(expected))
    if isinstance(expected, type):
        return expected.__name__
    return str(expected).replace("typing.", "")


def _type_hint(expected: object) -> str:
    """Return the fix-it hint for a ``type`` error.

    Args:
        expected (Any): The annotation the value failed.

    Returns:
        str: The hint text.
    """
    if typing.get_origin(expected) is typing.Literal:
        choices = ", ".join(repr(arg) for arg in typing.get_args(expected))
        return f"Allowed values: {choices}."
    return f"Expected: {_describe(expected)}. Lists stand in for tuples."


def _type_name(value: object) -> str:
    """Return the schema type name of a YAML/JSON value.

    Args:
        value (Any): The value.

    Returns:
        str: ``"null"``, ``"bool"``, ``"int"``, ``"number"``, ``"str"``,
            ``"list"``, ``"map"``, or the Python type name.
    """
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int):
        return "int"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "str"
    if isinstance(value, list):
        return "list"
    if isinstance(value, Mapping):
        return "map"
    return type(value).__name__


def _check_mapping(
    node: Mapping[str, Any],
    schema: Mapping[str, Key],
    path: str,
    errors: list[ConfigError],
) -> None:
    """Check a mapping's keys and each value against ``schema``.

    Args:
        node (Mapping[str, Any]): The mapping.
        schema (Mapping[str, Key]): Its allowed keys.
        path (str): Dotted path of ``node`` ("" for the root).
        errors (list[ConfigError]): Collector for problems found.
    """
    prefix = f"{path}." if path else ""
    for key, value in node.items():
        if key not in schema:
            errors.append(
                ConfigError(
                    f"{prefix}{key}",
                    "unknown_key",
                    f"Unknown key {key!r}" + (f" in {path!r}." if path else "."),
                    suggest(str(key), schema, "keys"),
                )
            )
            continue
        _check_value(value, schema[key], f"{prefix}{key}", errors)
    for key, spec in schema.items():
        if spec.required and key not in node:
            errors.append(
                ConfigError(
                    f"{prefix}{key}",
                    "missing",
                    f"Required key {key!r} is missing"
                    + (f" from {path!r}." if path else "."),
                    f"Add {key}: <{' or '.join(spec.types)}>.",
                )
            )


def _check_value(value: object, spec: Key, path: str, errors: list[ConfigError]) -> None:
    """Check one value's type, range, and children against its schema entry.

    Args:
        value (Any): The value.
        spec (Key): Its schema entry.
        path (str): Dotted path of the value.
        errors (list[ConfigError]): Collector for problems found.
    """
    kind = _type_name(value)
    accepted = set(spec.types)
    if "number" in accepted:
        accepted.add("int")  # An int is a valid number.
    if kind not in accepted:
        errors.append(
            ConfigError(
                path,
                "type",
                f"Expected {' or '.join(spec.types)}, got {kind} {value!r}.",
                f"Expected: {' or '.join(spec.types)}.",
            )
        )
        return
    if spec.choices is not None and value not in spec.choices:
        choices = ", ".join(repr(choice) for choice in spec.choices)
        errors.append(
            ConfigError(
                path,
                "constraint",
                f"Value {value!r} is not allowed.",
                f"Allowed values: {choices}.",
            )
        )
    if spec.minimum is not None and kind in ("int", "number"):
        if value < spec.minimum:
            errors.append(
                ConfigError(
                    path,
                    "constraint",
                    f"Value {value!r} is below the minimum {spec.minimum}.",
                    f"Use a value >= {spec.minimum}.",
                )
            )
    if kind == "map" and spec.children is not None:
        _check_mapping(value, spec.children, path, errors)


def _check_dataset_spec(
    spec: Mapping[str, Any], path: str, errors: list[ConfigError]
) -> None:
    """Check a dataset spec: either a single dataset or a weighted mixture.

    Args:
        spec (Mapping[str, Any]): The split's spec.
        path (str): Dotted path of the spec.
        errors (list[ConfigError]): Collector for problems found.
    """
    if "mixture" not in spec:
        _check_mapping(spec, _DATASET_KEYS, path, errors)
        return
    _check_mapping(spec, _MIXTURE_KEYS, path, errors)
    members = spec["mixture"]
    if not isinstance(members, list):
        return  # Already reported as a type error.
    if not members:
        errors.append(
            ConfigError(
                f"{path}.mixture",
                "constraint",
                "A mixture needs at least one member.",
                "Add a member: {weight: 1.0, dataset: <name>, args: {...}}.",
            )
        )
    for index, member in enumerate(members):
        where = f"{path}.mixture.{index}"
        if not isinstance(member, Mapping):
            errors.append(
                ConfigError(
                    where,
                    "type",
                    f"Expected map, got {_type_name(member)} {member!r}.",
                    "Expected: {weight: <number>, dataset: <name>, args: {...}}.",
                )
            )
            continue
        _check_mapping(member, _MIXTURE_MEMBER_KEYS, where, errors)
        weight = member.get("weight")
        if _type_name(weight) in ("int", "number") and weight <= 0:
            # MixedDataSet rejects zero weights; leaving the member out is the
            # way to drop a dataset.
            errors.append(
                ConfigError(
                    f"{where}.weight",
                    "constraint",
                    "Mixture weights must be positive.",
                    "Remove the member instead of giving it weight 0.",
                )
            )


def _check_model(model: Mapping[str, Any], errors: list[ConfigError]) -> None:
    """Check the rules tying ``model.args`` to ``model.init``.

    Args:
        model (Mapping[str, Any]): The ``model`` block.
        errors (list[ConfigError]): Collector for problems found.
    """
    args = model.get("args")
    init = model.get("init") if isinstance(model.get("init"), Mapping) else {}
    if isinstance(args, str):
        if args != FROM_PRETRAINED:
            errors.append(
                ConfigError(
                    "model.args",
                    "constraint",
                    f"model.args must be a mapping or {FROM_PRETRAINED!r}, not "
                    f"{args!r}.",
                    f"Allowed values: {FROM_PRETRAINED!r} or a mapping.",
                )
            )
        elif "pretrained" not in init:
            errors.append(
                ConfigError(
                    "model.init.pretrained",
                    "missing",
                    f"model.args: {FROM_PRETRAINED} needs a pretrained checkpoint.",
                    "Add model.init.pretrained: <path to .pth>.",
                )
            )
    if "trainable" in init:
        errors.append(
            ConfigError(
                "model.init.trainable",
                "constraint",
                "model.init.trainable is reserved and not supported in v1.",
                "Remove it; all parameters are trained.",
            )
        )


def _check_epochs(epochs: Mapping[str, Any], errors: list[ConfigError]) -> None:
    """Check that ``training.epochs.cycle`` does not exceed ``total``.

    Args:
        epochs (Mapping[str, Any]): The ``training.epochs`` block.
        errors (list[ConfigError]): Collector for problems found.
    """
    total, cycle = epochs.get("total"), epochs.get("cycle")
    if _type_name(total) == "int" and _type_name(cycle) == "int" and cycle > total:
        errors.append(
            ConfigError(
                "training.epochs.cycle",
                "constraint",
                f"cycle ({cycle}) is larger than total ({total}).",
                "Use cycle <= total, or leave cycle out to run all epochs in one job.",
            )
        )
