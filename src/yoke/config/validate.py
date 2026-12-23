"""Validate a Yoke training config without building anything.

:func:`validate` collects **all** problems in a config and returns them as
:class:`~yoke.config.errors.ConfigError` objects, so an agent can fix them in
one pass. It does no torch work and reads no data.

The checks, in order:

1. **structure**: the known sections and keys, their value types and ranges,
   and the schema version (the :data:`SCHEMA` table below), plus cross-field
   rules such as ``epochs.cycle <= epochs.total``;
2. **names**: every component name is registered (:mod:`yoke.config.registry`);
3. **arguments**: each component's ``args`` against its signature and type
   hints (:func:`check_call_args`), and directive values;
4. **compatibility**: dataset contract, model family, and loss shape against
   what the epoch function consumes; EMA and gradient-clip support;
5. **constraints** registered on the components used.

Steps 4 and 5 run on the config with defaults filled
(:func:`yoke.config.loader.resolve`), so they see the values that will be used.

6. With ``check_paths=True`` only: data paths, filelists, a few data files per
   filelist, and the pretrained checkpoint (read with ``mmap``). These checks
   are **bounded** for shared file systems: they read at most
   :data:`PATH_CHECK_PREFIXES` entries of each filelist, probe at most
   :data:`PATH_CHECK_INDICES` frame files per entry, and never list a
   directory.
"""

import inspect
import os
import types
import typing
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from yoke.config import registry
from yoke.config.errors import ConfigError, suggest
from yoke.config.loader import SCHEMA_VERSION, ResolvedConfig, resolve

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
    "weight": Key(
        ("number",), required=True, doc="Sampling weight; 0 leaves the member out."
    ),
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


def validate(
    cfg: ResolvedConfig | Mapping[str, Any], *, check_paths: bool = False
) -> list[ConfigError]:
    """Check a loaded config and return every problem found.

    Args:
        cfg (ResolvedConfig | Mapping[str, Any]): The config, as returned by
            :func:`yoke.config.loader.load` or as a plain mapping.
        check_paths (bool): Also check that data paths, filelists, sample data
            files, and the pretrained checkpoint exist (bounded; see above).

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

    uses = _component_uses(data)
    for use in uses:
        _check_component(use, errors)
    # Compatibility needs every name known and the core blocks well formed.
    kinds = {use.kind for use in uses}
    known = all(registry.get(use.kind, use.name) for use in uses)
    if known and {"model", "loss", "epoch_fn"} <= kinds and _core_blocks_ok(data):
        resolved = resolve(ResolvedConfig(data=dict(data))).data
        resolved_uses = _component_uses(resolved)
        _check_compatibility(resolved, resolved_uses, errors)
        if check_paths:
            _check_paths(resolved, resolved_uses, errors)
    return errors


def check_call_args(
    path: str,
    target: Callable[..., Any],
    args: Mapping[str, Any],
    *,
    supplied: Sequence[str] = (),
    ignore: Sequence[str] = (),
    annotations: Mapping[str, object] | None = None,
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
            hidden backend options.
        annotations (Mapping[str, object] | None): Annotations to check instead
            of the signature's, for arguments whose config form differs from
            the Python type (adapters: a list in the config, an array in code).

    Returns:
        list[ConfigError]: The problems found.
    """
    errors: list[ConfigError] = []
    params = _parameters(target)
    hints = {**_type_hints(target), **(annotations or {})}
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
                    f"{label} argument {key!r} expects {describe_type(expected)}, got "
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
                    f"Add {name}: <{describe_type(hints.get(name, param.annotation))}>.",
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
    sequence_types = (list, tuple, Sequence, Iterable)
    if expected in sequence_types or origin in sequence_types:
        # YAML has no tuples: lists stand in for tuples and the registry's
        # adapters convert them. Strings are not accepted as sequences.
        if not isinstance(value, list):
            return False
        return _matches_items(value, expected)
    return None


def _matches_items(value: list, expected: object) -> bool | None:
    """Check the items of a list against a sequence annotation.

    Args:
        value (list): The list from the config.
        expected (object): A ``list[T]``, ``tuple[...]``, or ``Sequence[T]``
            hint.

    Returns:
        bool | None: As for :func:`_matches`.
    """
    item_types = typing.get_args(expected)
    if not item_types:
        return True
    # ``tuple[int, int]`` (and Yoke's ``Iterable[int, int]``) fix the length;
    # ``tuple[int, ...]`` and ``list[int]`` do not.
    if len(item_types) > 1 and not (len(item_types) == 2 and item_types[1] is ...):
        if len(value) != len(item_types):
            return False
        pairs = list(zip(value, item_types, strict=True))
    else:
        pairs = [(item, item_types[0]) for item in value]
    results = [_matches(item, item_type) for item, item_type in pairs]
    if any(r is False for r in results):
        return False
    return True if all(r is True for r in results) else None


def describe_type(expected: object) -> str:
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
    return f"Expected: {describe_type(expected)}. Lists stand in for tuples."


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
        if _type_name(weight) in ("int", "number") and weight < 0:
            errors.append(
                ConfigError(
                    f"{where}.weight",
                    "constraint",
                    "Mixture weights must not be negative.",
                    "Use a weight >= 0; weight 0 leaves the member out.",
                )
            )
    # Weight 0 leaves a member out (it is not built, and its paths are not
    # checked), as ``--lsc_weight 0`` does in the script harnesses. At least one
    # member must remain.
    weights = [m.get("weight") for m in members if isinstance(m, Mapping)]
    numbers = [w for w in weights if _type_name(w) in ("int", "number")]
    if members and len(numbers) == len(members) and not any(w > 0 for w in numbers):
        errors.append(
            ConfigError(
                f"{path}.mixture",
                "constraint",
                "Every mixture member has weight 0, so there is no data.",
                "Give at least one member a weight > 0.",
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


# ---------------------------------------------------------------------------
# Registry-aware checks
# ---------------------------------------------------------------------------

#: Plural nouns for hints, by registry kind.
_KIND_NOUNS = {
    "dataset": "datasets",
    "model": "models",
    "loss": "losses",
    "epoch_fn": "epoch functions",
    "optimizer": "optimizers",
    "scheduler": "schedulers",
}


@dataclass(frozen=True)
class _Use:
    """One place a config names a component.

    Args:
        kind (str): Registry kind.
        name (str): The component name.
        name_path (str): Dotted path of the name.
        args_path (str): Dotted path of its args.
        args (object): The args value (usually a mapping).
        active (bool): ``False`` for a mixture member with weight 0, which is
            not built and whose paths are not checked.
    """

    kind: str
    name: str
    name_path: str
    args_path: str
    args: object
    active: bool = True


def _component_uses(data: Mapping) -> list[_Use]:
    """List every component the config names, with its args.

    Malformed blocks are skipped; the structure check reports them.

    Args:
        data (Mapping): The config.

    Returns:
        list[_Use]: The uses, in config order.
    """
    uses = []
    splits = data.get("data")
    if isinstance(splits, Mapping):
        for split, spec in splits.items():
            if not isinstance(spec, Mapping):
                continue
            members = spec.get("mixture")
            if isinstance(members, list):
                pairs = [(f"data.{split}.mixture.{i}", m) for i, m in enumerate(members)]
            else:
                pairs = [(f"data.{split}", spec)]
            for path, member in pairs:
                if isinstance(member, Mapping) and isinstance(
                    member.get("dataset"), str
                ):
                    uses.append(
                        _Use(
                            "dataset",
                            member["dataset"],
                            f"{path}.dataset",
                            f"{path}.args",
                            member.get("args", {}),
                            active=member.get("weight") != 0,
                        )
                    )
    blocks = [("model", "model", data.get("model")), ("loss", "loss", data.get("loss"))]
    training = data.get("training")
    if isinstance(training, Mapping):
        if isinstance(training.get("epoch_fn"), str):
            uses.append(
                _Use(
                    "epoch_fn",
                    training["epoch_fn"],
                    "training.epoch_fn",
                    "training.epoch_args",
                    training.get("epoch_args", {}),
                )
            )
        blocks += [
            ("optimizer", "training.optimizer", training.get("optimizer")),
            ("scheduler", "training.scheduler", training.get("scheduler")),
        ]
    for kind, path, block in blocks:
        if isinstance(block, Mapping) and isinstance(block.get("name"), str):
            uses.append(
                _Use(
                    kind,
                    block["name"],
                    f"{path}.name",
                    f"{path}.args",
                    block.get("args", {}),
                )
            )
    return uses


def _core_blocks_ok(data: Mapping) -> bool:
    """Return whether the blocks compatibility checks read are mappings.

    Args:
        data (Mapping): The config.

    Returns:
        bool: ``True`` if ``data``, ``model``, ``loss``, and ``training`` are
            mappings and ``training.epoch_args`` is a mapping or absent.
    """
    blocks = [data.get(key) for key in ("data", "model", "loss", "training")]
    if not all(isinstance(block, Mapping) for block in blocks):
        return False
    return isinstance(data["training"].get("epoch_args", {}), Mapping)


def _check_component(use: _Use, errors: list[ConfigError]) -> None:
    """Check that a component is registered, and check its args.

    Args:
        use (_Use): The component use.
        errors (list[ConfigError]): Collector for problems found.
    """
    entry = registry.get(use.kind, use.name)
    if entry is None:
        errors.append(
            ConfigError(
                use.name_path,
                "unknown_name",
                f"{use.name!r} is not a registered {use.kind.replace('_', ' ')}.",
                suggest(use.name, registry.names(use.kind), _KIND_NOUNS[use.kind])
                + " See: yoke-config catalog.",
            )
        )
        return
    if not isinstance(use.args, Mapping):
        return  # ``from_pretrained``, or a type error already reported.
    _check_directives(use.args_path, use.args, entry, errors)
    errors.extend(
        check_call_args(
            use.args_path,
            entry.load(),
            registry.expand_constants(dict(use.args)),
            supplied=entry.supplied,
            ignore=entry.exclude,
            annotations={k: a.yaml_type for k, a in entry.adapters.items()},
        )
    )


def _check_directives(
    path: str, args: Mapping, entry: registry.Entry, errors: list[ConfigError]
) -> None:
    """Check ``{series: ...}`` and ``{const: ...}`` values in a component's args.

    Args:
        path (str): Dotted path of the args.
        args (Mapping): The args.
        entry (registry.Entry): The component.
        errors (list[ConfigError]): Collector for problems found.
    """
    for key, value in args.items():
        where = f"{path}.{key}"
        if isinstance(value, Mapping) and set(value) == {"series"}:
            if key not in entry.filelist_args:
                allowed = ", ".join(entry.filelist_args) or "(none)"
                errors.append(
                    ConfigError(
                        where,
                        "constraint",
                        f"{{series: [...]}} is only allowed for filelist arguments; "
                        f"{entry.name}.{key} is not one.",
                        f"Filelist arguments of {entry.name}: {allowed}.",
                    )
                )
            series = value["series"]
            ok = isinstance(series, list) and series
            if not ok or not all(isinstance(s, str) and s for s in series):
                errors.append(
                    ConfigError(
                        f"{where}.series",
                        "type",
                        "series must be a non-empty list of file prefixes.",
                        "Example: {series: [cx241203_id00001, cx241203_id00002]}",
                    )
                )
        _check_constants(where, value, errors)


def _check_constants(path: str, value: object, errors: list[ConfigError]) -> None:
    """Report ``{const: NAME}`` values naming unregistered constants.

    Args:
        path (str): Dotted path of the value.
        value (object): The value, searched recursively.
        errors (list[ConfigError]): Collector for problems found.
    """
    if isinstance(value, Mapping):
        if set(value) == {"const"}:
            name = value["const"]
            if name not in registry.CONSTANTS:
                errors.append(
                    ConfigError(
                        f"{path}.const",
                        "unknown_name",
                        f"{name!r} is not a registered constant.",
                        suggest(str(name), registry.CONSTANTS, "constants"),
                    )
                )
            return
        for key, item in value.items():
            _check_constants(f"{path}.{key}", item, errors)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _check_constants(f"{path}.{index}", item, errors)


def _check_compatibility(
    data: Mapping, uses: list[_Use], errors: list[ConfigError]
) -> None:
    """Check that the components fit together, then run their constraints.

    Args:
        data (Mapping): The config with defaults filled.
        uses (list[_Use]): Its component uses; every name is registered.
        errors (list[ConfigError]): Collector for problems found.
    """
    found: list[ConfigError] = []
    by_kind = {use.kind: use for use in uses if use.kind != "dataset"}
    datasets = [use for use in uses if use.kind == "dataset"]
    epoch = registry.get("epoch_fn", by_kind["epoch_fn"].name)
    training = data["training"]
    epoch_args = training.get("epoch_args", {})

    # The epoch function's variant fixes the contract everything must match.
    key = epoch_args.get(epoch.selector) if epoch.selector else None
    variant = epoch.variants.get(key)
    if variant is None:
        allowed = ", ".join(repr(k) for k in epoch.variants)
        found.append(
            ConfigError(
                f"training.epoch_args.{epoch.selector}",
                "constraint",
                f"{epoch.name} has no variant {epoch.selector}={key!r}.",
                f"Allowed values: {allowed}.",
            )
        )
    else:
        label = registry.variant_label(epoch, key)
        for name in variant.requires:
            if epoch_args.get(name) is None:
                found.append(
                    ConfigError(
                        f"training.epoch_args.{name}",
                        "missing",
                        f"{label} needs epoch_args.{name}.",
                        f"Add training.epoch_args.{name}.",
                    )
                )
        _check_contract(variant.contract, label, datasets, found)
        _check_family(variant.contract, label, by_kind["model"], found)
        _check_loss_shape(variant, label, by_kind["loss"], data["loss"], found)
    if not variant:
        _check_mixture_contracts(datasets, found)

    for key_name, supported in (
        ("ema", epoch.supports_ema),
        ("grad_clip", epoch.supports_grad_clip),
    ):
        if training.get(key_name) is not None and not supported:
            found.append(
                ConfigError(
                    f"training.{key_name}",
                    "incompatible",
                    f"{epoch.name} does not support training.{key_name}.",
                    f"Set training.{key_name}: null, or use an epoch function that "
                    "supports it (yoke-config catalog --kind epoch_fn).",
                )
            )

    found.extend(_constraint_errors(data, uses))
    for err in found:
        if err not in errors:
            errors.append(err)


def _constraint_errors(data: Mapping, uses: list[_Use]) -> list[ConfigError]:
    """Run the constraints of every component used, each once.

    Args:
        data (Mapping): The config with defaults filled; names are registered.
        uses (list[_Use]): Its component uses.

    Returns:
        list[ConfigError]: The problems found.
    """
    epoch_use = next(use for use in uses if use.kind == "epoch_fn")
    epoch = registry.get("epoch_fn", epoch_use.name)
    epoch_args = data["training"].get("epoch_args", {})
    key = epoch_args.get(epoch.selector) if epoch.selector else None
    variant = epoch.variants.get(key)
    contract = variant.contract if variant else None
    found: list[ConfigError] = []
    seen: list[registry.Constraint] = []
    for use in uses:
        for check in registry.get(use.kind, use.name).constraints:
            if check not in seen:
                seen.append(check)
                found.extend(check(data, contract))
    return found


def _check_contract(
    contract: str, label: str, datasets: list[_Use], errors: list[ConfigError]
) -> None:
    """Check that every dataset returns the epoch function's contract.

    Args:
        contract (str): The contract the epoch variant consumes.
        label (str): The epoch variant, for messages.
        datasets (list[_Use]): Dataset uses.
        errors (list[ConfigError]): Collector for problems found.
    """
    for use in datasets:
        returns = registry.get("dataset", use.name).contract
        if returns == contract:
            continue
        consumers = ", ".join(registry.epoch_fns_for(returns)) or "(none registered)"
        producers = ", ".join(registry.datasets_for(contract)) or "(none registered)"
        errors.append(
            ConfigError(
                use.name_path,
                "incompatible",
                f"{use.name} returns {returns!r} batches, but {label} consumes "
                f"{contract!r}.",
                f"Epoch functions for {returns!r}: {consumers}. Datasets for "
                f"{contract!r}: {producers}.",
            )
        )


def _check_mixture_contracts(datasets: list[_Use], errors: list[ConfigError]) -> None:
    """Check that all datasets share one contract when no epoch variant is known.

    Args:
        datasets (list[_Use]): Dataset uses.
        errors (list[ConfigError]): Collector for problems found.
    """
    if not datasets:
        return
    first = registry.get("dataset", datasets[0].name).contract
    for use in datasets[1:]:
        returns = registry.get("dataset", use.name).contract
        if returns != first:
            errors.append(
                ConfigError(
                    use.name_path,
                    "incompatible",
                    f"{use.name} returns {returns!r} batches, but "
                    f"{datasets[0].name} returns {first!r}.",
                    "All datasets in a run must return the same contract.",
                )
            )


def _check_family(
    contract: str, label: str, model: _Use, errors: list[ConfigError]
) -> None:
    """Check that the model's call family is the one the contract calls.

    Args:
        contract (str): The contract the epoch variant consumes.
        label (str): The epoch variant, for messages.
        model (_Use): The model use.
        errors (list[ConfigError]): Collector for problems found.
    """
    family = registry.get("model", model.name).family
    need = registry.CONTRACTS[contract].family
    if family == need:
        return
    models = ", ".join(registry.models_for(need)) or "(none registered)"
    errors.append(
        ConfigError(
            model.name_path,
            "incompatible",
            f"{label} calls {registry.FAMILIES[need]}, but {model.name} is "
            f"called as {registry.FAMILIES[family]}.",
            f"Models called that way: {models}.",
        )
    )


def _check_loss_shape(
    variant: registry.Variant,
    label: str,
    loss: _Use,
    block: Mapping,
    errors: list[ConfigError],
) -> None:
    """Check that the loss's output shape is one the epoch variant accepts.

    Args:
        variant (registry.Variant): The epoch variant.
        label (str): The epoch variant, for messages.
        loss (_Use): The loss use.
        block (Mapping): The ``loss`` block, with defaults filled.
        errors (list[ConfigError]): Collector for problems found.
    """
    entry = registry.get("loss", loss.name)
    reduction = (block.get("args") or {}).get("reduction")
    if reduction not in entry.loss_shapes:
        allowed = ", ".join(repr(r) for r in entry.loss_shapes)
        errors.append(
            ConfigError(
                "loss.args.reduction",
                "constraint",
                f"{loss.name} has no reduction {reduction!r}.",
                f"Allowed values: {allowed}.",
            )
        )
        return
    shape = entry.loss_shapes[reduction]
    if shape in variant.loss_shapes:
        return
    fixes = [r for r, s in entry.loss_shapes.items() if s in variant.loss_shapes]
    hint = (
        f"Use reduction: {fixes[0]}."
        if fixes
        else "Losses that fit: "
        + ", ".join(registry.losses_for(variant.loss_shapes))
        + "."
    )
    errors.append(
        ConfigError(
            "loss.args.reduction" if fixes else loss.name_path,
            "incompatible",
            f"{loss.name} with reduction {reduction!r} returns {shape}, but "
            f"{label} needs a loss returning "
            f"{' or '.join(variant.loss_shapes)}.",
            hint,
        )
    )


# ---------------------------------------------------------------------------
# Path checks and checkpoints
# ---------------------------------------------------------------------------

#: Filelist entries whose data files ``check_paths`` looks for.
PATH_CHECK_PREFIXES = 3
#: Frame indices probed per entry (``_pvi_idx00000`` to ``_pvi_idx00009``).
PATH_CHECK_INDICES = 10


def read_checkpoint_model(path: str) -> tuple[str, dict]:
    """Read a checkpoint's ``model_class`` name and ``model_args``.

    The file is memory-mapped, so only those entries are read, not the
    weights or optimizer state.

    Args:
        path (str): A ``.pth`` written by
            :func:`yoke.utils.checkpointing.save_model_and_optimizer`.

    Returns:
        tuple[str, dict]: The class name and the ``model_args``.
    """
    import torch  # Deferred: only path checks and builds need torch.

    checkpoint = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    return checkpoint["model_class"], dict(checkpoint["model_args"])


def model_args_differences(
    entry: registry.Entry, explicit: Mapping, checkpoint_args: Mapping
) -> list[str]:
    """List the ``model_args`` keys where a config and a checkpoint disagree.

    Both sides are compared with constants expanded, tuples as lists, and
    missing keys filled from the model's signature defaults, so a checkpoint
    written with fewer (default-valued) keys still matches.

    Args:
        entry (registry.Entry): The model.
        explicit (Mapping): ``model.args`` from the config.
        checkpoint_args (Mapping): ``model_args`` from the checkpoint.

    Returns:
        list[str]: The differing keys, sorted.
    """
    defaults = registry.signature_defaults(entry)
    mine = {**defaults, **registry._to_list(registry.expand_constants(dict(explicit)))}
    theirs = {**defaults, **registry._to_list(dict(checkpoint_args))}
    return sorted(k for k in set(mine) | set(theirs) if mine.get(k) != theirs.get(k))


def _check_paths(data: Mapping, uses: list[_Use], errors: list[ConfigError]) -> None:
    """Check data paths, filelists, sample files, and the pretrained checkpoint.

    Args:
        data (Mapping): The config with defaults filled; names are registered.
        uses (list[_Use]): Its component uses.
        errors (list[ConfigError]): Collector for problems found.
    """
    for use in uses:
        if use.kind == "dataset" and use.active and isinstance(use.args, Mapping):
            _check_dataset_paths(use, registry.get("dataset", use.name), errors)

    model = data["model"]
    pretrained = (model.get("init") or {}).get("pretrained")
    if not isinstance(pretrained, str):
        return
    if not Path(pretrained).is_file():
        errors.append(
            ConfigError(
                "model.init.pretrained",
                "path_not_found",
                f"Pretrained checkpoint {pretrained!r} not found.",
            )
        )
        return
    model_class, checkpoint_args = read_checkpoint_model(pretrained)
    entry = registry.get("model", model["name"])
    if model_class != entry.name:
        errors.append(
            ConfigError(
                "model.name",
                "incompatible",
                f"Pretrained checkpoint {pretrained!r} holds a {model_class}, not "
                f"a {entry.name}.",
                f"Set model.name: {model_class}, or use a {entry.name} checkpoint.",
            )
        )
        return
    if isinstance(model.get("args"), Mapping):
        differing = model_args_differences(entry, model["args"], checkpoint_args)
        if differing:
            errors.append(
                ConfigError(
                    "model.args",
                    "incompatible",
                    f"model.args differ from the pretrained checkpoint's for: "
                    f"{', '.join(differing)}.",
                    f"Use model.args: {FROM_PRETRAINED}, or match the checkpoint.",
                )
            )
        return
    # ``from_pretrained``: run the checks that need model args, with the
    # checkpoint's args standing in, so a mismatched checkpoint is caught here.
    stand_in = {**data, "model": {**model, "args": registry._to_list(checkpoint_args)}}
    for err in _constraint_errors(stand_in, _component_uses(stand_in)):
        if err in errors:
            # Found already with the config's own values (a constraint that
            # does not read model args, such as batch_size_one): not caused by
            # the checkpoint, so it is not reported a second time.
            continue
        hinted = ConfigError(
            err.path,
            err.code,
            f"{err.message} (model args from the pretrained checkpoint)",
            err.hint,
        )
        if hinted not in errors:
            errors.append(hinted)


def _check_dataset_paths(
    use: _Use, entry: registry.Entry, errors: list[ConfigError]
) -> None:
    """Check one dataset's paths, filelists, and a few of its data files.

    Args:
        use (_Use): The dataset use (args with defaults filled).
        entry (registry.Entry): The dataset.
        errors (list[ConfigError]): Collector for problems found.
    """
    args = use.args
    for name in entry.path_args:
        value = args.get(name)
        if isinstance(value, str) and not Path(value).exists():
            errors.append(
                ConfigError(
                    f"{use.args_path}.{name}",
                    "path_not_found",
                    f"{name} {value!r} does not exist.",
                )
            )
    for name in entry.filelist_args:
        value = args.get(name)
        where = f"{use.args_path}.{name}"
        if isinstance(value, Mapping) and "series" in value:
            prefixes = list(value["series"])[:PATH_CHECK_PREFIXES]
        elif isinstance(value, str):
            if not Path(value).is_file():
                errors.append(
                    ConfigError(
                        where, "path_not_found", f"Filelist {value!r} not found."
                    )
                )
                continue
            prefixes = _first_lines(value, PATH_CHECK_PREFIXES)
        else:
            continue
        if entry.frame_files is None:
            continue
        dir_arg, pattern = entry.frame_files
        directory = args.get(dir_arg)
        if not (isinstance(directory, str) and Path(directory).is_dir()):
            continue  # Already reported as a missing path.
        for prefix in prefixes:
            candidates = [
                Path(directory) / pattern.format(prefix=prefix, index=index)
                for index in range(PATH_CHECK_INDICES)
            ]
            if not any(path.is_file() for path in candidates):
                errors.append(
                    ConfigError(
                        where,
                        "path_not_found",
                        f"No data files for {prefix!r} in {directory!r} (looked for "
                        f"{candidates[0].name} to {candidates[-1].name}).",
                        f"Check {dir_arg} and the filelist entries.",
                    )
                )


def _first_lines(path: str, count: int) -> list[str]:
    """Return the first ``count`` non-empty, stripped lines of a text file.

    Args:
        path (str): The file.
        count (int): How many lines to read at most.

    Returns:
        list[str]: The lines.
    """
    lines: list[str] = []
    with open(path) as f:
        for line in f:
            if line.strip():
                lines.append(line.strip())
            if len(lines) == count:
                break
    return lines


# ---------------------------------------------------------------------------
# JSON Schema
# ---------------------------------------------------------------------------

#: Schema type names (:class:`Key`) to JSON Schema types.
_JSON_TYPES = {
    "int": "integer",
    "number": "number",
    "str": "string",
    "bool": "boolean",
    "null": "null",
    "map": "object",
    "list": "array",
}

#: JSON Schema dialect of :func:`json_schema`.
JSON_SCHEMA_DIALECT = "https://json-schema.org/draft/2020-12/schema"


def json_schema() -> dict:
    """Generate a JSON Schema for v1 config *source files* from the registry.

    The schema covers ``extends``, ``like``/``set`` splits, and directives, so
    it describes what a user or agent writes, not only the resolved config.
    Component ``args`` are typed per registered name (through ``if``/``then``
    on the name). Cross-component rules (contracts, loss shapes, constraints)
    are not expressible in JSON Schema; :func:`validate` checks those.

    Nomad's host, which cannot import Yoke, can serve this schema as data.

    Returns:
        dict: The schema, using only JSON types.
    """
    defs: dict[str, dict] = {
        "const": {
            "type": "object",
            "properties": {"const": {"enum": sorted(registry.CONSTANTS)}},
            "required": ["const"],
            "additionalProperties": False,
            "description": "A registered constant, used as a value.",
        },
        "series": {
            "type": "object",
            "properties": {
                "series": {
                    "type": "array",
                    "items": {"type": "string", "minLength": 1},
                    "minItems": 1,
                }
            },
            "required": ["series"],
            "additionalProperties": False,
            "description": "Inline filelist: the file prefixes of one split.",
        },
    }
    for kind in registry.REGISTRY:
        for entry in registry.REGISTRY[kind].values():
            defs[f"{kind}.{entry.name}"] = _args_schema(entry)

    schema = _key_schema(Key(("map",), children=SCHEMA))
    schema["properties"]["extends"] = {
        "anyOf": [
            {"type": "string"},
            {"type": "array", "items": {"type": "string"}},
        ],
        "description": "Base config file(s) merged under this one, in order.",
    }
    props = schema["properties"]

    # Datasets: a single dataset, a mixture, or (in source files) ``like``.
    defs["dataset_spec"] = {
        **_key_schema(Key(("map",), children=_DATASET_KEYS)),
        "allOf": _name_switch("dataset", "dataset", "args"),
    }
    defs["dataset_spec"]["properties"]["dataset"]["enum"] = registry.names("dataset")
    mixture = _key_schema(Key(("map",), children=_MIXTURE_KEYS))
    mixture["properties"]["mixture"].update(
        minItems=1,
        items={
            **_key_schema(Key(("map",), children=_MIXTURE_MEMBER_KEYS)),
            "allOf": _name_switch("dataset", "dataset", "args"),
        },
    )
    mixture["properties"]["mixture"]["items"]["properties"]["weight"].update(minimum=0)
    mixture["properties"]["mixture"]["items"]["properties"]["dataset"]["enum"] = (
        registry.names("dataset")
    )
    defs["mixture_spec"] = mixture
    defs["like_spec"] = {
        "type": "object",
        "properties": {
            "like": {"type": "string", "description": "The split to copy."},
            "set": {
                "type": "object",
                "description": "Dotted paths (relative to the split) to values.",
            },
        },
        "required": ["like"],
        "additionalProperties": False,
    }
    split = {
        "oneOf": [
            {"$ref": "#/$defs/dataset_spec"},
            {"$ref": "#/$defs/mixture_spec"},
            {"$ref": "#/$defs/like_spec"},
        ]
    }
    for name in ("train", "validation"):
        props["data"]["properties"][name] = {**split}

    # Components named by ``name``, with args typed per name.
    model = props["model"]
    model["properties"]["name"]["enum"] = registry.names("model")
    model["properties"]["args"] = {
        "anyOf": [{"const": FROM_PRETRAINED}, {"type": "object"}],
        "description": "Constructor arguments, or 'from_pretrained'.",
    }
    model["allOf"] = _name_switch("model", "name", "args", pretrained_ok=True)
    blocks = [
        (props["loss"], "loss"),
        (props["training"]["properties"]["optimizer"], "optimizer"),
        (props["training"]["properties"]["scheduler"], "scheduler"),
    ]
    for block, kind in blocks:
        block["properties"]["name"]["enum"] = registry.names(kind)
        block["allOf"] = _name_switch(kind, "name", "args")
    training = props["training"]
    training["properties"]["epoch_fn"]["enum"] = registry.names("epoch_fn")
    training["allOf"] = _name_switch("epoch_fn", "epoch_fn", "epoch_args")

    return {
        "$schema": JSON_SCHEMA_DIALECT,
        "title": "Yoke training config",
        **schema,
        "$defs": defs,
    }


def _key_schema(spec: Key) -> dict:
    """Convert one :class:`Key` (recursively) to JSON Schema.

    Args:
        spec (Key): The schema entry.

    Returns:
        dict: The JSON Schema.
    """
    types = sorted({_JSON_TYPES[t] for t in spec.types})
    schema: dict = {"type": types[0] if len(types) == 1 else types}
    if spec.doc:
        schema["description"] = spec.doc
    if spec.choices is not None:
        schema["enum"] = list(spec.choices)
    if spec.minimum is not None:
        schema["minimum"] = spec.minimum
    if spec.children is not None:
        schema["properties"] = {k: _key_schema(v) for k, v in spec.children.items()}
        schema["required"] = [k for k, v in spec.children.items() if v.required]
        schema["additionalProperties"] = False
    return schema


def _name_switch(
    kind: str, name_key: str, args_key: str, pretrained_ok: bool = False
) -> list[dict]:
    """Build ``if name == X then args: $defs/kind.X`` clauses for each name.

    Args:
        kind (str): Registry kind.
        name_key (str): Key holding the name (``name``, ``dataset``, ...).
        args_key (str): Key holding the args.
        pretrained_ok (bool): Also allow ``from_pretrained`` as the args.

    Returns:
        list[dict]: The clauses, for an ``allOf``.
    """
    clauses = []
    for name in registry.names(kind):
        args: dict = {"$ref": f"#/$defs/{kind}.{name}"}
        if pretrained_ok:
            args = {"anyOf": [{"const": FROM_PRETRAINED}, args]}
        clauses.append(
            {
                "if": {"properties": {name_key: {"const": name}}},
                "then": {"properties": {args_key: args}},
            }
        )
    return clauses


def _args_schema(entry: registry.Entry) -> dict:
    """Build the JSON Schema of one component's ``args``.

    Args:
        entry (registry.Entry): The component.

    Returns:
        dict: An object schema with one property per settable parameter.
    """
    hints = _type_hints(entry.load())
    properties = {}
    required = []
    for name, param in registry.settable_params(entry).items():
        adapter = entry.adapters.get(name)
        annotation = adapter.yaml_type if adapter else hints.get(name, param.annotation)
        typed = _annotation_schema(annotation)
        alternatives = [typed, {"$ref": "#/$defs/const"}] if typed else []
        if name in entry.filelist_args:
            alternatives.append({"$ref": "#/$defs/series"})
        prop: dict = {"anyOf": alternatives} if alternatives else {}
        if param.default is param.empty:
            required.append(name)
        elif param.default is None and typed:
            alternatives.append({"type": "null"})
        properties[name] = prop
    schema = {"type": "object", "properties": properties, "required": required}
    if not registry.accepts_extra_args(entry):
        schema["additionalProperties"] = False
    return schema


def _annotation_schema(annotation: object) -> dict:
    """Convert a type annotation to JSON Schema, or ``{}`` if not expressible.

    Args:
        annotation (object): The annotation.

    Returns:
        dict: The schema; empty (any value) for unknown types.
    """
    if annotation is inspect.Parameter.empty or annotation is Any:
        return {}
    if annotation is None or annotation is type(None):
        return {"type": "null"}
    origin = typing.get_origin(annotation)
    if origin in (typing.Union, types.UnionType):
        arms = [_annotation_schema(arm) for arm in typing.get_args(annotation)]
        return {} if not all(arms) else {"anyOf": arms}
    if origin is typing.Literal:
        return {"enum": list(typing.get_args(annotation))}
    simple = {bool: "boolean", int: "integer", float: "number", str: "string"}
    if annotation in simple:
        return {"type": simple[annotation]}
    if annotation in (Path, os.PathLike) or origin is os.PathLike:
        return {"type": "string"}
    if annotation in (dict, Mapping) or origin in (dict, Mapping):
        return {"type": "object"}
    sequence_types = (list, tuple, Sequence, Iterable)
    if annotation in sequence_types or origin in sequence_types:
        items = typing.get_args(annotation)
        if not items:
            return {"type": "array"}
        if len(items) > 1 and not (len(items) == 2 and items[1] is ...):
            prefix = [_annotation_schema(item) for item in items]
            return {
                "type": "array",
                "prefixItems": prefix,
                "minItems": len(items),
                "maxItems": len(items),
            }
        item_schema = _annotation_schema(items[0])
        return {"type": "array", **({"items": item_schema} if item_schema else {})}
    return {}
