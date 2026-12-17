"""Load a Yoke training config and apply its overlays.

A config source is a YAML or JSON file, or an already-parsed ``dict`` (for
example one received over MCP). :func:`load` turns a source into a
:class:`ResolvedConfig` in a fixed order:

1. ``extends: [base.yaml, ...]`` deep-merges the named bases, in order, under
   the config itself. Dicts merge key by key; lists and scalars replace.
2. ``--set dotted.path=value`` overrides apply, values parsed as YAML.
3. ``like:`` / ``set:`` inside a ``data`` split copy another split and change
   only what differs (``data.validation: {like: train, set: {...}}``).

Overrides apply before ``like:``, so ``--set data.train.args.npz_dir=...`` also
reaches a validation split that is ``like: train``.

:func:`resolve` then fills every default (step 4 of the plan): structural
defaults such as ``epochs.cycle = epochs.total``, and each registered
component's signature defaults. The result states everything that will run, and
it is what gets recorded and hashed. Validation is a separate step (see
:mod:`yoke.config.validate`).

Configs never contain templates or expressions: every source is valid YAML or
JSON, and all variation comes from the overlays above.
"""

import copy
import hashlib
import json
import os
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from yoke.config.errors import ConfigError, ConfigLoadError
from yoke.config import registry

#: The only config schema version this code understands (``yoke_config: 1``).
SCHEMA_VERSION = 1

#: File suffixes :func:`load` accepts.
_SUFFIXES = (".yaml", ".yml", ".json")


class _YokeYAMLLoader(yaml.SafeLoader):
    """``SafeLoader`` that also reads ``1e-5`` as a float.

    PyYAML follows YAML 1.1, where a float needs a dot (``1.0e-5``), so ``1e-5``
    and ``1e-05`` load as strings. Those spellings are common for learning
    rates, and pandas writes CSV cells that way, so this loader accepts them.
    """


# The YAML 1.1 float pattern from PyYAML's resolver, with the mantissa's dot
# made optional so that exponent-only forms like ``1e-5`` match.
_YokeYAMLLoader.add_implicit_resolver(
    "tag:yaml.org,2002:float",
    re.compile(
        r"""^(?:[-+]?(?:[0-9][0-9_]*)\.[0-9_]*(?:[eE][-+]?[0-9]+)?
        |[-+]?(?:[0-9][0-9_]*)(?:[eE][-+]?[0-9]+)
        |\.[0-9_]+(?:[eE][-+]?[0-9]+)?
        |[-+]?\.(?:inf|Inf|INF)
        |\.(?:nan|NaN|NAN))$""",
        re.X,
    ),
    list("-+0123456789."),
)


def parse_yaml_value(text: str) -> object:
    """Parse one value (a scalar or a flow collection) as YAML.

    This is how ``--set`` values and dotted-path CSV cells are read:
    ``"3"`` gives ``3``, ``"1e-5"`` gives ``1e-05``, ``"true"`` gives ``True``,
    ``"[a, b]"`` gives ``["a", "b"]``, and ``""`` gives ``None``.

    Args:
        text (str): The value text.

    Returns:
        Any: The parsed value.

    Raises:
        yaml.YAMLError: If ``text`` is not valid YAML.
    """
    return yaml.load(text, Loader=_YokeYAMLLoader)  # a SafeLoader subclass


@dataclass
class ResolvedConfig:
    """A loaded config after all overlays, plus where it came from.

    Args:
        data (dict[str, Any]): The config as plain YAML/JSON types.
        sources (tuple[str, ...]): Absolute paths of the files merged into it,
            bases first. Empty for a ``dict`` source with no ``extends``.
    """

    data: dict[str, Any]
    sources: tuple[str, ...] = field(default_factory=tuple)

    def to_yaml(self) -> str:
        """Return the config as YAML text, keys in their original order.

        Returns:
            str: The YAML document.
        """
        return yaml.safe_dump(self.data, sort_keys=False, default_flow_style=False)

    def sha256(self) -> str:
        """Return a hash identifying the config's content.

        The hash is taken over canonical JSON (sorted keys, no whitespace), so it
        does not depend on key order, comments, or YAML formatting.

        Returns:
            str: The hex SHA-256 digest.
        """
        canonical = json.dumps(self.data, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode()).hexdigest()


def load(
    source: str | os.PathLike | Mapping[str, Any],
    overrides: Iterable[str] = (),
    *,
    base_dir: str | os.PathLike | None = None,
) -> ResolvedConfig:
    """Load a config and apply ``extends``, overrides, and ``like``/``set``.

    Args:
        source (str | os.PathLike | Mapping): A ``.yaml``/``.yml``/``.json``
            path, or a config mapping. A mapping is deep-copied, never changed.
        overrides (Iterable[str]): ``dotted.path=value`` strings, applied in
            order.
        base_dir (str | os.PathLike | None): Directory against which a mapping
            source's ``extends`` paths are resolved. Defaults to the current
            directory. File sources resolve ``extends`` against their own
            directory.

    Returns:
        ResolvedConfig: The merged config.

    Raises:
        ConfigLoadError: Listing every problem found, if any.
    """
    errors: list[ConfigError] = []
    if isinstance(source, Mapping):
        directory = Path(base_dir) if base_dir is not None else Path.cwd()
        data, sources = _apply_extends(
            copy.deepcopy(dict(source)), directory, (), errors
        )
    else:
        data, sources = _load_file(Path(source), (), errors)
    if errors:
        raise ConfigLoadError(errors)

    for text in overrides:
        try:
            dotted, value = parse_override(text)
        except ConfigLoadError as exc:
            errors.extend(exc.errors)
            continue
        if dotted.split(".")[0] == "extends":
            errors.append(
                ConfigError(
                    dotted,
                    "parse",
                    "extends cannot be overridden; it is applied before overrides.",
                )
            )
            continue
        _set_or_record(data, dotted, value, dotted, errors)

    _apply_like(data, errors)
    if errors:
        raise ConfigLoadError(errors)
    return ResolvedConfig(data=data, sources=tuple(sources))


def parse_override(text: str) -> tuple[str, Any]:
    """Split a ``dotted.path=value`` override into the path and parsed value.

    Args:
        text (str): The override, for example ``training.batch_size=4``.

    Returns:
        tuple[str, Any]: The dotted path and the value parsed as YAML.

    Raises:
        ConfigLoadError: If there is no ``=``, the path is empty or malformed,
            or the value is not valid YAML.
    """
    dotted, sep, raw = text.partition("=")
    dotted = dotted.strip()
    if not sep or not dotted or any(not part for part in dotted.split(".")):
        raise ConfigLoadError(
            [
                ConfigError(
                    dotted,
                    "parse",
                    f"Override {text!r} is not of the form dotted.path=value.",
                    "Example: --set training.optimizer.args.lr=1e-4",
                )
            ]
        )
    try:
        value = parse_yaml_value(raw)
    except yaml.YAMLError as exc:
        raise ConfigLoadError(
            [
                ConfigError(
                    dotted,
                    "parse",
                    f"Override value {raw!r} is not valid YAML: {exc}.",
                    'Quote strings and lists, for example "[density, energy]".',
                )
            ]
        ) from exc
    return dotted, value


def deep_merge(base: Mapping[str, Any], overlay: Mapping[str, Any]) -> dict[str, Any]:
    """Merge ``overlay`` onto ``base`` and return a new dict.

    Mappings merge recursively. Every other value in ``overlay``, lists
    included, replaces the value in ``base``. Neither input is changed.

    Args:
        base (Mapping[str, Any]): The lower layer.
        overlay (Mapping[str, Any]): The upper layer, which wins on conflicts.

    Returns:
        dict[str, Any]: The merged mapping.
    """
    merged = copy.deepcopy(dict(base))
    for key, value in overlay.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def get_path(data: object, dotted: str) -> object:
    """Return the value at a dotted path.

    Integer segments index lists, so ``mixture.0.args`` is the ``args`` of the
    first mixture member.

    Args:
        data (Any): The config, or part of it.
        dotted (str): The path, for example ``model.args.embed_dim``.

    Returns:
        Any: The value.

    Raises:
        KeyError: If the path does not exist, with a message naming the first
            missing segment.
    """
    node = data
    walked: list[str] = []
    for part in dotted.split("."):
        node = _child(node, part, walked)
        walked.append(part)
    return node


def set_path(data: dict[str, Any], dotted: str, value: object) -> None:
    """Set the value at a dotted path, creating missing mappings on the way.

    Integer segments index existing lists; they never grow a list.

    Args:
        data (dict[str, Any]): The config to change in place.
        dotted (str): The path, for example ``training.optimizer.args.lr``.
        value (Any): The new value.

    Raises:
        KeyError: If the path runs through a value that is not a mapping or
            list, or a list index is out of range.
    """
    parts = dotted.split(".")
    node: Any = data
    for depth, part in enumerate(parts[:-1]):
        if isinstance(node, dict) and part not in node:
            node[part] = {}
        node = _child(node, part, parts[:depth])
    last = parts[-1]
    if isinstance(node, list):
        index = _list_index(node, last, parts[:-1])
        node[index] = value
    elif isinstance(node, dict):
        node[last] = value
    else:
        where = ".".join(parts[:-1])
        raise KeyError(f"{where!r} is a {type(node).__name__}, not a mapping or list.")


def _child(node: object, part: str, walked: list[str]) -> object:
    """Step from ``node`` to its child named ``part``.

    Args:
        node (Any): Current mapping or list.
        part (str): Key, or list index as text.
        walked (list[str]): Segments already walked, for the error message.

    Returns:
        Any: The child value.

    Raises:
        KeyError: If there is no such child.
    """
    if isinstance(node, dict):
        if part not in node:
            where = ".".join([*walked, part])
            raise KeyError(f"{where!r} does not exist.")
        return node[part]
    if isinstance(node, list):
        return node[_list_index(node, part, walked)]
    where = ".".join(walked) or "<config>"
    raise KeyError(f"{where!r} is a {type(node).__name__}, not a mapping or list.")


def _list_index(node: list, part: str, walked: list[str]) -> int:
    """Convert a path segment to a valid index into ``node``.

    Args:
        node (list): The list being indexed.
        part (str): The segment, which must be a non-negative integer.
        walked (list[str]): Segments already walked, for the error message.

    Returns:
        int: The index.

    Raises:
        KeyError: If ``part`` is not an integer or is out of range.
    """
    where = ".".join(walked) or "<config>"
    if not part.isdigit() or int(part) >= len(node):
        raise KeyError(
            f"{where!r} is a list of length {len(node)}; {part!r} is not a valid index."
        )
    return int(part)


def _set_or_record(
    data: dict[str, Any],
    dotted: str,
    value: object,
    report_path: str,
    errors: list[ConfigError],
) -> None:
    """Call :func:`set_path`, turning a ``KeyError`` into a ``ConfigError``.

    Args:
        data (dict[str, Any]): The config to change.
        dotted (str): Path to set, relative to ``data``.
        value (Any): The new value.
        report_path (str): Full path to report on failure.
        errors (list[ConfigError]): Collector for the error.
    """
    try:
        set_path(data, dotted, value)
    except KeyError as exc:
        errors.append(
            ConfigError(
                report_path,
                "parse",
                f"Cannot set {dotted!r}: {exc.args[0]}",
                "Integer segments index existing lists (mixture.0.args); they "
                "cannot add list items.",
            )
        )


def _load_file(
    path: Path, chain: tuple[Path, ...], errors: list[ConfigError]
) -> tuple[dict[str, Any], list[str]]:
    """Read one config file and resolve its ``extends`` recursively.

    Args:
        path (Path): The file to read.
        chain (tuple[Path, ...]): Files currently being loaded, outermost first,
            used to detect ``extends`` cycles.
        errors (list[ConfigError]): Collector for problems found.

    Returns:
        tuple[dict[str, Any], list[str]]: The merged config (empty on error)
            and the absolute paths of the files merged, bases first.
    """
    path = path.resolve()
    where = "extends" if chain else ""
    if path in chain:
        cycle = " -> ".join(str(p) for p in (*chain, path))
        errors.append(ConfigError(where, "constraint", f"extends cycle: {cycle}."))
        return {}, []
    if path.suffix.lower() not in _SUFFIXES:
        errors.append(
            ConfigError(
                where,
                "parse",
                f"Config file {str(path)!r} has an unsupported suffix.",
                f"Use one of: {', '.join(_SUFFIXES)}.",
            )
        )
        return {}, []
    if not path.is_file():
        errors.append(
            ConfigError(where, "path_not_found", f"Config file {str(path)!r} not found.")
        )
        return {}, []

    text = path.read_text()
    try:
        if path.suffix.lower() == ".json":
            data = json.loads(text)
        else:
            data = yaml.load(text, Loader=_YokeYAMLLoader)
    except (json.JSONDecodeError, yaml.YAMLError) as exc:
        errors.append(ConfigError(where, "parse", f"Cannot parse {str(path)!r}: {exc}"))
        return {}, []
    if not isinstance(data, dict):
        errors.append(
            ConfigError(
                where,
                "type",
                f"Config file {str(path)!r} must hold a mapping at the top level, "
                f"not {type(data).__name__}.",
            )
        )
        return {}, []

    merged, sources = _apply_extends(data, path.parent, (*chain, path), errors)
    return merged, [*sources, str(path)]


def _apply_extends(
    data: dict[str, Any],
    directory: Path,
    chain: tuple[Path, ...],
    errors: list[ConfigError],
) -> tuple[dict[str, Any], list[str]]:
    """Merge the bases named by ``data["extends"]`` under ``data``.

    Args:
        data (dict[str, Any]): A parsed config, possibly with ``extends``.
        directory (Path): Directory that relative base paths are taken from.
        chain (tuple[Path, ...]): Files currently being loaded.
        errors (list[ConfigError]): Collector for problems found.

    Returns:
        tuple[dict[str, Any], list[str]]: ``data`` merged onto its bases, with
            ``extends`` removed, and the base files merged.
    """
    bases = data.pop("extends", None)
    if bases is None:
        return data, []
    if isinstance(bases, str):
        bases = [bases]
    if not isinstance(bases, list) or not all(isinstance(b, str) for b in bases):
        errors.append(
            ConfigError(
                "extends",
                "type",
                "extends must be a path or a list of paths.",
                "Example: extends: [base.yaml]",
            )
        )
        return data, []

    merged: dict[str, Any] = {}
    sources: list[str] = []
    for base in bases:
        base_path = Path(base)
        if not base_path.is_absolute():
            base_path = directory / base_path
        base_data, base_sources = _load_file(base_path, chain, errors)
        merged = deep_merge(merged, base_data)
        sources.extend(base_sources)
    return deep_merge(merged, data), sources


def _apply_like(data: dict[str, Any], errors: list[ConfigError]) -> None:
    """Expand ``{like: <split>, set: {...}}`` entries in ``data["data"]``.

    Each such split becomes a deep copy of the named split with the ``set``
    overrides (dotted paths relative to the split) applied. The named split
    must not itself use ``like``.

    Args:
        data (dict[str, Any]): The config, changed in place.
        errors (list[ConfigError]): Collector for problems found.
    """
    splits = data.get("data")
    if not isinstance(splits, dict):
        return  # The validator reports a missing or malformed ``data``.
    plain = [
        name
        for name, spec in splits.items()
        if not (isinstance(spec, dict) and "like" in spec)
    ]
    for name, spec in list(splits.items()):
        if not (isinstance(spec, dict) and "like" in spec):
            continue
        path = f"data.{name}"
        extra = sorted(set(spec) - {"like", "set"})
        if extra:
            errors.append(
                ConfigError(
                    f"{path}.{extra[0]}",
                    "unknown_key",
                    f"A split using 'like' may only also have 'set', not {extra}.",
                    "Put changes under set: {dotted.path: value}.",
                )
            )
            continue
        target = spec["like"]
        if target not in plain:
            errors.append(
                ConfigError(
                    f"{path}.like",
                    "constraint",
                    f"'like' names {target!r}, which is not a split defined "
                    "without 'like'.",
                    f"Allowed values: {', '.join(sorted(plain)) or '(none)'}.",
                )
            )
            continue
        changes = spec.get("set") or {}
        if not isinstance(changes, dict):
            errors.append(
                ConfigError(
                    f"{path}.set",
                    "type",
                    "'set' must be a mapping of dotted paths to values.",
                    'Example: set: {"args.file_prefix_list": val.txt}',
                )
            )
            continue
        resolved = copy.deepcopy(splits[target])
        for dotted, value in changes.items():
            _set_or_record(resolved, str(dotted), value, f"{path}.set.{dotted}", errors)
        splits[name] = resolved


#: Defaults of the ``execution`` block.
EXECUTION_DEFAULTS = {"device_type": "cuda", "num_workers": 0}

#: Where each component kind's name and args sit, as (kind, block path).
_COMPONENT_BLOCKS = (
    ("model", "model"),
    ("loss", "loss"),
    ("optimizer", "training.optimizer"),
    ("scheduler", "training.scheduler"),
)


def resolve(cfg: ResolvedConfig) -> ResolvedConfig:
    """Fill every default into a loaded config.

    Unknown component names and malformed blocks are left as they are, so this
    is safe to call before :func:`yoke.config.validate.validate`, which reports
    them. Directive values (``{series: ...}``, ``{const: ...}``) are kept, and
    ``model.args: from_pretrained`` stays as written (the checkpoint supplies
    those args).

    Args:
        cfg (ResolvedConfig): A config from :func:`load`.

    Returns:
        ResolvedConfig: A new config with defaults filled; ``cfg`` is unchanged.
    """
    data = copy.deepcopy(cfg.data)
    if isinstance(data.get("execution", {}), dict):
        execution = data.setdefault("execution", {})
        for key, value in EXECUTION_DEFAULTS.items():
            execution.setdefault(key, value)

    for kind, dotted in _COMPONENT_BLOCKS:
        block = _get_or_none(data, dotted)
        if isinstance(block, dict) and isinstance(block.get("name"), str):
            if kind != "model":
                block.setdefault("args", {})
            elif "args" not in block:
                block["args"] = {}
            _fill_args(registry.get(kind, block["name"]), block.get("args"))

    splits = data.get("data")
    if isinstance(splits, dict):
        for spec in splits.values():
            _resolve_dataset_spec(spec)

    training = data.get("training")
    if isinstance(training, dict):
        _resolve_training(training)
    return ResolvedConfig(data=data, sources=cfg.sources)


def _get_or_none(data: dict, dotted: str) -> object:
    """Return the value at a dotted path, or ``None`` if it does not exist.

    Args:
        data (dict): The config.
        dotted (str): The path.

    Returns:
        object: The value, or ``None``.
    """
    try:
        return get_path(data, dotted)
    except KeyError:
        return None


def _fill_args(entry: registry.Entry | None, args: object) -> None:
    """Add an entry's signature defaults to ``args`` where they are absent.

    Args:
        entry (registry.Entry | None): The component, or ``None`` if unknown.
        args (object): The config's args mapping, changed in place. Anything
            other than a dict (such as ``from_pretrained``) is left alone.
    """
    if entry is None or not isinstance(args, dict):
        return
    for key, value in registry.signature_defaults(entry).items():
        args.setdefault(key, value)


def _resolve_dataset_spec(spec: object) -> None:
    """Fill defaults into one split's dataset or mixture spec.

    Args:
        spec (object): The spec, changed in place.
    """
    if not isinstance(spec, dict):
        return
    members = spec.get("mixture")
    if isinstance(members, list):
        spec.setdefault(
            "length", registry.signature_defaults(registry.MIXTURE)["length"]
        )
    else:
        members = [spec]
    for member in members:
        if isinstance(member, dict) and isinstance(member.get("dataset"), str):
            member.setdefault("args", {})
            _fill_args(registry.get("dataset", member["dataset"]), member["args"])


def _resolve_training(training: dict) -> None:
    """Fill the defaults of the ``training`` block.

    Args:
        training (dict): The block, changed in place.
    """
    for key in ("scheduler", "ema", "grad_clip"):
        training.setdefault(key, None)
    epochs = training.get("epochs")
    if isinstance(epochs, dict) and "total" in epochs:
        epochs.setdefault("cycle", epochs["total"])

    entry = None
    if isinstance(training.get("epoch_fn"), str):
        entry = registry.get("epoch_fn", training["epoch_fn"])
    if isinstance(training.setdefault("epoch_args", {}), dict):
        _fill_args(entry, training["epoch_args"])

    ema = training.get("ema")
    if isinstance(ema, dict):
        for key, value in registry.ema_defaults(entry).items():
            ema.setdefault(key, value)
