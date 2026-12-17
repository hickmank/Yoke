"""The discovery API: what a config can name, as JSON-ready data.

:func:`catalog` describes every registered component: its parameters (type,
default, and docstring text), the contract or call family it has, and the
components it is compatible with. An agent reads this instead of the source to
compose a config. ``yoke-config catalog --json`` prints it.
"""

import inspect
import re

from yoke.config import registry
from yoke.config.validate import describe_type

#: ``name (type): text`` at the start of a Google-style ``Args:`` entry.
_ARG_LINE = re.compile(r"^(?P<name>\*{0,2}\w+)\s*(?:\([^)]*\))?\s*:\s*(?P<text>.*)$")


def catalog(kind: str | None = None, name: str | None = None) -> dict:
    """Describe registered components, contracts, families, and constants.

    Args:
        kind (str | None): Only this kind (``dataset``, ``model``, ``loss``,
            ``epoch_fn``, ``optimizer``, ``scheduler``). Defaults to all.
        name (str | None): Only components with this name.

    Returns:
        dict: ``{"components": {kind: [entry, ...]}, "contracts": ...,
            "families": ..., "constants": ..., "loss_shapes": ...}``, using
            only JSON types.

    Raises:
        ValueError: If ``kind`` is not a registry kind.
    """
    if kind is not None and kind not in registry.REGISTRY:
        allowed = ", ".join(registry.REGISTRY)
        raise ValueError(f"Unknown kind {kind!r}. Allowed kinds: {allowed}.")
    kinds = [kind] if kind else list(registry.REGISTRY)
    components = {
        k: [
            describe_entry(entry)
            for entry in registry.REGISTRY[k].values()
            if name is None or entry.name == name
        ]
        for k in kinds
    }
    return {
        "components": components,
        "contracts": {
            cname: {
                "batch": contract.summary,
                "model_family": contract.family,
                "input_frames": contract.frames,
                "datasets": registry.datasets_for(cname),
                "epoch_fns": registry.epoch_fns_for(cname),
            }
            for cname, contract in registry.CONTRACTS.items()
        },
        "families": dict(registry.FAMILIES),
        "constants": {c: registry.constant(c) for c in registry.CONSTANTS},
        "loss_shapes": list(registry.LOSS_SHAPES),
    }


def describe_entry(entry: registry.Entry) -> dict:
    """Describe one registered component.

    Args:
        entry (registry.Entry): The component.

    Returns:
        dict: JSON-ready description; see :func:`catalog`.
    """
    target = entry.load()
    docs = param_docs(target)
    params = []
    for pname, param in registry.settable_params(entry).items():
        adapter = entry.adapters.get(pname)
        annotation = adapter.yaml_type if adapter else param.annotation
        item = {"name": pname, "type": describe_type(annotation)}
        if param.default is param.empty:
            item["required"] = True
        else:
            default = (
                adapter.to_yaml(param.default)
                if adapter
                else registry._to_list(param.default)
            )
            if registry.is_yaml_value(default):
                item["default"] = default
            else:
                # Not expressible in YAML; the component's own default applies.
                item["default_repr"] = repr(param.default)
        if pname in entry.filelist_args:
            item["accepts_series"] = True
        if docs.get(pname):
            item["doc"] = docs[pname]
        params.append(item)

    described = {
        "name": entry.name,
        "kind": entry.kind,
        "target": entry.target.replace(":", "."),
        "summary": entry.describe(),
        "params": params,
        "accepts_extra_args": registry.accepts_extra_args(entry),
        "supplied_by_yoke": list(entry.supplied),
        "constraints": [_first_line(check) for check in entry.constraints],
    }
    if entry.kind == "dataset":
        described["contract"] = entry.contract
        described["epoch_fns"] = registry.epoch_fns_for(entry.contract)
    elif entry.kind == "model":
        described["family"] = entry.family
        described["call"] = registry.FAMILIES[entry.family]
        described["epoch_fns"] = [
            label
            for cname, contract in registry.CONTRACTS.items()
            if contract.family == entry.family
            for label in registry.epoch_fns_for(cname)
        ]
    elif entry.kind == "loss":
        described["output_shapes"] = dict(entry.loss_shapes)
    elif entry.kind == "epoch_fn":
        described["selector"] = entry.selector
        described["supports_ema"] = entry.supports_ema
        described["supports_grad_clip"] = entry.supports_grad_clip
        described["variants"] = [
            {
                "key": key,
                "label": registry.variant_label(entry, key),
                "contract": variant.contract,
                "loss_shapes": list(variant.loss_shapes),
                "requires": list(variant.requires),
                "datasets": registry.datasets_for(variant.contract),
                "models": registry.models_for(
                    registry.CONTRACTS[variant.contract].family
                ),
                "losses": registry.losses_for(variant.loss_shapes),
            }
            for key, variant in entry.variants.items()
        ]
    return described


def param_docs(target: object) -> dict[str, str]:
    """Read parameter descriptions from a Google-style ``Args:`` section.

    For a class, the class docstring is read, then ``__init__``'s.

    Args:
        target (object): A class or function.

    Returns:
        dict[str, str]: One-paragraph description per parameter name.
    """
    sources = [target.__doc__]
    if inspect.isclass(target):
        sources.append(target.__init__.__doc__)
    docs: dict[str, str] = {}
    for doc in sources:
        for pname, text in _args_section(inspect.cleandoc(doc or "")).items():
            docs.setdefault(pname, text)
    return docs


def _args_section(doc: str) -> dict[str, str]:
    """Parse the ``Args:`` section of one cleaned docstring.

    Args:
        doc (str): A docstring with common indentation removed.

    Returns:
        dict[str, str]: Description per parameter name.
    """
    docs: dict[str, str] = {}
    lines = doc.splitlines()
    if "Args:" not in (line.strip() for line in lines):
        return docs
    start = [line.strip() for line in lines].index("Args:") + 1
    entry_indent = None
    current = None
    for line in lines[start:]:
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip())
        if indent == 0:
            break  # The next section (Returns:, Raises:, ...).
        if entry_indent is None:
            entry_indent = indent
        match = _ARG_LINE.match(line.strip()) if indent == entry_indent else None
        if match:
            current = match.group("name").lstrip("*")
            docs[current] = match.group("text").strip()
        elif current is not None:
            docs[current] = f"{docs[current]} {line.strip()}".strip()
    return docs


def _first_line(func: object) -> str:
    """Return the first docstring line of a function.

    Args:
        func (object): The function.

    Returns:
        str: The summary line, or the function name if it has no docstring.
    """
    doc = (getattr(func, "__doc__", None) or "").strip()
    return doc.splitlines()[0] if doc else getattr(func, "__name__", repr(func))
