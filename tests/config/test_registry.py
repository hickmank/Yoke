"""Tests for :mod:`yoke.config.registry`: entries, contracts, completeness.

These keep the registry honest against the code it describes: every target
imports, every argument it names exists, its contracts agree with
``skills/shared/batch_contracts.md``, and no public component is silently
missing.
"""

import importlib
import inspect
import pkgutil
import re
from pathlib import Path

import numpy as np
import pytest
import torch

from yoke.config import registry
from yoke.harnesses.trainer import HarnessTrainer
from yoke.utils.training.epoch import loderunner as loderunner_epoch

REPO_ROOT = Path(__file__).resolve().parents[2]
CONTRACTS_FILE = REPO_ROOT / "skills" / "shared" / "batch_contracts.md"

_ENTRIES = [entry for kind in registry.REGISTRY.values() for entry in kind.values()]
_IDS = [f"{entry.kind}:{entry.name}" for entry in _ENTRIES]


def _contract_rows() -> list[tuple[str, str]]:
    """Return ``(contract, datastep)`` rows of the ``batch_contracts.md`` table.

    Returns:
        list[tuple[str, str]]: One pair per table row.
    """
    text = CONTRACTS_FILE.read_text()
    block = text.split("<!-- contracts:begin -->")[1].split("<!-- contracts:end -->")[0]
    rows = []
    for line in block.splitlines():
        cells = [c.strip().strip("`") for c in line.strip().strip("|").split("|")]
        if len(cells) == 3 and cells[0] not in ("contract", "---"):
            rows.append((cells[0], cells[1]))
    return rows


def _dotted(obj: object) -> str:
    """Return an object's dotted ``module.name``.

    Args:
        obj (object): A class or function.

    Returns:
        str: The dotted name.
    """
    return f"{obj.__module__}.{obj.__qualname__}"


def _registered_targets() -> set[str]:
    """Return the dotted names of all registered targets (and the mixture).

    Returns:
        set[str]: Dotted names.
    """
    targets = {entry.target.replace(":", ".") for entry in _ENTRIES}
    return targets | {registry.MIXTURE.target.replace(":", ".")}


# --- entries -------------------------------------------------------------------


@pytest.mark.parametrize("entry", _ENTRIES, ids=_IDS)
def test_entry_imports_and_names_match(entry: registry.Entry) -> None:
    """Each target imports, its name is the Python name, and it has a summary."""
    target = entry.load()
    assert target.__name__ == entry.name
    assert entry.describe()


@pytest.mark.parametrize("entry", _ENTRIES, ids=_IDS)
def test_entry_argument_names_exist(entry: registry.Entry) -> None:
    """Supplied, excluded, adapted, and filelist arguments are real parameters."""
    params = inspect.signature(entry.load()).parameters
    named = [*entry.supplied, *entry.exclude, *entry.adapters, *entry.filelist_args]
    missing = [name for name in named if name not in params]
    assert not missing, f"{entry.name} has no parameters {missing}"


@pytest.mark.parametrize("entry", _ENTRIES, ids=_IDS)
def test_entry_metadata_is_known(entry: registry.Entry) -> None:
    """Contracts, families, and loss shapes refer to the declared vocabularies."""
    if entry.kind == "dataset":
        assert entry.contract in registry.CONTRACTS
    if entry.kind == "model":
        assert entry.family in registry.FAMILIES
    if entry.kind == "loss":
        assert entry.loss_shapes
        assert set(entry.loss_shapes.values()) <= set(registry.LOSS_SHAPES)
        reduction = inspect.signature(entry.load()).parameters["reduction"]
        assert reduction.default in entry.loss_shapes
    if entry.kind == "epoch_fn":
        assert entry.variants
        assert set(registry.TRAINER_EPOCH_KWARGS) <= set(entry.supplied)
        for variant in entry.variants.values():
            assert variant.contract in registry.CONTRACTS
            assert set(variant.loss_shapes) <= set(registry.LOSS_SHAPES)


@pytest.mark.parametrize("entry", _ENTRIES, ids=_IDS)
def test_signature_defaults_are_yaml(entry: registry.Entry) -> None:
    """Filled defaults are plain YAML values and are settable parameters."""
    defaults = registry.signature_defaults(entry)
    assert all(registry.is_yaml_value(v) for v in defaults.values())
    assert set(defaults) <= set(registry.settable_params(entry))


def test_adapters_convert() -> None:
    """Adapters turn YAML lists into the Python types components need."""
    array = registry.STR_ARRAY.convert(["a", "b"])
    assert array.tolist() == ["a", "b"]
    assert registry.INT_PAIR.convert([3, 4]) == (3, 4)
    assert registry.STR_ARRAY.to_yaml(array) == ["a", "b"]
    assert registry._to_list({"a": (1, (2, 3)), "b": [np.array([4])]}) == {
        "a": [1, [2, 3]],
        "b": [[4]],
    }
    assert registry.FLOAT_PAIR.to_yaml((0.9, 0.999)) == [0.9, 0.999]


def test_constants() -> None:
    """Constants resolve to YAML values; unknown ones raise and stay unexpanded."""
    for name in registry.CONSTANTS:
        assert registry.is_yaml_value(registry.constant(name))
    fields = registry.constant("CANONICAL_FIELDS")
    assert registry.expand_constants({"a": [{"const": "CANONICAL_FIELDS"}]}) == {
        "a": [fields]
    }
    assert registry.expand_constants({"const": "NOPE"}) == {"const": "NOPE"}
    with pytest.raises(KeyError):
        registry.constant("NOPE")


def test_is_yaml_value() -> None:
    """Only YAML-representable values pass."""
    assert registry.is_yaml_value({"a": [1, 2.5, None, True, "x"]})
    assert not registry.is_yaml_value((1, 2))
    assert not registry.is_yaml_value(float("inf"))
    assert not registry.is_yaml_value({1: "a"})
    assert not registry.is_yaml_value(torch.zeros(1))


def test_ema_defaults() -> None:
    """EMA defaults come from make_ema_hooks and the epoch function."""
    epoch = registry.get("epoch_fn", "train_DDP_loderunner_multidataset_epoch")
    defaults = registry.ema_defaults(epoch)
    assert defaults["update_after_step"] == 1000
    assert defaults["max_decay"] == 0.9999
    assert "update_after_step" not in registry.ema_defaults(None)


# --- contracts -----------------------------------------------------------------


def test_contract_names_match_table() -> None:
    """Registry contract names are exactly the table's contract names."""
    assert {row[0] for row in _contract_rows()} == set(registry.CONTRACTS)


def _variant_datasteps(entry: registry.Entry, key: str | None) -> list[str]:
    """Return the dotted datasteps an epoch-function variant calls.

    Args:
        entry (registry.Entry): The epoch function.
        key (str | None): The variant key.

    Returns:
        list[str]: Dotted datastep names.
    """
    variant = entry.variants[key]
    if variant.datasteps:
        return list(variant.datasteps)
    # ``train_DDP_loderunner_epoch`` variants: the DDP datasteps of the tag.
    table = loderunner_epoch.DATASTEP_FN[key]
    module = "yoke.utils.training.datastep.loderunner"
    return [f"{module}.{table[step]}" for step in ("train_ddp", "eval_ddp")]


_VARIANTS = [
    (entry, key)
    for entry in registry.REGISTRY["epoch_fn"].values()
    for key in entry.variants
]


@pytest.mark.parametrize(
    ("entry", "key"),
    _VARIANTS,
    ids=[registry.variant_label(e, k) for e, k in _VARIANTS],
)
def test_variant_datasteps_match_table(entry: registry.Entry, key: str | None) -> None:
    """Each variant's datasteps are table rows under the variant's contract."""
    table = dict((step, contract) for contract, step in _contract_rows())
    source = inspect.getsource(entry.load())
    for step in _variant_datasteps(entry, key):
        assert table.get(step) == entry.variants[key].contract, step
        if entry.variants[key].datasteps:
            # The epoch function really calls the datasteps it is said to.
            assert step.rsplit(".", 1)[-1] in source


def test_datastep_fn_tags_are_variants() -> None:
    """Every ``DATASTEP_FN`` tag is a variant of ``train_DDP_loderunner_epoch``."""
    entry = registry.get("epoch_fn", "train_DDP_loderunner_epoch")
    assert set(entry.variants) == set(loderunner_epoch.DATASTEP_FN)
    default = inspect.signature(entry.load()).parameters[entry.selector].default
    assert default in entry.variants


def test_trainer_epoch_kwargs_match_trainer() -> None:
    """``TRAINER_EPOCH_KWARGS`` is the trainer's fixed epoch-call keyword set."""
    source = inspect.getsource(HarnessTrainer._epoch_call_kwargs)
    base = source.split("kwargs = {", 1)[1].split("}", 1)[0]
    assert re.findall(r'"(\w+)":', base) == list(registry.TRAINER_EPOCH_KWARGS)
    ema = re.findall(r'kwargs\["(\w+)"\]', source)
    assert ema == list(registry.EMA_EPOCH_KWARGS)


# --- completeness --------------------------------------------------------------


def _public_classes(package: str, base: type) -> list[str]:
    """Return dotted names of public ``base`` subclasses defined in a package.

    Args:
        package (str): Package to scan, one module level deep.
        base (type): Required base class.

    Returns:
        list[str]: Dotted class names.
    """
    pkg = importlib.import_module(package)
    found = []
    for info in pkgutil.iter_modules(pkg.__path__):
        module = importlib.import_module(f"{package}.{info.name}")
        for name, obj in inspect.getmembers(module, inspect.isclass):
            if obj.__module__ == module.__name__ and not name.startswith("_"):
                if issubclass(obj, base):
                    found.append(_dotted(obj))
    return found


def _ddp_epoch_functions() -> list[str]:
    """Return epoch functions that accept every keyword the trainer passes.

    Returns:
        list[str]: Dotted function names.
    """
    found = []
    pkg = importlib.import_module("yoke.utils.training.epoch")
    for info in pkgutil.iter_modules(pkg.__path__):
        module = importlib.import_module(f"{pkg.__name__}.{info.name}")
        for name, obj in inspect.getmembers(module, inspect.isfunction):
            if obj.__module__ != module.__name__ or not name.startswith("train_"):
                continue
            params = inspect.signature(obj).parameters
            if set(registry.TRAINER_EPOCH_KWARGS) <= set(params):
                found.append(_dotted(obj))
    return found


def _schedulers() -> list[str]:
    """Return the LR scheduler classes defined in ``yoke.lr_schedulers``.

    Returns:
        list[str]: Dotted class names.
    """
    module = importlib.import_module("yoke.lr_schedulers")
    return [
        _dotted(obj)
        for _, obj in inspect.getmembers(module, inspect.isclass)
        if obj.__module__ == module.__name__
        and issubclass(obj, torch.optim.lr_scheduler.LRScheduler)
    ]


@pytest.mark.parametrize(
    "found",
    [
        _public_classes("yoke.datasets", torch.utils.data.Dataset),
        _public_classes("yoke.losses", torch.nn.Module),
        _ddp_epoch_functions(),
        _schedulers(),
    ],
    ids=["datasets", "losses", "ddp_epoch_fns", "schedulers"],
)
def test_components_registered_or_explained(found: list[str]) -> None:
    """Every public component is registered or listed in ``UNREGISTERED``."""
    assert found
    known = _registered_targets() | set(registry.UNREGISTERED)
    missing = sorted(set(found) - known)
    assert not missing, (
        f"Register these in yoke/config/registry.py, or list them in "
        f"UNREGISTERED with a reason: {missing}"
    )


def test_unregistered_entries_are_real_and_not_registered() -> None:
    """``UNREGISTERED`` names exist, have reasons, and are not also registered."""
    for dotted, reason in registry.UNREGISTERED.items():
        module, _, name = dotted.rpartition(".")
        assert hasattr(importlib.import_module(module), name), dotted
        assert reason
    assert not set(registry.UNREGISTERED) & _registered_targets()


def test_lookup_helpers() -> None:
    """Lookup helpers find partners by contract, family, and loss shape."""
    assert "TabularCSV_DataSet" in registry.datasets_for("array")
    assert registry.epoch_fns_for("loderunner 1-step") == [
        "train_DDP_loderunner_epoch (dataset: pli)"
    ]
    assert registry.models_for("loderunner") == ["LodeRunnerViT"]
    assert "LpLoss (reduction: none)" in registry.losses_for(("(B,C)",))
    assert registry.get("model", "Nope") is None
    assert registry.names("optimizer") == ["AdamW"]
