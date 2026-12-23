"""The table of components a Yoke config may name.

A config names components (datasets, models, losses, epoch functions,
optimizers, LR schedulers) by their **Python names** (decision D3). This module
is the one place that maps those names to code and says how they fit together.
It is an explicit table rather than decorators, so that reviewers and agents can
read it in one place and so that it is complete without importing every module.

Each :class:`Entry` holds a lazy ``"module:Name"`` target plus metadata:

- **datasets**: the batch contract they return;
- **models**: their forward-call family;
- **losses**: their output shape for each ``reduction``;
- **epoch functions**: the contract, loss shapes, and model family they
  accept, per *variant* (``train_DDP_loderunner_epoch`` changes contract with
  its ``dataset`` tag), and whether they support EMA and gradient clipping;
- for all kinds: arguments Yoke supplies itself, hidden arguments, adapters
  for YAML-unfriendly argument types, and constraints.

**Contract names are exactly those of the table in
``skills/shared/batch_contracts.md``**; ``tests/config/test_registry.py``
checks that the two agree.

**Adding a component** means adding an entry here, in the same change as the
component and its tests. Components deliberately left out are listed in
:data:`UNREGISTERED` with a reason, and a completeness test fails on any public
component that is in neither table.

Nothing here does torch work. Targets are imported only when an entry is used,
and constraints are pure Python checks on config values.
"""

import importlib
import inspect
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

import numpy as np

from yoke.config.errors import ConfigError

# ---------------------------------------------------------------------------
# Contracts and model families
# ---------------------------------------------------------------------------

#: Model forward-call families, from the forward signatures in
#: ``skills/yoke-model/reference/model_catalog.md``. The list is fixed: a new
#: model fits one of these, or its skill adds a family here.
FAMILIES: dict[str, str] = {
    "loderunner": "model(x, in_vars, out_vars, lead_times)",
    "diffusion_loderunner": (
        "model(x, y_tau, in_vars, out_vars, lead_times, diffusion_time)"
    ),
    "single": "model(x)",
    "hybrid": "model(y, h1, h2) -> Tensor",
    "hybrid_policy": "model(y, h1, h2) -> distribution with .mean",
}


@dataclass(frozen=True)
class Contract:
    """A batch contract: what a dataset returns and what consumes it.

    Args:
        family (str): The model family (:data:`FAMILIES`) its datasteps call.
        frames (int | None): Input frames the model must take
            (``num_input_frames``), if the contract fixes it.
        summary (str): The batch tuple, for the catalog.
    """

    family: str
    frames: int | None = None
    summary: str = ""


#: Batch contracts, keyed by their name in ``batch_contracts.md``.
CONTRACTS: dict[str, Contract] = {
    "array": Contract("single", summary="(inpt, truth)"),
    "scalar": Contract("single", summary="(inpt, truth), truth (B,)"),
    "loderunner 1-step": Contract("loderunner", 1, "(start_img, end_img, Dt)"),
    "loderunner cylex": Contract(
        "loderunner", 1, "(start_img, channel_map, end_img, channel_map, Dt)"
    ),
    "loderunner scheduled": Contract("loderunner", 1, "(img_seq, Dt)"),
    "loderunner 2-frame": Contract(
        "loderunner", 2, "(input_frames, end_img, lead_times)"
    ),
    "loderunner 2-frame varchan": Contract(
        "loderunner",
        2,
        "(input_frames, end_img, lead_times, channel_map, dataset_id)",
    ),
    "diffusion loderunner": Contract(
        "diffusion_loderunner", summary="(x, y_tau, noise, lead_times, tau)"
    ),
    "lsc reward": Contract("hybrid", summary="(state_y, stateH, targetH, reward)"),
    "lsc policy": Contract(
        "hybrid_policy", summary="(state_y, stateH, targetH, x_true)"
    ),
}

#: Loss output shapes, as declared per ``reduction`` by loss entries.
#: ``elementwise`` is the input shape; ``(B,C)``/``(B,1)``/``(B,)`` are per
#: sample (and channel); ``scalar`` is fully reduced.
LOSS_SHAPES = ("elementwise", "(B,C)", "(B,1)", "(B,)", "scalar")

#: Keyword arguments ``HarnessTrainer`` passes to every epoch function
#: (``HarnessTrainer._epoch_call_kwargs``). ``epoch_args`` may not set them.
TRAINER_EPOCH_KWARGS = (
    "training_data",
    "validation_data",
    "num_train_batches",
    "num_val_batches",
    "model",
    "optimizer",
    "loss_fn",
    "LRsched",
    "epochIDX",
    "train_per_val",
    "train_rcrd_filename",
    "val_rcrd_filename",
    "device",
    "rank",
    "world_size",
)

#: Extra keywords the trainer passes when an EMA shadow exists.
EMA_EPOCH_KWARGS = ("ema_model", "global_step")

# ---------------------------------------------------------------------------
# Adapters
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Adapter:
    """Converts a YAML value into the argument type a component needs.

    Args:
        name (str): Short name, shown in the catalog.
        yaml_type (object): The annotation the *config* value must satisfy,
            used for type checks instead of the parameter's own annotation.
        convert (Callable[[object], object]): YAML value to argument value,
            applied when the component is built.
        to_yaml (Callable[[object], object]): Argument value (such as a
            signature default) back to a YAML value, for the resolved config.
    """

    name: str
    yaml_type: object
    convert: Callable[[object], object]
    to_yaml: Callable[[object], object]


def _to_list(value: object) -> object:
    """Convert tuples and arrays to lists, recursing into lists and dicts.

    Args:
        value (object): A value.

    Returns:
        object: The value with every tuple or array turned into a list.
    """
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, list | tuple):
        return [_to_list(item) for item in value]
    if isinstance(value, dict):
        return {key: _to_list(item) for key, item in value.items()}
    return value


#: ``list[str]`` -> ``np.ndarray`` (for example ``hydro_fields``).
STR_ARRAY = Adapter("str_array", list[str], np.array, _to_list)
#: ``list`` -> ``tuple`` (for example ``image_size``, ``betas``).
INT_PAIR = Adapter("tuple", tuple[int, int], tuple, _to_list)
FLOAT_PAIR = Adapter("tuple", tuple[float, float], tuple, _to_list)

# ---------------------------------------------------------------------------
# Entries
# ---------------------------------------------------------------------------

#: A constraint: given the config (with defaults filled) and the contract the
#: epoch function selected (``None`` if unknown), return the problems found.
Constraint = Callable[[Mapping, str | None], list[ConfigError]]


@dataclass(frozen=True)
class Variant:
    """One contract an epoch function can consume.

    Args:
        contract (str): A :data:`CONTRACTS` key.
        loss_shapes (tuple[str, ...]): Loss output shapes it accepts.
        datasteps (tuple[str, ...]): Dotted names of the datasteps it calls,
            checked against ``batch_contracts.md``. Left empty for variants of
            ``train_DDP_loderunner_epoch``, whose datasteps come from
            ``DATASTEP_FN``.
        requires (tuple[str, ...]): ``epoch_args`` that must be set (not null)
            for this variant.
    """

    contract: str
    loss_shapes: tuple[str, ...]
    datasteps: tuple[str, ...] = ()
    requires: tuple[str, ...] = ()


@dataclass(frozen=True)
class Entry:
    """A registered component.

    Args:
        kind (str): ``dataset``, ``model``, ``loss``, ``epoch_fn``,
            ``optimizer``, or ``scheduler``.
        name (str): The config name, which is the Python name.
        target (str): ``"module:attribute"`` to import.
        summary (str): One line for the catalog. Defaults to the first line of
            the target's docstring.
        contract (str | None): Datasets: the contract they return.
        family (str | None): Models: their :data:`FAMILIES` key.
        loss_shapes (Mapping[str, str]): Losses: output shape per
            ``reduction`` value.
        variants (Mapping[str | None, Variant]): Epoch functions: their
            variants, keyed by the value of ``selector`` (``None`` key if there
            is no selector).
        selector (str | None): Epoch functions: the argument choosing the
            variant, for example ``dataset``.
        supports_ema (bool): Epoch functions: whether they update an EMA.
        supports_grad_clip (bool): Epoch functions: whether they clip grads.
        supplied (tuple[str, ...]): Arguments Yoke passes itself; they may not
            appear in the config.
        exclude (tuple[str, ...]): Arguments hidden from configs (deprecated or
            backend-tuning options); the component's defaults apply.
        adapters (Mapping[str, Adapter]): Per-argument type adapters.
        filelist_args (tuple[str, ...]): Datasets: arguments that take a
            filelist path and so may be given as ``{series: [...]}``.
        path_args (tuple[str, ...]): Datasets: arguments naming a file or
            directory that must exist (checked by ``--check-paths``).
        frame_files (tuple[str, str] | None): Datasets: ``(directory argument,
            filename pattern)`` of per-sample data files, with ``{prefix}`` and
            ``{index}`` placeholders. ``--check-paths`` looks for a few of them.
        constraints (tuple[Constraint, ...]): Extra checks run when the entry
            is used.
    """

    kind: str
    name: str
    target: str
    summary: str = ""
    contract: str | None = None
    family: str | None = None
    loss_shapes: Mapping[str, str] = field(default_factory=dict)
    variants: Mapping[str | None, Variant] = field(default_factory=dict)
    selector: str | None = None
    supports_ema: bool = False
    supports_grad_clip: bool = False
    supplied: tuple[str, ...] = ()
    exclude: tuple[str, ...] = ()
    adapters: Mapping[str, Adapter] = field(default_factory=dict)
    filelist_args: tuple[str, ...] = ()
    path_args: tuple[str, ...] = ()
    frame_files: tuple[str, str] | None = None
    constraints: tuple[Constraint, ...] = ()

    def load(self) -> object:
        """Import and return the target class or function.

        Returns:
            object: The component.
        """
        module, _, attr = self.target.partition(":")
        return getattr(importlib.import_module(module), attr)

    def describe(self) -> str:
        """Return the catalog summary line.

        Returns:
            str: ``summary``, or the first line of the target's docstring.
        """
        if self.summary:
            return self.summary
        doc = (self.load().__doc__ or "").strip()
        return doc.splitlines()[0] if doc else ""


# ---------------------------------------------------------------------------
# Named constants
# ---------------------------------------------------------------------------

#: Constants a config may use as a value: ``default_vars: {const: NAME}``.
CONSTANTS: dict[str, str] = {
    "CANONICAL_FIELDS": "yoke.datasets.pagosa_fields:CANONICAL_FIELDS",
    "THERMO_KINDS": "yoke.datasets.pagosa_fields:THERMO_KINDS",
    "KINEMATIC_FIELDS": "yoke.datasets.pagosa_fields:KINEMATIC_FIELDS",
}


def constant(name: str) -> object:
    """Return a named constant's value, as YAML types (tuples become lists).

    Args:
        name (str): A :data:`CONSTANTS` key.

    Returns:
        object: The value.

    Raises:
        KeyError: If ``name`` is not a registered constant.
    """
    module, _, attr = CONSTANTS[name].partition(":")
    return _to_list(getattr(importlib.import_module(module), attr))


def expand_constants(value: object) -> object:
    """Replace every ``{const: NAME}`` in a value by the constant's value.

    Unknown names are left in place; the validator reports them.

    Args:
        value (object): A config value.

    Returns:
        object: The value with known constants expanded.
    """
    if isinstance(value, dict):
        if set(value) == {"const"} and value["const"] in CONSTANTS:
            return constant(value["const"])
        return {key: expand_constants(item) for key, item in value.items()}
    if isinstance(value, list):
        return [expand_constants(item) for item in value]
    return value


# ---------------------------------------------------------------------------
# Constraints
# ---------------------------------------------------------------------------


def _model_args(cfg: Mapping) -> Mapping | None:
    """Return ``model.args`` with constants expanded, or ``None`` if unknown.

    Args:
        cfg (Mapping): The config.

    Returns:
        Mapping | None: The args, or ``None`` for ``from_pretrained`` (the args
            are only known once the checkpoint is read).
    """
    args = cfg.get("model", {}).get("args", {})
    return expand_constants(args) if isinstance(args, Mapping) else None


def _dataset_args(cfg: Mapping, name: str) -> list[tuple[str, Mapping]]:
    """Return ``(path, args)`` for every use of dataset ``name`` in the config.

    Args:
        cfg (Mapping): The config.
        name (str): Dataset name.

    Returns:
        list[tuple[str, Mapping]]: One pair per split or mixture member.
    """
    found = []
    for split, spec in cfg.get("data", {}).items():
        members = spec.get("mixture") if isinstance(spec, Mapping) else None
        if isinstance(members, list):
            pairs = [(f"data.{split}.mixture.{i}", m) for i, m in enumerate(members)]
        else:
            pairs = [(f"data.{split}", spec)]
        for path, member in pairs:
            if isinstance(member, Mapping) and member.get("dataset") == name:
                found.append((f"{path}.args", member.get("args") or {}))
    return found


def batch_size_one(cfg: Mapping, contract: str | None) -> list[ConfigError]:
    """Variable-channel batches must have ``training.batch_size == 1``.

    Each sample carries its own channel map, and a batch must share one.

    Args:
        cfg (Mapping): The config.
        contract (str | None): The selected contract (unused).

    Returns:
        list[ConfigError]: The problems found.
    """
    size = cfg.get("training", {}).get("batch_size")
    if size in (None, 1):
        return []
    return [
        ConfigError(
            "training.batch_size",
            "constraint",
            f"Variable-channel datasets need batch_size 1, not {size}.",
            "Set training.batch_size: 1.",
        )
    ]


def canonical_default_vars(cfg: Mapping, contract: str | None) -> list[ConfigError]:
    """The model's ``default_vars`` must be the canonical PAGOSA vocabulary.

    The canonical datasets return channel indices into ``CANONICAL_FIELDS``.

    Args:
        cfg (Mapping): The config.
        contract (str | None): The selected contract (unused).

    Returns:
        list[ConfigError]: The problems found.
    """
    args = _model_args(cfg)
    if args is None or "default_vars" not in args:
        return []
    if args["default_vars"] == constant("CANONICAL_FIELDS"):
        return []
    return [
        ConfigError(
            "model.args.default_vars",
            "constraint",
            "Canonical PAGOSA datasets index channels into CANONICAL_FIELDS, so "
            "the model's default_vars must be exactly that list.",
            "Use default_vars: {const: CANONICAL_FIELDS}.",
        )
    ]


def tabular_dims(cfg: Mapping, contract: str | None) -> list[ConfigError]:
    """The model's input/output sizes must match the table's column counts.

    Also checks ``0 <= fold < n_folds``.

    Args:
        cfg (Mapping): The config.
        contract (str | None): The selected contract (unused).

    Returns:
        list[ConfigError]: The problems found.
    """
    errors = []
    model = _model_args(cfg) or {}
    uses = _dataset_args(cfg, "TabularCSV_DataSet")
    # The model is sized once, so compare it with the first (training) use only.
    for index, (path, args) in enumerate(uses):
        dims = (("input_dim", "input_cols"), ("output_dim", "target_cols"))
        for dim, cols in dims if index == 0 else ():
            columns = args.get(cols)
            if isinstance(columns, list) and isinstance(model.get(dim), int):
                if model[dim] != len(columns):
                    errors.append(
                        ConfigError(
                            f"model.args.{dim}",
                            "constraint",
                            f"model.args.{dim} is {model[dim]}, but {path}.{cols} "
                            f"has {len(columns)} columns.",
                            f"Set model.args.{dim}: {len(columns)}.",
                        )
                    )
        fold, n_folds = args.get("fold", 0), args.get("n_folds", 5)
        if isinstance(fold, int) and isinstance(n_folds, int):
            if not 0 <= fold < n_folds:
                errors.append(
                    ConfigError(
                        f"{path}.fold",
                        "constraint",
                        f"fold {fold} is outside [0, {n_folds}).",
                        f"Use a fold from 0 to {n_folds - 1}.",
                    )
                )
    return errors


def lsc_dir_trailing_slash(cfg: Mapping, contract: str | None) -> list[ConfigError]:
    """``LSC_NPZ_DIR`` must end with ``/`` for the ``LSC_rho2rho`` datasets.

    They join the directory and file names as strings, not as paths.

    Args:
        cfg (Mapping): The config.
        contract (str | None): The selected contract (unused).

    Returns:
        list[ConfigError]: The problems found.
    """
    errors = []
    for name in ("LSC_rho2rho_temporal_DataSet", "LSC_rho2rho_temporal_2frame_DataSet"):
        for path, args in _dataset_args(cfg, name):
            directory = args.get("LSC_NPZ_DIR")
            if isinstance(directory, str) and not directory.endswith("/"):
                errors.append(
                    ConfigError(
                        f"{path}.LSC_NPZ_DIR",
                        "constraint",
                        f"{name} joins LSC_NPZ_DIR and file names as strings, so "
                        "the directory must end with '/'.",
                        f"Use {directory}/",
                    )
                )
    return errors


def vit_shape(cfg: Mapping, contract: str | None) -> list[ConfigError]:
    """LodeRunnerViT's head sizes must multiply out, and frames must match.

    ``embed_dim == num_attention_heads * attention_head_dim`` (asserted by the
    model), ``num_input_frames`` is 1 or 2, and it equals the frames the
    selected contract feeds the model.

    Args:
        cfg (Mapping): The config.
        contract (str | None): The selected contract.

    Returns:
        list[ConfigError]: The problems found.
    """
    args = _model_args(cfg)
    if args is None:
        return []
    errors = []
    dims = [args.get(k) for k in ("embed_dim", "num_attention_heads")]
    head_dim = args.get("attention_head_dim")
    if all(isinstance(v, int) for v in [*dims, head_dim]):
        if dims[0] != dims[1] * head_dim:
            errors.append(
                ConfigError(
                    "model.args.attention_head_dim",
                    "constraint",
                    f"embed_dim ({dims[0]}) must equal num_attention_heads "
                    f"({dims[1]}) * attention_head_dim ({head_dim}).",
                    "Set attention_head_dim to embed_dim / num_attention_heads"
                    + (
                        f" = {dims[0] // dims[1]}."
                        if dims[1] and dims[0] % dims[1] == 0
                        else "; embed_dim must be divisible by the head count."
                    ),
                )
            )
    frames = args.get("num_input_frames")
    if frames not in (1, 2):
        errors.append(
            ConfigError(
                "model.args.num_input_frames",
                "constraint",
                f"num_input_frames must be 1 or 2, not {frames!r}.",
                "Allowed values: 1, 2.",
            )
        )
    elif contract in CONTRACTS and CONTRACTS[contract].frames not in (None, frames):
        need = CONTRACTS[contract].frames
        errors.append(
            ConfigError(
                "model.args.num_input_frames",
                "incompatible",
                f"The {contract!r} contract feeds {need} input frame(s), but "
                f"num_input_frames is {frames}.",
                f"Set model.args.num_input_frames: {need}.",
            )
        )
    return errors


def channel_map_in_range(cfg: Mapping, contract: str | None) -> list[ConfigError]:
    """``epoch_args.channel_map`` must index into the model's ``default_vars``.

    Args:
        cfg (Mapping): The config.
        contract (str | None): The selected contract (unused).

    Returns:
        list[ConfigError]: The problems found.
    """
    channel_map = cfg.get("training", {}).get("epoch_args", {}).get("channel_map")
    names = (_model_args(cfg) or {}).get("default_vars")
    if not (isinstance(channel_map, list) and isinstance(names, list)):
        return []
    bad = [i for i in channel_map if not (isinstance(i, int) and 0 <= i < len(names))]
    if not bad:
        return []
    return [
        ConfigError(
            "training.epoch_args.channel_map",
            "constraint",
            f"channel_map entries {bad} are not indices into the model's "
            f"{len(names)} default_vars.",
            f"Use integers from 0 to {len(names) - 1}.",
        )
    ]


# ---------------------------------------------------------------------------
# The table
# ---------------------------------------------------------------------------

_DATASETS = "yoke.datasets"
_EPOCH = "yoke.utils.training.epoch"
_DATASTEP = "yoke.utils.training.datastep"

_LODERUNNER_EPOCH_ARGS_DOC = (
    "Variant chosen by epoch_args.dataset (DATASTEP_FN key in "
    "yoke.utils.training.epoch.loderunner)."
)

_ENTRIES: tuple[Entry, ...] = (
    # --- datasets ---------------------------------------------------------
    Entry(
        "dataset",
        "TabularCSV_DataSet",
        f"{_DATASETS}.tabular_csv:TabularCSV_DataSet",
        contract="array",
        path_args=("csv_path",),
        constraints=(tabular_dims,),
    ),
    Entry(
        "dataset",
        "CYL_2frame_canonical_DataSet",
        f"{_DATASETS}.pagosa_2frame:CYL_2frame_canonical_DataSet",
        contract="loderunner 2-frame varchan",
        filelist_args=("file_prefix_list",),
        path_args=("npz_dir", "csv_filepath"),
        frame_files=("npz_dir", "{prefix}_pvi_idx{index:05d}.npz"),
        constraints=(batch_size_one, canonical_default_vars),
    ),
    Entry(
        "dataset",
        "LSC_2frame_canonical_DataSet",
        f"{_DATASETS}.pagosa_2frame:LSC_2frame_canonical_DataSet",
        contract="loderunner 2-frame varchan",
        filelist_args=("file_prefix_list",),
        path_args=("LSC_NPZ_DIR",),
        frame_files=("LSC_NPZ_DIR", "{prefix}_pvi_idx{index:05d}.npz"),
        constraints=(batch_size_one, canonical_default_vars),
    ),
    Entry(
        "dataset",
        "LSC_rho2rho_temporal_DataSet",
        f"{_DATASETS}.lsc_dataset:LSC_rho2rho_temporal_DataSet",
        contract="loderunner 1-step",
        filelist_args=("file_prefix_list",),
        path_args=("LSC_NPZ_DIR",),
        frame_files=("LSC_NPZ_DIR", "{prefix}_pvi_idx{index:05d}.npz"),
        adapters={"hydro_fields": STR_ARRAY},
        constraints=(lsc_dir_trailing_slash,),
    ),
    Entry(
        "dataset",
        "LSC_rho2rho_temporal_2frame_DataSet",
        f"{_DATASETS}.lsc_dataset:LSC_rho2rho_temporal_2frame_DataSet",
        contract="loderunner 2-frame",
        filelist_args=("file_prefix_list",),
        path_args=("LSC_NPZ_DIR",),
        frame_files=("LSC_NPZ_DIR", "{prefix}_pvi_idx{index:05d}.npz"),
        adapters={"hydro_fields": STR_ARRAY},
        constraints=(lsc_dir_trailing_slash,),
    ),
    # --- models -------------------------------------------------------------
    Entry(
        "model",
        "LodeRunnerViT",
        "yoke.models.vit.swin.bomberman:LodeRunnerViT",
        family="loderunner",
        adapters={
            "image_size": INT_PAIR,
            "patch_size": INT_PAIR,
            "rope_scale": FLOAT_PAIR,
        },
        constraints=(vit_shape, channel_map_in_range),
    ),
    Entry("model", "SwiGLU_mlp", "yoke.models.mlp:SwiGLU_mlp", family="single"),
    # --- losses ---------------------------------------------------------------
    Entry(
        "loss",
        "LpLoss",
        "yoke.losses.lp_loss:LpLoss",
        loss_shapes={
            "none": "(B,C)",
            "channel_mean": "(B,)",
            "mean": "scalar",
            "sum": "scalar",
        },
    ),
    Entry(
        "loss",
        "VectorLpLoss",
        "yoke.losses.lp_loss:VectorLpLoss",
        loss_shapes={"none": "(B,1)", "mean": "scalar", "sum": "scalar"},
    ),
    Entry(
        "loss",
        "MSELoss",
        "torch.nn:MSELoss",
        summary="Mean squared error (torch.nn.MSELoss). Use reduction: none.",
        loss_shapes={"none": "elementwise", "mean": "scalar", "sum": "scalar"},
        exclude=("size_average", "reduce"),
    ),
    Entry(
        "loss",
        "L1Loss",
        "torch.nn:L1Loss",
        summary="Mean absolute error (torch.nn.L1Loss). Use reduction: none.",
        loss_shapes={"none": "elementwise", "mean": "scalar", "sum": "scalar"},
        exclude=("size_average", "reduce"),
    ),
    # --- epoch functions ------------------------------------------------------
    Entry(
        "epoch_fn",
        "train_DDP_array_epoch",
        f"{_EPOCH}.array_output:train_DDP_array_epoch",
        variants={
            None: Variant(
                "array",
                ("elementwise", "(B,C)", "(B,1)"),
                datasteps=(
                    f"{_DATASTEP}.array_output.train_DDP_array_datastep",
                    f"{_DATASTEP}.array_output.eval_DDP_array_datastep",
                ),
            )
        },
        supplied=TRAINER_EPOCH_KWARGS,
    ),
    Entry(
        "epoch_fn",
        "train_DDP_loderunner_epoch",
        f"{_EPOCH}.loderunner:train_DDP_loderunner_epoch",
        summary="DDP LodeRunner epoch. " + _LODERUNNER_EPOCH_ARGS_DOC,
        selector="dataset",
        variants={
            "pli": Variant(
                "loderunner 1-step", ("elementwise",), requires=("channel_map",)
            ),
            "pli_2frame": Variant(
                "loderunner 2-frame", ("elementwise",), requires=("channel_map",)
            ),
            "pli_2frame_lp": Variant(
                "loderunner 2-frame", ("(B,C)",), requires=("channel_map",)
            ),
            "cylex": Variant("loderunner cylex", ("elementwise",)),
            "flyerplate": Variant("loderunner cylex", ("elementwise",)),
        },
        supports_ema=True,
        supports_grad_clip=True,
        supplied=(
            *TRAINER_EPOCH_KWARGS,
            *EMA_EPOCH_KWARGS,
            "ema_update_after_step",
            "grad_clip",
        ),
    ),
    Entry(
        "epoch_fn",
        "train_DDP_loderunner_multidataset_epoch",
        f"{_EPOCH}.loderunner:train_DDP_loderunner_multidataset_epoch",
        variants={
            None: Variant(
                "loderunner 2-frame varchan",
                ("(B,C)",),
                datasteps=(
                    f"{_DATASTEP}.loderunner.train_DDP_loderunner_2frame_varchan_datastep",
                    f"{_DATASTEP}.loderunner.eval_DDP_loderunner_2frame_varchan_datastep",
                ),
            )
        },
        supports_ema=True,
        supports_grad_clip=True,
        supplied=(
            *TRAINER_EPOCH_KWARGS,
            *EMA_EPOCH_KWARGS,
            "ema_update_after_step",
            "grad_clip",
        ),
    ),
    Entry(
        "epoch_fn",
        "train_lsc_reward_epoch",
        f"{_EPOCH}.lsc_reward:train_lsc_reward_epoch",
        variants={
            None: Variant(
                "lsc reward",
                ("elementwise", "(B,1)"),
                datasteps=(
                    f"{_DATASTEP}.lsc_reward.train_lsc_reward_datastep",
                    f"{_DATASTEP}.lsc_reward.eval_lsc_reward_datastep",
                ),
            )
        },
        supplied=TRAINER_EPOCH_KWARGS,
    ),
    Entry(
        "epoch_fn",
        "train_lsc_policy_epoch",
        f"{_EPOCH}.lsc_policy:train_lsc_policy_epoch",
        variants={
            None: Variant(
                "lsc policy",
                ("elementwise", "(B,1)"),
                datasteps=(
                    f"{_DATASTEP}.lsc_policy.train_lsc_policy_datastep",
                    f"{_DATASTEP}.lsc_policy.eval_lsc_policy_datastep",
                ),
            )
        },
        supplied=TRAINER_EPOCH_KWARGS,
        # ``blocks`` holds predicate callables, which a config cannot express.
        exclude=("blocks",),
    ),
    # --- optimizers -----------------------------------------------------------
    Entry(
        "optimizer",
        "AdamW",
        "torch.optim:AdamW",
        summary="AdamW (torch.optim.AdamW), Yoke's standard optimizer.",
        supplied=("params",),
        exclude=("foreach", "capturable", "differentiable", "fused"),
        adapters={"betas": FLOAT_PAIR},
    ),
    # --- schedulers -----------------------------------------------------------
    *(
        Entry(
            "scheduler",
            name,
            f"yoke.lr_schedulers:{name}",
            supplied=("optimizer", "last_epoch"),
        )
        for name in (
            "CosineWithWarmupScheduler",
            "ConstantWithWarmupScheduler",
            "WarmUpPowerDecayScheduler",
        )
    ),
)

#: The registry: ``REGISTRY[kind][name] -> Entry``.
REGISTRY: dict[str, dict[str, Entry]] = {
    kind: {}
    for kind in ("dataset", "model", "loss", "epoch_fn", "optimizer", "scheduler")
}
for _entry in _ENTRIES:
    REGISTRY[_entry.kind][_entry.name] = _entry

#: ``{mixture: [...]}`` builds this; members and weights come from the list.
MIXTURE = Entry(
    "dataset",
    "MixedDataSet",
    f"{_DATASETS}.mixed_dataset:MixedDataSet",
    supplied=("datasets", "weights"),
)

#: ``training.ema`` keys passed to :func:`yoke.utils.ema.make_ema_hooks`. The
#: build supplies the model class and the run's provenance (the resolved config
#: saved into each ``_ema.pth``), so neither is a config key.
EMA_HOOKS = Entry(
    "ema",
    "make_ema_hooks",
    "yoke.utils.ema:make_ema_hooks",
    supplied=("model_class", "companion_extra_state"),
)

#: Where each kind's name lives in a config, for error paths and messages.
KIND_PATHS = {
    "dataset": "data.<split>.dataset",
    "model": "model.name",
    "loss": "loss.name",
    "epoch_fn": "training.epoch_fn",
    "optimizer": "training.optimizer.name",
    "scheduler": "training.scheduler.name",
}

#: Public components deliberately not registered, with the reason. Keys are
#: dotted Python names. (``MixedDataSet`` is :data:`MIXTURE`, built from
#: ``{mixture: [...]}``.) The completeness test requires every public dataset,
#: loss, scheduler, and DDP epoch function to be registered or listed here.
UNREGISTERED: dict[str, str] = {
    # Datasets.
    f"{_DATASETS}.diffusion_dataset.DiffusionLSC_temporal_DataSet": (
        "its epoch function needs device tensors (script only in v1)"
    ),
    f"{_DATASETS}.jwl_dataset.CYLEX_pdv2jwl_Dataset": "takes a slice argument",
    f"{_DATASETS}.jwl_dataset.CYLEXnorm_pdv2jwl_Dataset": "takes a slice argument",
    f"{_DATASETS}.load_npz_dataset.SequentialDataSet": (
        "returns (img_seq, Dt, channel_map), which no datastep consumes"
    ),
    f"{_DATASETS}.load_npz_dataset.TemporalDataSet": "not yet needed by a config",
    f"{_DATASETS}.lsc_dataset.LSC_cntr2hfield_DataSet": "not yet needed by a config",
    f"{_DATASETS}.lsc_dataset.LSC_cntr2rho_DataSet": "not yet needed by a config",
    f"{_DATASETS}.lsc_dataset.LSC_hfield2cntr_DataSet": "not yet needed by a config",
    f"{_DATASETS}.lsc_dataset.LSC_hfield_policy_DataSet": ("not yet needed by a config"),
    f"{_DATASETS}.lsc_dataset.LSC_hfield_reward_DataSet": (
        "takes a reward_fn callable (script only in v1)"
    ),
    f"{_DATASETS}.lsc_dataset.LSC_rho2rho_sequential_DataSet": (
        "its scheduled-sampling epoch is not DDP"
    ),
    f"{_DATASETS}.lsc_dataset.LSC_rho2rho_temporal_2frame_normalized_DataSet": (
        "not yet needed by a config"
    ),
    f"{_DATASETS}.lsc_dataset.LSCnorm_cntr2rho_DataSet": "not yet needed by a config",
    f"{_DATASETS}.nestedcyl_dataset.PVI_SingleField_DataSet": (
        "not yet needed by a config"
    ),
    f"{_DATASETS}.pagosa_2frame.PAGOSA_2frame_DataSet": (
        "base class of the canonical datasets"
    ),
    # Losses.
    "yoke.losses.NormMSE.NormalizedMSELoss": "output shapes not yet declared",
    "yoke.losses.masked_loss.CroppedLoss2D": (
        "wraps a loss callable (script only in v1)"
    ),
    "yoke.losses.masked_loss.MaskedLossMultiplicative": (
        "takes a mask tensor (script only in v1)"
    ),
    # Models in skills/yoke-model/reference/model_catalog.md.
    "yoke.models.vit.swin.bomberman.LodeRunner": (
        "needs adapters for its window and patch arguments (script only in v1)"
    ),
    "yoke.models.vit.swin.diffusion_bomberman.DiffusionLodeRunner": (
        "its epoch function needs device tensors (script only in v1)"
    ),
    "yoke.models.CNNmodules.Image2VectorCNN": "not yet registered",
    "yoke.models.CNNmodules.Image2ScalarCNN": (
        "its scalar epoch function is not DDP (script only in v1)"
    ),
    "yoke.models.surrogateCNNmodules.tCNNsurrogate": "not yet registered",
    "yoke.models.surrogateCNNmodules.jekelCNNsurrogate": "not yet registered",
    "yoke.models.hybridCNNmodules.hybrid2vectorCNN": (
        "no registered lsc reward dataset (it takes a reward_fn callable)"
    ),
    "yoke.models.policyCNNmodules.gaussian_policyCNN": (
        "no registered lsc policy dataset yet"
    ),
    "yoke.models.mnist_model.mnist_CNN": "demo with a bespoke loop, not HarnessTrainer",
    # Epoch functions with the DDP signature.
    f"{_EPOCH}.diff_loderunner.train_DDP_diffusion_loderunner_epoch": (
        "needs in_vars/out_vars device tensors (script only in v1)"
    ),
}


def get(kind: str, name: str) -> Entry | None:
    """Return the entry for ``name`` of ``kind``, or ``None``.

    Args:
        kind (str): A :data:`REGISTRY` key.
        name (str): The component name.

    Returns:
        Entry | None: The entry, if registered.
    """
    return REGISTRY.get(kind, {}).get(name)


def names(kind: str) -> list[str]:
    """Return the registered names of one kind, sorted.

    Args:
        kind (str): A :data:`REGISTRY` key.

    Returns:
        list[str]: The names.
    """
    return sorted(REGISTRY[kind])


def settable_params(entry: Entry) -> dict[str, inspect.Parameter]:
    """Return the parameters a config may set for an entry.

    These are the target's named parameters minus those Yoke supplies
    (``supplied``), hidden ones (``exclude``), ``*args``, and ``**kwargs``.

    Args:
        entry (Entry): The entry.

    Returns:
        dict[str, inspect.Parameter]: Parameters by name, in signature order.
    """
    hidden = {*entry.supplied, *entry.exclude}
    return {
        name: param
        for name, param in inspect.signature(entry.load()).parameters.items()
        if param.kind not in (param.VAR_POSITIONAL, param.VAR_KEYWORD)
        and name not in hidden
    }


def accepts_extra_args(entry: Entry) -> bool:
    """Return whether the target takes ``**kwargs`` (any argument name).

    Args:
        entry (Entry): The entry.

    Returns:
        bool: ``True`` if unknown argument names cannot be detected.
    """
    params = inspect.signature(entry.load()).parameters.values()
    return any(param.kind is param.VAR_KEYWORD for param in params)


def is_yaml_value(value: object) -> bool:
    """Return whether a value can be written to YAML/JSON and read back.

    Args:
        value (object): A value.

    Returns:
        bool: ``True`` for null, bool, int, finite float, str, and lists or
            string-keyed dicts of those.
    """
    if value is None or isinstance(value, bool | int | str):
        return True
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, list):
        return all(is_yaml_value(item) for item in value)
    if isinstance(value, dict):
        return all(isinstance(k, str) and is_yaml_value(v) for k, v in value.items())
    return False


def signature_defaults(entry: Entry) -> dict[str, object]:
    """Return the default of every settable parameter that YAML can hold.

    Tuples and arrays become lists (through the argument's adapter, if any).
    Defaults YAML cannot hold, such as tensors, are left out: the component's
    own default then applies when it is built.

    Args:
        entry (Entry): The entry.

    Returns:
        dict[str, object]: Defaults by parameter name, in signature order.
    """
    defaults = {}
    for name, param in settable_params(entry).items():
        if param.default is param.empty:
            continue
        adapter = entry.adapters.get(name)
        value = adapter.to_yaml(param.default) if adapter else _to_list(param.default)
        if is_yaml_value(value):
            defaults[name] = value
    return defaults


def ema_defaults(epoch_entry: Entry | None) -> dict[str, object]:
    """Return the defaults of a ``training.ema`` block.

    ``max_decay``, ``inv_gamma``, and ``power`` come from
    :func:`yoke.utils.ema.make_ema_hooks`; ``update_after_step`` is the epoch
    function's ``ema_update_after_step`` default, which it applies.

    Args:
        epoch_entry (Entry | None): The epoch function, if known.

    Returns:
        dict[str, object]: Defaults by ``training.ema`` key.
    """
    defaults = signature_defaults(EMA_HOOKS)
    if epoch_entry is not None:
        params = inspect.signature(epoch_entry.load()).parameters
        step = params.get("ema_update_after_step")
        if step is not None and step.default is not step.empty:
            defaults["update_after_step"] = step.default
    return defaults


def variant_label(entry: Entry, key: str | None) -> str:
    """Name one epoch-function variant for messages and the catalog.

    Args:
        entry (Entry): The epoch function.
        key (str | None): The variant key.

    Returns:
        str: For example ``train_DDP_loderunner_epoch (dataset: pli)``.
    """
    return entry.name if key is None else f"{entry.name} ({entry.selector}: {key})"


def epoch_fns_for(contract: str) -> list[str]:
    """Return the epoch-function variants that consume a contract.

    Args:
        contract (str): A :data:`CONTRACTS` key.

    Returns:
        list[str]: Variant labels (see :func:`variant_label`).
    """
    return [
        variant_label(entry, key)
        for entry in REGISTRY["epoch_fn"].values()
        for key, variant in entry.variants.items()
        if variant.contract == contract
    ]


def datasets_for(contract: str) -> list[str]:
    """Return the registered datasets that return a contract.

    Args:
        contract (str): A :data:`CONTRACTS` key.

    Returns:
        list[str]: Dataset names.
    """
    return [e.name for e in REGISTRY["dataset"].values() if e.contract == contract]


def models_for(family: str) -> list[str]:
    """Return the registered models of a forward-call family.

    Args:
        family (str): A :data:`FAMILIES` key.

    Returns:
        list[str]: Model names.
    """
    return [e.name for e in REGISTRY["model"].values() if e.family == family]


def losses_for(shapes: tuple[str, ...]) -> list[str]:
    """Return ``"Loss (reduction: r)"`` for every way to get one of ``shapes``.

    Args:
        shapes (tuple[str, ...]): Accepted loss output shapes.

    Returns:
        list[str]: Loss and reduction pairs.
    """
    return [
        f"{e.name} (reduction: {reduction})"
        for e in REGISTRY["loss"].values()
        for reduction, shape in e.loss_shapes.items()
        if shape in shapes
    ]
