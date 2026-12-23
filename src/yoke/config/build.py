"""Turn a resolved, validated config into a :class:`HarnessTrainer`.

:func:`build` maps each config section onto the builders and arguments
``HarnessTrainer`` already takes, so a config run goes through exactly the code
path a hand-written harness does:

- ``model`` becomes a ``model_builder`` from
  :func:`yoke.utils.builders.build_from_pretrained` (which also covers the
  plain fresh and continuation cases);
- ``data`` becomes a ``dataset_builder``; a ``mixture`` becomes a
  :class:`~yoke.datasets.mixed_dataset.MixedDataSet` of its members with
  weight > 0 (weight 0 leaves a member out), and ``{series: [...]}``
  filelists are written to files first;
- ``loss``, ``training.optimizer``, and ``training.scheduler`` become the loss,
  optimizer, and scheduler builders;
- ``training.epoch_fn``/``epoch_args``, ``grad_clip``, and ``ema`` become
  ``epoch_fn``, ``epoch_kwargs``, and EMA hooks
  (:func:`yoke.utils.ema.make_ema_hooks`);
- the remaining scalars, plus the run-identity flags of ``yoke-train``, become
  the ``args`` namespace the trainer reads.

The resolved config and its hash are saved as the top-level keys
``yoke_config`` and ``yoke_config_sha256`` of the main checkpoint and of its EMA
companion (``_ema.pth``), through the ``extra_state`` argument of
:func:`yoke.utils.checkpointing.save_model_and_optimizer`. The plain
``_ema_weights.pth`` state_dict does not get them.
"""

import argparse
import os
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

from yoke.config import registry
from yoke.config.loader import ResolvedConfig
from yoke.config.validate import (
    FROM_PRETRAINED,
    model_args_differences,
    read_checkpoint_model,
)

#: Top-level checkpoint keys this module adds (as ``extra_state``).
EXTRA_STATE_CONFIG = "yoke_config"
EXTRA_STATE_SHA256 = "yoke_config_sha256"


@dataclass
class BuiltRun:
    """Everything needed to construct the trainer for one config run.

    Args:
        args (argparse.Namespace): The attributes ``HarnessTrainer`` reads.
        trainer_kwargs (dict): Keyword arguments for ``HarnessTrainer``.
        filelists (dict[str, str]): Inline series written, by
            ``<split>_<member>`` name, to their file paths.
    """

    args: argparse.Namespace
    trainer_kwargs: dict
    filelists: dict[str, str] = field(default_factory=dict)

    def trainer(self) -> object:
        """Construct the :class:`~yoke.harnesses.trainer.HarnessTrainer`.

        Returns:
            HarnessTrainer: The trainer, not yet run.
        """
        from yoke.harnesses.trainer import HarnessTrainer

        return HarnessTrainer(self.args, **self.trainer_kwargs)


def build(
    cfg: ResolvedConfig, run: argparse.Namespace, *, filelist_dir: str | os.PathLike
) -> BuiltRun:
    """Build the trainer arguments for a resolved, validated config.

    Args:
        cfg (ResolvedConfig): The config, after
            :func:`~yoke.config.loader.resolve` and with no validation errors.
        run (argparse.Namespace): Run identity from ``yoke-train``:
            ``studyIDX``, ``continuation``, ``checkpoint``, ``submissionType``,
            ``trn_rcrd_filename``, ``val_rcrd_filename``, and ``preflight``.
        filelist_dir (str | os.PathLike): Directory for inline-series filelists
            (``filelists/`` in the run directory, or a temporary directory for a
            preflight). Created if needed.

    Returns:
        BuiltRun: The trainer arguments.
    """
    from yoke.harnesses.trainer import TrainerHooks
    from yoke.utils.builders import build_from_pretrained
    from yoke.utils.ema import make_ema_hooks

    data = cfg.data
    training = data["training"]
    writer = _FilelistWriter(Path(filelist_dir))
    args = _namespace(data, run)

    model_entry = registry.get("model", data["model"]["name"])
    model_class = model_entry.load()
    optimizer_entry = registry.get("optimizer", training["optimizer"]["name"])
    optimizer_class = optimizer_entry.load()
    optimizer_kwargs = component_kwargs(optimizer_entry, training["optimizer"]["args"])
    epoch_entry = registry.get("epoch_fn", training["epoch_fn"])

    train_spec, val_spec = data["data"]["train"], data["data"]["validation"]
    datasets = (
        _dataset_factory(train_spec, "train", writer),
        _dataset_factory(val_spec, "validation", writer),
    )

    def dataset_builder(_args: argparse.Namespace) -> tuple[object, object]:
        """Build the training and validation datasets."""
        return datasets[0](), datasets[1]()

    def optimizer_builder(model: object, _args: argparse.Namespace) -> object:
        """Build the optimizer over the model's parameters."""
        return optimizer_class(model.parameters(), **optimizer_kwargs)

    loss_entry = registry.get("loss", data["loss"]["name"])
    loss_kwargs = component_kwargs(loss_entry, data["loss"]["args"])

    def loss_builder() -> object:
        """Build the loss module."""
        return loss_entry.load()(**loss_kwargs)

    scheduler_builder = None
    if training["scheduler"] is not None:
        sched_entry = registry.get("scheduler", training["scheduler"]["name"])
        sched_kwargs = component_kwargs(sched_entry, training["scheduler"]["args"])

        def scheduler_builder(
            optimizer: object, _args: argparse.Namespace, last_epoch: int
        ) -> object:
            """Build the LR scheduler, resumed at ``last_epoch``."""
            return sched_entry.load()(optimizer, last_epoch=last_epoch, **sched_kwargs)

    # Settings the config holds in dedicated keys reach the epoch function as
    # the keyword arguments it already takes.
    epoch_kwargs = component_kwargs(epoch_entry, training["epoch_args"])
    if epoch_entry.supports_grad_clip:
        epoch_kwargs["grad_clip"] = training["grad_clip"]
    # The resolved config and its hash go into every checkpoint the run saves:
    # the main one (through the trainer's on_before_save) and the EMA
    # companion, so either can start a later run on its own.
    provenance = {EXTRA_STATE_CONFIG: cfg.data, EXTRA_STATE_SHA256: cfg.sha256()}
    ema = training["ema"]
    ema_save = None
    on_after_ddp_wrap = None
    if ema is not None:
        epoch_kwargs["ema_update_after_step"] = ema["update_after_step"]
        on_after_ddp_wrap, ema_save = make_ema_hooks(
            model_class,
            max_decay=ema["max_decay"],
            inv_gamma=ema["inv_gamma"],
            power=ema["power"],
            companion_extra_state=provenance,
        )

    hooks = TrainerHooks(
        on_after_ddp_wrap=on_after_ddp_wrap,
        on_before_save=_provenance_hook(provenance, ema_save),
    )
    trainer_kwargs = {
        "model_builder": build_from_pretrained(
            model_class,
            _model_args_fn(model_entry, data["model"]),
            optimizer_class=optimizer_class,
            optimizer_kwargs=optimizer_kwargs,
        ),
        "dataset_builder": dataset_builder,
        "epoch_fn": epoch_entry.load(),
        "optimizer_builder": optimizer_builder,
        "scheduler_builder": scheduler_builder,
        "loss_builder": loss_builder,
        "epoch_kwargs": epoch_kwargs,
        "hooks": hooks,
        "device_type": data["execution"]["device_type"],
    }
    return BuiltRun(args=args, trainer_kwargs=trainer_kwargs, filelists=writer.written)


def component_kwargs(
    entry: registry.Entry,
    args: Mapping,
    writer: "_FilelistWriter | None" = None,
    name: str = "",
) -> dict:
    """Convert a component's config ``args`` into constructor keyword arguments.

    Expands ``{const: ...}`` values, writes ``{series: [...]}`` filelists (when
    a writer is given), and applies the entry's adapters (for example lists to
    tuples or arrays).

    Args:
        entry (registry.Entry): The component.
        args (Mapping): Its args from the resolved config.
        writer (_FilelistWriter | None): Writes inline series; required if any
            argument is a series.
        name (str): Base name for written filelists, such as ``train_0``.

    Returns:
        dict: The keyword arguments.
    """
    kwargs = {}
    for key, value in registry.expand_constants(dict(args)).items():
        if isinstance(value, Mapping) and set(value) == {"series"}:
            if writer is None:
                raise ValueError(f"{entry.name}.{key}: series given but no writer.")
            value = writer.write(name, value["series"])
        if key in entry.adapters:
            value = entry.adapters[key].convert(value)
        kwargs[key] = value
    return kwargs


def inspect_model(cfg: ResolvedConfig) -> dict:
    """Build only the model, on the CPU with no data, and describe it.

    For ``model.args: from_pretrained`` the args are read from the checkpoint
    (memory-mapped), but its weights are not loaded: the parameter count does
    not depend on them.

    Args:
        cfg (ResolvedConfig): A resolved, validated config.

    Returns:
        dict: ``model_class``, ``model_args`` (as YAML values), ``parameters``,
            and ``args_source`` (``config`` or ``pretrained checkpoint``).
    """
    model = cfg.data["model"]
    entry = registry.get("model", model["name"])
    model_args = _model_args_fn(entry, model)(argparse.Namespace(continuation=False))
    module = entry.load()(**model_args)
    return {
        "model_class": entry.name,
        "model_args": registry._to_list(model_args),
        "parameters": sum(p.numel() for p in module.parameters()),
        "args_source": (
            "pretrained checkpoint" if model.get("args") == FROM_PRETRAINED else "config"
        ),
    }


def _namespace(data: Mapping, run: argparse.Namespace) -> argparse.Namespace:
    """Build the ``args`` namespace ``HarnessTrainer`` and its builders read.

    Args:
        data (Mapping): The resolved config.
        run (argparse.Namespace): Run identity from ``yoke-train``.

    Returns:
        argparse.Namespace: The attributes listed in ``HarnessTrainer``'s docs,
            plus ``pretrained_model`` for :func:`build_from_pretrained`.
    """
    training = data["training"]
    return argparse.Namespace(
        studyIDX=run.studyIDX,
        continuation=run.continuation,
        checkpoint=run.checkpoint,
        submissionType=run.submissionType,
        trn_rcrd_filename=run.trn_rcrd_filename,
        val_rcrd_filename=run.val_rcrd_filename,
        preflight=run.preflight,
        pretrained_model=(data["model"].get("init") or {}).get("pretrained"),
        batch_size=training["batch_size"],
        total_epochs=training["epochs"]["total"],
        cycle_epochs=training["epochs"]["cycle"],
        train_batches=training["batches"]["train"],
        val_batches=training["batches"]["val"],
        TRAIN_PER_VAL=training["batches"]["train_per_val"],
        num_workers=data["execution"]["num_workers"],
    )


def _model_args_fn(
    entry: registry.Entry, model: Mapping
) -> Callable[[argparse.Namespace], dict]:
    """Return the ``model_args_fn`` that :func:`build_from_pretrained` calls.

    - On continuation, the args come from the continuation checkpoint, so every
      checkpoint in a chain records the same architecture.
    - With ``model.args: from_pretrained``, they come from the pretrained
      checkpoint.
    - Explicit args with a pretrained checkpoint must match the checkpoint's
      (missing keys count as their defaults); the checkpoint's are returned, so
      the trainer's own match check passes and the saved args stay as trained.
    - Otherwise they are the config's args, converted.

    Args:
        entry (registry.Entry): The model.
        model (Mapping): The resolved ``model`` block.

    Returns:
        Callable[[argparse.Namespace], dict]: The function.
    """
    explicit = model.get("args")
    pretrained = (model.get("init") or {}).get("pretrained")

    def model_args_fn(args: argparse.Namespace) -> dict:
        """Return the model's constructor arguments for this run."""
        if getattr(args, "continuation", False):
            return read_checkpoint_model(args.checkpoint)[1]
        if pretrained:
            checkpoint_args = read_checkpoint_model(pretrained)[1]
            if isinstance(explicit, Mapping):
                differing = model_args_differences(entry, explicit, checkpoint_args)
                if differing:
                    raise ValueError(
                        f"model.args differ from the pretrained checkpoint "
                        f"{pretrained!r} for: {', '.join(differing)}."
                    )
            return checkpoint_args
        return component_kwargs(entry, explicit)

    return model_args_fn


def _dataset_factory(
    spec: Mapping, split: str, writer: "_FilelistWriter"
) -> Callable[[], object]:
    """Prepare the constructor of one split's dataset (or mixture).

    Filelists for inline series are written now, at build time; the datasets
    themselves are constructed later, when the trainer asks for them.

    Args:
        spec (Mapping): The split's resolved dataset spec.
        split (str): ``train`` or ``validation``, used to name filelists.
        writer (_FilelistWriter): Writes inline series.

    Returns:
        Callable[[], object]: Builds the dataset.
    """
    members = spec.get("mixture")
    if members is None:
        entry = registry.get("dataset", spec["dataset"])
        kwargs = component_kwargs(entry, spec["args"], writer, f"{split}_0")
        return lambda: entry.load()(**kwargs)

    parts = []
    for index, member in enumerate(members):
        if member["weight"] == 0:
            continue  # Left out, as ``--lsc_weight 0`` does in the scripts.
        entry = registry.get("dataset", member["dataset"])
        kwargs = component_kwargs(entry, member["args"], writer, f"{split}_{index}")
        parts.append((entry, kwargs, member["weight"]))

    def build_mixture() -> object:
        """Build every member, then the weighted mixture."""
        datasets = [entry.load()(**kwargs) for entry, kwargs, _ in parts]
        weights = [weight for _, _, weight in parts]
        return registry.MIXTURE.load()(datasets, weights, length=spec["length"])

    return build_mixture


def _provenance_hook(
    provenance: dict, ema_save: Callable | None
) -> Callable[[object, int], dict]:
    """Return an ``on_before_save`` hook adding the config to ``extra_state``.

    Args:
        provenance (dict): The resolved config and its hash, by the keys
            :data:`EXTRA_STATE_CONFIG` and :data:`EXTRA_STATE_SHA256`.
        ema_save (Callable | None): The EMA ``on_before_save`` hook to run
            first, if EMA is on; its ``extra_state`` is kept.

    Returns:
        Callable[[object, int], dict]: The hook.
    """

    def on_before_save(trainer: object, epochIDX: int) -> dict:
        """Save the EMA companions (if any) and return ``extra_state``."""
        extra = ema_save(trainer, epochIDX) if ema_save is not None else None
        return {**(extra or {}), **provenance}

    return on_before_save


class _FilelistWriter:
    """Writes inline ``{series: [...]}`` lists as filelist files.

    Every DDP rank builds the same run, so every rank writes the same bytes.
    Each write goes to a temporary file that is then renamed over the target,
    so no rank ever reads a half-written file and no coordination is needed.

    Args:
        directory (Path): Where the filelists go; created on first write.
    """

    def __init__(self, directory: Path) -> None:
        """Record the directory; nothing is written yet."""
        self.directory = directory
        self.written: dict[str, str] = {}

    def write(self, name: str, prefixes: list[str]) -> str:
        """Write ``<directory>/<name>.txt`` with one prefix per line.

        Args:
            name (str): File stem, for example ``train_0``.
            prefixes (list[str]): The file prefixes.

        Returns:
            str: The absolute path written.
        """
        self.directory.mkdir(parents=True, exist_ok=True)
        target = (self.directory / f"{name}.txt").resolve()
        fd, tmp = tempfile.mkstemp(dir=self.directory, prefix=f".{name}.", text=True)
        with os.fdopen(fd, "w") as f:
            f.write("".join(f"{prefix}\n" for prefix in prefixes))
        os.replace(tmp, target)
        self.written[name] = str(target)
        return str(target)
