"""Compare a script harness with its config-harness sibling (plan, step 15).

Both sides are reduced to the same thing, the arguments handed to
:class:`~yoke.harnesses.trainer.HarnessTrainer`:

- the **script** side runs the original train script as ``__main__`` with
  ``HarnessTrainer`` replaced by a recorder, so whatever the script would
  train with is captured without training;
- the **config** side is :func:`yoke.config.build` on the study's config.

:func:`compare` then checks that the two would train identically: the args
the trainer reads, the model (class, ``model_args``, parameter count, and the
initial weights under one seed), the optimizer's hyperparameters, the LR
schedule step by step, the loss settings, the epoch function and its kwargs,
the EMA settings, and the datasets' first samples. :func:`preflight` runs the
real trainer preflight on either side, for comparing first-batch losses.
"""

import argparse
import contextlib
import inspect
import random
import runpy
import sys
from collections.abc import Generator
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

#: Trainer ``args`` attributes both sides must agree on. The record filenames
#: are left out on purpose: script harnesses render ``epoch0001`` at first
#: launch, while yoke-train keeps a literal ``<epochIDX>`` (one file per epoch).
TRAINER_ARGS = (
    "studyIDX",
    "batch_size",
    "total_epochs",
    "cycle_epochs",
    "train_batches",
    "val_batches",
    "TRAIN_PER_VAL",
    "num_workers",
    "continuation",
    "checkpoint",
    "submissionType",
)

#: ``HarnessTrainer`` keyword arguments compared by value (with its defaults).
TRAINER_SETTINGS = {
    "device_type": "cuda",
    "resubmit": True,
    "steps_per_epoch": None,
    "time_epochs": True,
    "evaluate_after_training": False,
    "evaluate_checkpoint": "main",
}


@dataclass
class Wiring:
    """What one side would hand to ``HarnessTrainer``.

    Args:
        args (argparse.Namespace): The trainer's ``args``.
        kwargs (dict): The trainer's keyword arguments.
        cwd (Path): Directory the run starts in (relative paths resolve here).
        script_globals (dict): The script's module globals (script side only).
        model_args (dict | None): The config's converted ``model.args``
            (config side only; ``None`` for ``from_pretrained``).
        model_class (type | None): The config's model class (config side only).
    """

    args: argparse.Namespace
    kwargs: dict
    cwd: Path
    script_globals: dict = field(default_factory=dict)
    model_args: dict | None = None
    model_class: type | None = None


class _Recorder:
    """Stands in for ``HarnessTrainer``: records its arguments, runs nothing."""

    last: "_Recorder | None" = None

    def __init__(self, args: argparse.Namespace, **kwargs: object) -> None:
        """Record the trainer arguments."""
        self.args = args
        self.kwargs = kwargs
        _Recorder.last = self

    def run(self) -> None:
        """Do nothing: the script's ``.run()`` call lands here."""


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and torch, so both sides draw the same numbers.

    Args:
        seed (int): The seed.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@contextlib.contextmanager
def _argv(argv: list[str]) -> Generator[None, None, None]:
    """Temporarily replace ``sys.argv``.

    Args:
        argv (list[str]): The replacement.

    Yields:
        None: While replaced.
    """
    saved = sys.argv
    sys.argv = argv
    try:
        yield
    finally:
        sys.argv = saved


def script_wiring(script: Path, argv: list[str], cwd: Path) -> Wiring:
    """Run a train script's ``__main__`` with a recording ``HarnessTrainer``.

    Args:
        script (Path): The train script.
        argv (list[str]): Its arguments, for example ``["@study001_START.input"]``.
        cwd (Path): Directory to run it in (the study directory).

    Returns:
        Wiring: The captured trainer arguments and the script's globals.
    """
    import yoke.harnesses.trainer as trainer_module

    real = trainer_module.HarnessTrainer
    trainer_module.HarnessTrainer = _Recorder
    try:
        with contextlib.chdir(cwd), _argv([str(script), *argv]):
            globals_ = runpy.run_path(str(script), run_name="__main__")
    finally:
        trainer_module.HarnessTrainer = real
    recorded = _Recorder.last
    return Wiring(recorded.args, recorded.kwargs, Path(cwd), globals_)


def config_wiring(
    config: Path, cwd: Path, overrides: list[str] | None = None, **run: object
) -> Wiring:
    """Build a config the way ``yoke-train`` does, without training.

    Args:
        config (Path): The study config.
        cwd (Path): Directory to run it in (the study directory).
        overrides (list[str] | None): ``--set`` overrides.
        **run (object): Run-identity flags; defaults as in ``yoke-train``.

    Returns:
        Wiring: The trainer arguments.

    Raises:
        AssertionError: If the config is invalid.
    """
    from yoke.config import build, load, registry, resolve, validate
    from yoke.config.build import component_kwargs

    flags = {
        "studyIDX": 1,
        "continuation": False,
        "checkpoint": None,
        "submissionType": "slurm",
        "preflight": False,
        **run,
    }
    study = f"{flags['studyIDX']:03d}"
    flags.setdefault("trn_rcrd_filename", f"./training_study{study}_epoch<epochIDX>.csv")
    flags.setdefault(
        "val_rcrd_filename", f"./validation_study{study}_epoch<epochIDX>.csv"
    )
    with contextlib.chdir(cwd):
        cfg = resolve(load(config, overrides or []))
        errors = validate(cfg)
        assert not errors, "\n".join(str(e) for e in errors)
        built = build(
            cfg, argparse.Namespace(**flags), filelist_dir=Path(cwd) / "filelists"
        )
    model = cfg.data["model"]
    entry = registry.get("model", model["name"])
    model_args = None
    if isinstance(model["args"], dict):
        model_args = component_kwargs(entry, model["args"])
    return Wiring(
        built.args,
        built.trainer_kwargs,
        Path(cwd),
        model_args=model_args,
        model_class=entry.load(),
    )


def compare(
    script: Wiring,
    config: Wiring,
    *,
    build_model: bool = True,
    build_data: bool = True,
    lr_steps: int = 300,
) -> dict:
    """Compare the two wirings; collect every difference found.

    Args:
        script (Wiring): The script side.
        config (Wiring): The config side.
        build_model (bool): Build both models (under one seed) and compare
            parameter counts and initial weights. Otherwise only ``model_args``
            are compared, through the script's ``make_model_args``.
        build_data (bool): Build both datasets and compare their first samples.
        lr_steps (int): Scheduler steps to compare.

    Returns:
        dict: ``differences`` (list of strings; empty means equivalent) and
        ``facts`` (what was compared, such as the parameter count).
    """
    diffs: list[str] = []
    facts: dict = {}

    for name in TRAINER_ARGS:
        a, b = getattr(script.args, name, None), getattr(config.args, name, None)
        if a != b:
            diffs.append(f"args.{name}: script {a!r} != config {b!r}")
    for name, default in TRAINER_SETTINGS.items():
        a = script.kwargs.get(name, default)
        b = config.kwargs.get(name, default)
        if a != b:
            diffs.append(f"{name}: script {a!r} != config {b!r}")
    if script.kwargs["epoch_fn"] is not config.kwargs["epoch_fn"]:
        diffs.append("epoch_fn differs")
    if (script.kwargs.get("epoch_kwargs") or {}) != config.kwargs["epoch_kwargs"]:
        diffs.append(
            f"epoch_kwargs: script {script.kwargs.get('epoch_kwargs')!r} != "
            f"config {config.kwargs['epoch_kwargs']!r}"
        )
    diffs += _compare_ema(script.kwargs.get("hooks"), config.kwargs["hooks"])

    device = torch.device("cpu")
    if build_model:
        models = []
        for side in (script, config):
            seed_everything(0)
            with contextlib.chdir(side.cwd):
                models.append(side.kwargs["model_builder"](side.args, device))
        (m1, args1, cls1, start1, opt1), (m2, args2, cls2, start2, opt2) = models
        if cls1 is not cls2:
            diffs.append(f"model class: {cls1.__name__} != {cls2.__name__}")
        diffs += _compare_model_args(cls2, args1, args2, facts)
        if (start1, opt1 is None) != (start2, opt2 is None):
            diffs.append("model builder start epoch or optimizer differs")
        count1 = sum(p.numel() for p in m1.parameters())
        count2 = sum(p.numel() for p in m2.parameters())
        facts["parameters"] = count1
        if count1 != count2:
            diffs.append(f"parameters: {count1} != {count2}")
        state1, state2 = m1.state_dict(), m2.state_dict()
        same = state1.keys() == state2.keys() and all(
            torch.equal(state1[k], state2[k]) for k in state1
        )
        if not same:
            diffs.append("initial weights differ under the same seed")
        facts["identical_initial_weights"] = same
        facts["model_args"] = _plain(args2)
        model = m2
    else:
        # Without building: the script's own make_model_args against the
        # config's converted model.args.
        args1 = script.script_globals["make_model_args"](script.args)
        diffs += _compare_model_args(config.model_class, args1, config.model_args, facts)
        facts["model_args"] = _plain(config.model_args)
        model = torch.nn.Linear(2, 2)  # Stand-in for the optimizer and LR checks.

    optimizers = [
        side.kwargs["optimizer_builder"](model, side.args) for side in (script, config)
    ]
    if type(optimizers[0]) is not type(optimizers[1]):
        diffs.append("optimizer class differs")
    groups = [
        [{k: v for k, v in g.items() if k != "params"} for g in o.param_groups]
        for o in optimizers
    ]
    if groups[0] != groups[1]:
        diffs.append(f"optimizer hyperparameters: {groups[0]} != {groups[1]}")
    facts["optimizer"] = groups[1][0]

    builders = [side.kwargs.get("scheduler_builder") for side in (script, config)]
    if (builders[0] is None) != (builders[1] is None):
        diffs.append("one side has a scheduler, the other not")
    elif builders[0] is not None:
        sequences = []
        for builder, side in zip(builders, (script, config), strict=True):
            opt = side.kwargs["optimizer_builder"](torch.nn.Linear(2, 2), side.args)
            sched = builder(opt, side.args, -1)
            lrs = []
            for _ in range(lr_steps):
                lrs.append(opt.param_groups[0]["lr"])
                opt.step()
                sched.step()
            sequences.append(lrs)
        if sequences[0] != sequences[1]:
            first = next(
                i for i, (x, y) in enumerate(zip(*sequences, strict=True)) if x != y
            )
            diffs.append(f"LR schedules differ from step {first}")
        facts["lr_steps_compared"] = lr_steps
        facts["lr_first_last"] = [sequences[1][0], sequences[1][-1]]

    losses = [side.kwargs["loss_builder"]() for side in (script, config)]
    if type(losses[0]) is not type(losses[1]) or _attrs(losses[0]) != _attrs(losses[1]):
        diffs.append(f"loss: {losses[0]!r} {_attrs(losses[0])} != {_attrs(losses[1])}")
    facts["loss"] = f"{type(losses[1]).__name__} {_attrs(losses[1])}"

    if build_data:
        samples = []
        for side in (script, config):
            seed_everything(0)
            with contextlib.chdir(side.cwd):
                builder = seeded_dataset_builder(side.kwargs["dataset_builder"], 1)
                train, val = builder(side.args)
                samples.append((len(train), len(val), val[0]))
        (n1, v1, s1), (n2, v2, s2) = samples
        if (n1, v1) != (n2, v2):
            diffs.append(f"dataset lengths: {(n1, v1)} != {(n2, v2)}")
        if not _same_sample(s1, s2):
            diffs.append("first validation samples differ")
        facts["dataset_lengths"] = [n2, v2]
    return {"differences": diffs, "facts": facts}


def preflight(side: Wiring, seed: int = 0) -> dict:
    """Run the real trainer preflight for one side, under a fixed seed.

    Args:
        side (Wiring): The side.
        seed (int): Seed applied just before the preflight.

    Returns:
        dict: The preflight report.
    """
    from yoke.harnesses.trainer import HarnessTrainer

    kwargs = dict(side.kwargs)
    kwargs["dataset_builder"] = seeded_dataset_builder(kwargs["dataset_builder"], seed)
    seed_everything(seed)
    with contextlib.chdir(side.cwd):
        return HarnessTrainer(side.args, **kwargs).preflight()


def seeded_dataset_builder(builder: object, seed: int) -> object:
    """Wrap a ``dataset_builder`` so the datasets' own generators are seeded.

    The PAGOSA 2-frame datasets draw frame triplets from an *unseeded*
    ``np.random.default_rng()`` (``_rng``), which no global seed reaches, so
    two runs of the same harness draw different frames. That is the dataset's
    behaviour in both harnesses; seeding each dataset (and each mixture
    member) the same way makes the two sides comparable.

    Args:
        builder (object): The ``dataset_builder``.
        seed (int): Seed for every dataset generator.

    Returns:
        object: The wrapped builder.
    """

    def wrapped(args: argparse.Namespace) -> tuple[object, object]:
        """Build the datasets, then seed their generators."""
        datasets = builder(args)
        for dataset in datasets:
            for part in [dataset, *getattr(dataset, "datasets", [])]:
                if hasattr(part, "_rng"):
                    part._rng = np.random.default_rng(seed)
        return datasets

    return wrapped


def _compare_ema(hooks1: object, hooks2: object) -> list[str]:
    """Compare EMA hook settings, read from the hooks' closures.

    Args:
        hooks1 (object): Script ``TrainerHooks`` (or ``None``).
        hooks2 (object): Config ``TrainerHooks``.

    Returns:
        list[str]: Differences.
    """
    wrap1 = getattr(hooks1, "on_after_ddp_wrap", None)
    wrap2 = getattr(hooks2, "on_after_ddp_wrap", None)
    if (wrap1 is None) != (wrap2 is None):
        return ["EMA on one side only"]
    if wrap1 is None:
        return []
    settings = []
    for wrap in (wrap1, wrap2):
        closure = inspect.getclosurevars(wrap).nonlocals
        settings.append(
            {k: v for k, v in closure.items() if isinstance(v, int | float | type)}
        )
    if settings[0] != settings[1]:
        return [f"EMA settings: {settings[0]} != {settings[1]}"]
    return []


def _compare_model_args(
    model_class: type, script_args: dict, config_args: dict, facts: dict
) -> list[str]:
    """Compare model args, counting an absent key as its signature default.

    Scripts' ``make_model_args`` often leave defaulted arguments out, while a
    resolved config states every default; both build the same model. Keys only
    one side states are recorded in ``facts["model_args_only_in_config"]`` /
    ``["model_args_only_in_script"]``.

    Args:
        model_class (type): The model class.
        script_args (dict): The script's ``model_args``.
        config_args (dict): The config's ``model_args``.
        facts (dict): Collector for the one-sided keys.

    Returns:
        list[str]: Differences in effective value.
    """
    params = inspect.signature(model_class).parameters
    defaults = {
        k: p.default
        for k, p in params.items()
        if p.default is not inspect.Parameter.empty
    }
    facts["model_args_only_in_config"] = sorted(set(config_args) - set(script_args))
    facts["model_args_only_in_script"] = sorted(set(script_args) - set(config_args))
    a = _plain({**defaults, **script_args})
    b = _plain({**defaults, **config_args})
    return [
        f"model_args.{k}: script {a.get(k)!r} != config {b.get(k)!r}"
        for k in sorted(set(a) | set(b))
        if a.get(k) != b.get(k)
    ]


def _plain(value: object) -> object:
    """Normalize tuples and arrays to lists, recursively, for comparison.

    Args:
        value (object): A value.

    Returns:
        object: The normalized value.
    """
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, list | tuple):
        return [_plain(v) for v in value]
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    return value


def _attrs(module: object) -> dict:
    """Return a loss module's plain public settings.

    Args:
        module (object): The loss.

    Returns:
        dict: Public attributes holding numbers, strings, or bools.
    """
    return {
        k: v
        for k, v in vars(module).items()
        if not k.startswith("_") and isinstance(v, int | float | str | bool)
    }


def _same_sample(a: object, b: object) -> bool:
    """Compare two dataset samples (tensors, arrays, or nested tuples).

    Args:
        a (object): First sample.
        b (object): Second sample.

    Returns:
        bool: Whether they are equal.
    """
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and torch.equal(a, b)
    if isinstance(a, list | tuple):
        return (
            isinstance(b, list | tuple)
            and len(a) == len(b)
            and all(_same_sample(x, y) for x, y in zip(a, b, strict=True))
        )
    if isinstance(a, np.ndarray):
        return np.array_equal(a, b)
    return a == b
