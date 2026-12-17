"""Yoke CLI: train (or preflight) a model from a declarative config.

``yoke-train`` loads a YAML/JSON config, applies ``--set`` overrides, fills
defaults, validates it, builds the run, and hands it to
:class:`~yoke.harnesses.trainer.HarnessTrainer`. Without ``--preflight`` it
**trains**; with ``--preflight`` it builds everything, runs one validation
batch on the CPU, prints the usual preflight report, and writes nothing into
the run directory.

Usage (interactively, from a study directory)::

    yoke-train --config study001_config.yaml --studyIDX 1 [--set k=v ...]
    yoke-train --config cfg.yaml --preflight [--preflight-report out.json]

Config harnesses launch it from their submission template as
``python -u -m yoke.cli.train @<INPUTFILE>``; arguments may come from
``@``-files, one token per line, as for every Yoke training script.

Like the hand-written train scripts, it runs from the study directory:
checkpoints, records, and continuation files are written there. A training run
also writes there:

- ``resolved_config.yaml``: the config that ran, every default filled in;
- ``resolved_config.sha256``: its hash. On ``--continuation`` the config is
  re-resolved and the run stops if the hash differs (the config, or a Yoke
  default, changed mid-chain);
- ``filelists/<split>_<member>.txt`` for inline ``{series: [...]}`` lists.

Config errors are printed to stderr, one per line, followed by a single
``YOKE_CONFIG_ERRORS <json>`` line for tools; the exit status is then 2.
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from importlib import metadata
from pathlib import Path

from yoke.config import ConfigError, ConfigLoadError, load, resolve, validate
from yoke.config.build import build
from yoke.config.loader import ResolvedConfig

#: Exit status for config errors (argparse also uses 2 for usage errors).
EXIT_CONFIG_ERROR = 2

#: Provenance files written into the run directory.
RESOLVED_CONFIG = "resolved_config.yaml"
RESOLVED_SHA256 = "resolved_config.sha256"
FILELIST_DIR = "filelists"


def make_parser() -> argparse.ArgumentParser:
    """Build the ``yoke-train`` argument parser.

    Returns:
        argparse.ArgumentParser: The parser, reading ``@``-files.
    """
    parser = argparse.ArgumentParser(
        prog="yoke-train",
        description="Train or preflight a Yoke model from a declarative config.",
        fromfile_prefix_chars="@",
    )
    parser.add_argument("--config", required=True, help="YAML or JSON config file.")
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="DOTTED.PATH=VALUE",
        help="Override one config value (repeatable), e.g. training.batch_size=4.",
    )
    parser.add_argument(
        "--studyIDX",
        type=int,
        default=1,
        help="Study index, used to name checkpoints and records.",
    )
    parser.add_argument(
        "--continuation",
        action="store_true",
        help="Continue from --checkpoint (written by a previous cycle).",
    )
    parser.add_argument("--checkpoint", default=None, help="Checkpoint to continue.")
    parser.add_argument(
        "--submissionType",
        choices=("slurm", "shell"),
        default="slurm",
        help="How continuation jobs are submitted.",
    )
    parser.add_argument(
        "--trn_rcrd_filename",
        default=None,
        help="Training record file; '<epochIDX>' is replaced by the epoch. "
        "Defaults to ./training_study<IDX>_epoch<epochIDX>.csv.",
    )
    parser.add_argument(
        "--val_rcrd_filename",
        default=None,
        help="Validation record file. Defaults to "
        "./validation_study<IDX>_epoch<epochIDX>.csv.",
    )
    parser.add_argument(
        "--preflight",
        action="store_true",
        help="Build everything and run one CPU validation batch; do not train. "
        "Writes nothing into the run directory.",
    )
    parser.add_argument(
        "--preflight-report",
        dest="preflight_report",
        default=None,
        help="With --preflight, also write the report as JSON to this file.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Entry point for the ``yoke-train`` console script.

    Args:
        argv (list[str] | None): Arguments; defaults to ``sys.argv[1:]``.

    Returns:
        int: Exit status: 0 on success, 2 on config errors.
    """
    parser = make_parser()
    run = parser.parse_args(argv)
    if run.preflight_report and not run.preflight:
        parser.error("--preflight-report requires --preflight.")
    if run.continuation and not run.checkpoint:
        parser.error("--continuation requires --checkpoint.")
    study = f"{run.studyIDX:03d}"
    run.trn_rcrd_filename = (
        run.trn_rcrd_filename or f"./training_study{study}_epoch<epochIDX>.csv"
    )
    run.val_rcrd_filename = (
        run.val_rcrd_filename or f"./validation_study{study}_epoch<epochIDX>.csv"
    )

    try:
        cfg = resolve(load(run.config, run.overrides))
    except ConfigLoadError as exc:
        return _report_errors(exc.errors)
    errors = validate(cfg, check_paths=True)
    errors += _run_errors(cfg, run)
    if errors:
        return _report_errors(errors)

    if run.preflight:
        return _preflight(cfg, run)

    hash_error = write_provenance(cfg, Path.cwd(), continuation=run.continuation)
    if hash_error:
        return _report_errors([hash_error])
    built = build(cfg, run, filelist_dir=Path.cwd() / FILELIST_DIR)
    built.trainer().run()
    return 0


def _run_errors(cfg: ResolvedConfig, run: argparse.Namespace) -> list[ConfigError]:
    """Check what the run needs from its directory and flags.

    Args:
        cfg (ResolvedConfig): The resolved config.
        run (argparse.Namespace): The parsed flags.

    Returns:
        list[ConfigError]: The problems found.
    """
    errors = []
    epochs = cfg.data["training"]["epochs"]
    resubmits = epochs["cycle"] < epochs["total"]
    if resubmits and not run.preflight and not Path("training_input.tmpl").is_file():
        errors.append(
            ConfigError(
                "training.epochs.cycle",
                "constraint",
                f"cycle ({epochs['cycle']}) < total ({epochs['total']}) resubmits "
                "continuation jobs, which needs training_input.tmpl in the run "
                "directory.",
                "Run from a study directory made by yoke-start-study, or set "
                "cycle equal to total.",
            )
        )
    if run.continuation and not Path(run.checkpoint).is_file():
        errors.append(
            ConfigError(
                "",
                "path_not_found",
                f"Continuation checkpoint {run.checkpoint!r} not found.",
            )
        )
    return errors


def _preflight(cfg: ResolvedConfig, run: argparse.Namespace) -> int:
    """Run the trainer's preflight; optionally write its report as JSON.

    Inline-series filelists go to a temporary directory, and no provenance is
    written, so nothing lands in the run directory except the requested
    report.

    Args:
        cfg (ResolvedConfig): The resolved, validated config.
        run (argparse.Namespace): The parsed flags.

    Returns:
        int: Exit status 0. Preflight failures raise, after writing a
            ``{"passed": false, "error": ...}`` report if one was requested.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        built = build(cfg, run, filelist_dir=Path(tmpdir) / FILELIST_DIR)
        try:
            report = built.trainer().preflight()
        except Exception as exc:
            if run.preflight_report:
                _write_json(
                    run.preflight_report,
                    {"passed": False, "error": f"{type(exc).__name__}: {exc}"},
                )
            raise
    if run.preflight_report:
        _write_json(
            run.preflight_report,
            {"passed": True, "config_sha256": cfg.sha256(), **report},
        )
    return 0


def write_provenance(
    cfg: ResolvedConfig, run_dir: Path, *, continuation: bool
) -> ConfigError | None:
    """Write the resolved config and its hash, or check them on continuation.

    Every DDP rank calls this and writes the same bytes; each file is written
    to a temporary name and renamed into place, so a reader never sees a
    partial file.

    Args:
        cfg (ResolvedConfig): The resolved config.
        run_dir (Path): The run (study) directory.
        continuation (bool): Whether this is a continuation cycle. Then the
            existing hash must match, and the files are left as they are.

    Returns:
        ConfigError | None: An error if the hash changed mid-chain.
    """
    digest = cfg.sha256()
    hash_file = run_dir / RESOLVED_SHA256
    if continuation and hash_file.is_file():
        recorded = hash_file.read_text().strip()
        if recorded != digest:
            return ConfigError(
                "",
                "constraint",
                f"The resolved config's hash ({digest[:12]}...) differs from the "
                f"one this study started with ({recorded[:12]}...): the config, an "
                "override, or a Yoke default changed mid-chain.",
                f"Compare with {RESOLVED_CONFIG}; restore it, or start a new study.",
            )
        return None

    header = [
        f"# Resolved by yoke-train. sha256: {digest}",
        f"# yoke version: {_yoke_version()}",
        f"# yoke git commit: {_git_commit() or 'unknown'}",
        *(f"# source: {source}" for source in cfg.sources),
    ]
    _write_atomic(run_dir / RESOLVED_CONFIG, "\n".join(header) + "\n" + cfg.to_yaml())
    _write_atomic(hash_file, digest + "\n")
    return None


def _report_errors(errors: list[ConfigError]) -> int:
    """Print config errors to stderr, as lines and as one JSON line.

    Args:
        errors (list[ConfigError]): The errors.

    Returns:
        int: :data:`EXIT_CONFIG_ERROR`.
    """
    print(f"yoke-train: {len(errors)} config error(s):", file=sys.stderr)
    for err in errors:
        print(f"  {err}", file=sys.stderr)
    payload = json.dumps([err.to_dict() for err in errors])
    print(f"YOKE_CONFIG_ERRORS {payload}", file=sys.stderr, flush=True)
    return EXIT_CONFIG_ERROR


def _write_atomic(path: Path, text: str) -> None:
    """Write a text file via a temporary file and a rename.

    Args:
        path (Path): Target file.
        text (str): Contents.
    """
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", text=True)
    with os.fdopen(fd, "w") as f:
        f.write(text)
    os.replace(tmp, path)


def _write_json(path: str, data: dict) -> None:
    """Write a JSON file.

    Args:
        path (str): Target file.
        data (dict): JSON-ready data.
    """
    Path(path).write_text(json.dumps(data, indent=2) + "\n")


def _yoke_version() -> str:
    """Return the installed Yoke version, or ``unknown``.

    Returns:
        str: The version string.
    """
    try:
        return metadata.version("yoke")
    except metadata.PackageNotFoundError:
        return "unknown"


def _git_commit() -> str | None:
    """Return the git commit of the Yoke source tree, if it is a checkout.

    Returns:
        str | None: The commit hash, or ``None`` if git or the repo is absent.
    """
    source = Path(__file__).resolve().parent
    try:
        result = subprocess.run(
            ["git", "-C", str(source), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return result.stdout.strip() or None if result.returncode == 0 else None


if __name__ == "__main__":
    sys.exit(main())
