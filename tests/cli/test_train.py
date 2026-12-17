"""Tests for the ``yoke-train`` CLI, including real (tiny) CPU training runs.

Every run trains a small ``SwiGLU_mlp`` on a seeded synthetic table
(:mod:`tests.config.synthetic`) for a few batches, in a one-process ``gloo``
group, inside pytest's temporary directory. No real data is used, and no job is
ever submitted: the continuation test replaces the trainer's ``os.system``
call with a recorder.
"""

import json
from pathlib import Path

import pytest
import torch
import yaml

from tests.config.synthetic import tabular_config, write_table
from yoke.cli import train
from yoke.config.build import EXTRA_STATE_CONFIG, EXTRA_STATE_SHA256


@pytest.fixture
def study_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Make ``tmp_path`` the working (study) directory with a table in it.

    Args:
        tmp_path (Path): Pytest's temporary directory.
        monkeypatch (pytest.MonkeyPatch): Used to change directory.

    Returns:
        Path: The directory.
    """
    monkeypatch.chdir(tmp_path)
    write_table(tmp_path)
    return tmp_path


def _write_config(directory: Path, **kwargs: int) -> Path:
    """Write the synthetic tabular config as YAML.

    Args:
        directory (Path): Where to write ``cfg.yaml``.
        **kwargs (int): ``total`` and ``cycle`` for :func:`tabular_config`.

    Returns:
        Path: The config file.
    """
    path = directory / "cfg.yaml"
    path.write_text(yaml.safe_dump(tabular_config("table.csv", **kwargs)))
    return path


def _config_errors(stderr: str) -> list[dict]:
    """Parse the ``YOKE_CONFIG_ERRORS`` line that ``yoke-train`` prints.

    Args:
        stderr (str): Captured standard error.

    Returns:
        list[dict]: The structured errors.
    """
    line = next(ln for ln in stderr.splitlines() if ln.startswith("YOKE_CONFIG_ERRORS"))
    return json.loads(line.split(" ", 1)[1])


# --- preflight -------------------------------------------------------------------


def test_preflight_writes_only_the_report(
    study_dir: Path, capsys: pytest.CaptureFixture
) -> None:
    """A preflight passes, writes its JSON report, and nothing else."""
    _write_config(study_dir)
    before = sorted(p.name for p in study_dir.iterdir())
    status = train.main(
        ["--config", "cfg.yaml", "--preflight", "--preflight-report", "report.json"]
    )
    assert status == 0
    assert "Preflight passed." in capsys.readouterr().out
    after = sorted(p.name for p in study_dir.iterdir())
    assert after == sorted([*before, "report.json"])
    report = json.loads((study_dir / "report.json").read_text())
    assert report["passed"] is True
    assert report["model_class"] == "SwiGLU_mlp"
    assert report["batch"] == ["(2, 3) torch.float32", "(2, 2) torch.float32"]
    assert len(report["config_sha256"]) == 64


def test_preflight_failure_report(
    study_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failing preflight still writes a report, then raises."""
    _write_config(study_dir)

    def broken(*args: object, **kwargs: object) -> None:
        """Fail like a broken epoch function would."""
        raise RuntimeError("boom")

    monkeypatch.setattr(
        "yoke.utils.training.epoch.array_output.train_DDP_array_epoch", broken
    )
    with pytest.raises(RuntimeError, match="boom"):
        train.main(
            ["--config", "cfg.yaml", "--preflight", "--preflight-report", "r.json"]
        )
    report = json.loads((study_dir / "r.json").read_text())
    assert report == {"passed": False, "error": "RuntimeError: boom"}


# --- training ----------------------------------------------------------------------


def test_training_run_writes_checkpoint_and_provenance(study_dir: Path) -> None:
    """A full run trains, checkpoints, and records the config it ran."""
    _write_config(study_dir)
    assert train.main(["--config", "cfg.yaml", "--studyIDX", "7"]) == 0

    checkpoint = study_dir / "study007_modelState_epoch0002.pth"
    assert checkpoint.is_file()
    for epoch in ("0001", "0002"):
        assert (study_dir / f"training_study007_epoch{epoch}.csv").is_file()
        assert (study_dir / f"validation_study007_epoch{epoch}.csv").is_file()

    digest = (study_dir / train.RESOLVED_SHA256).read_text().strip()
    text = (study_dir / train.RESOLVED_CONFIG).read_text()
    assert text.startswith(f"# Resolved by yoke-train. sha256: {digest}")
    assert "# source: " in text and "cfg.yaml" in text
    resolved = yaml.safe_load(text)
    assert resolved["training"]["epochs"] == {"total": 2, "cycle": 2}

    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert saved["model_class"] == "SwiGLU_mlp"
    assert saved["model_args"]["hidden_dims"] == [8, 8]
    assert saved[EXTRA_STATE_SHA256] == digest
    assert saved[EXTRA_STATE_CONFIG] == resolved
    assert saved["epoch"] == 2


def test_continuation_chain(study_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A two-cycle study resubmits after cycle 1 and finishes from its @-file."""
    _write_config(study_dir, total=2, cycle=1)
    # The study-directory templates yoke-start-study would have rendered.
    (study_dir / "training_input.tmpl").write_text(
        "--config\ncfg.yaml\n--studyIDX\n001\n--submissionType\nshell\n"
        "--continuation\n--checkpoint\n<CHECKPOINT>\n"
    )
    (study_dir / "training_shell.tmpl").write_text(
        "python -u -m yoke.cli.train @<INPUTFILE>\n"
    )
    submitted: list[str] = []
    monkeypatch.setattr("yoke.harnesses.trainer.os.system", submitted.append)

    assert train.main(["--config", "cfg.yaml", "--submissionType", "shell"]) == 0
    first = study_dir / "study001_modelState_epoch0001.pth"
    assert first.is_file()
    assert submitted == ["source study001_restart_training_epoch0002.sh"]
    restart_input = study_dir / "study001_restart_training_epoch0002.input"
    assert f"--checkpoint\n./{first.name}\n" in restart_input.read_text()

    # Cycle 2, launched exactly as the restart script would launch it.
    assert train.main([f"@{restart_input.name}"]) == 0
    second = torch.load(
        study_dir / "study001_modelState_epoch0002.pth",
        map_location="cpu",
        weights_only=False,
    )
    assert second["epoch"] == 2
    assert len(submitted) == 1  # Finished: no further resubmission.
    digest = (study_dir / train.RESOLVED_SHA256).read_text().strip()
    assert second[EXTRA_STATE_SHA256] == digest


def test_continuation_refuses_changed_config(
    study_dir: Path, capsys: pytest.CaptureFixture
) -> None:
    """Continuing with a different resolved config stops with an error."""
    _write_config(study_dir, total=1)
    assert train.main(["--config", "cfg.yaml"]) == 0
    status = train.main(
        [
            "--config",
            "cfg.yaml",
            "--continuation",
            "--checkpoint",
            "study001_modelState_epoch0001.pth",
            "--set",
            "training.optimizer.args.lr=0.5",
        ]
    )
    assert status == train.EXIT_CONFIG_ERROR
    (error,) = _config_errors(capsys.readouterr().err)
    assert error["code"] == "constraint"
    assert "changed mid-chain" in error["message"]


# --- errors ------------------------------------------------------------------------


def test_config_errors_exit_2(study_dir: Path, capsys: pytest.CaptureFixture) -> None:
    """Validation errors print as lines and as one JSON line; exit 2."""
    _write_config(study_dir)
    status = train.main(["--config", "cfg.yaml", "--set", "model.name=MLP"])
    assert status == train.EXIT_CONFIG_ERROR
    err = capsys.readouterr().err
    assert "yoke-train: 1 config error(s):" in err
    (error,) = _config_errors(err)
    assert (error["path"], error["code"]) == ("model.name", "unknown_name")
    assert not (study_dir / train.RESOLVED_CONFIG).exists()


def test_load_errors_exit_2(study_dir: Path, capsys: pytest.CaptureFixture) -> None:
    """Load errors (bad overrides, missing files) are structured too."""
    _write_config(study_dir)
    assert train.main(["--config", "cfg.yaml", "--set", "nonsense"]) == 2
    assert _config_errors(capsys.readouterr().err)[0]["code"] == "parse"
    assert train.main(["--config", "missing.yaml"]) == 2
    assert _config_errors(capsys.readouterr().err)[0]["code"] == "path_not_found"


def test_missing_data_is_caught_before_training(
    study_dir: Path, capsys: pytest.CaptureFixture
) -> None:
    """Path checks run at job start."""
    _write_config(study_dir)
    status = train.main(
        ["--config", "cfg.yaml", "--set", "data.train.args.csv_path=gone.csv"]
    )
    assert status == 2
    codes = {e["code"] for e in _config_errors(capsys.readouterr().err)}
    assert codes == {"path_not_found"}


def test_resubmitting_run_needs_template(
    study_dir: Path, capsys: pytest.CaptureFixture
) -> None:
    """A cycle shorter than total needs training_input.tmpl to resubmit."""
    _write_config(study_dir, total=2, cycle=1)
    assert train.main(["--config", "cfg.yaml"]) == 2
    (error,) = _config_errors(capsys.readouterr().err)
    assert error["path"] == "training.epochs.cycle"
    # A preflight never resubmits, so it does not need the template.
    assert train.main(["--config", "cfg.yaml", "--preflight"]) == 0


def test_missing_continuation_checkpoint(
    study_dir: Path, capsys: pytest.CaptureFixture
) -> None:
    """A continuation checkpoint that does not exist is reported."""
    _write_config(study_dir)
    status = train.main(
        ["--config", "cfg.yaml", "--continuation", "--checkpoint", "nope.pth"]
    )
    assert status == 2
    (error,) = _config_errors(capsys.readouterr().err)
    assert error["code"] == "path_not_found"


@pytest.mark.parametrize(
    "argv",
    [
        ["--config", "cfg.yaml", "--preflight-report", "r.json"],
        ["--config", "cfg.yaml", "--continuation"],
        ["--studyIDX", "1"],
    ],
)
def test_usage_errors(study_dir: Path, argv: list[str]) -> None:
    """Flag combinations that make no sense are argparse usage errors."""
    with pytest.raises(SystemExit) as exc:
        train.main(argv)
    assert exc.value.code == 2
