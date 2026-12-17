"""Tests for config harnesses: ``HarnessStudy`` with ``training_config.yaml``.

A config harness's hyperparameter CSV mixes **dotted columns** (config
overrides, such as ``model.args.hidden_dims``) with plain ``<KEY>`` columns for
the submission template. These tests render studies from a synthetic harness,
check the dotted-column rules, and run a full launch-train-continue cycle
through ``yoke-start-study`` and ``yoke-train`` on a seeded synthetic table. No
job is submitted: studies use ``--dryrun``, and the trainer's resubmission call
is replaced by a recorder.
"""

from pathlib import Path

import pytest
import torch
import yaml

from tests.config.synthetic import tabular_config, write_table
from yoke.cli import start_study, train
from yoke.config.loader import parse_yaml_value
from yoke.harnesses.base import HarnessStudy, StudyConfigError

#: The short input template of a config harness (plan §3.2).
INPUT_TMPL = (
    "--studyIDX\n<studyIDX>\n--config\nstudy<studyIDX>_config.yaml\n"
    "# <<optional:CONTINUATION>>\n--continuation\n--checkpoint\n<CHECKPOINT>\n"
    "# <<end>>\n"
)
#: A shell submission template using the config-harness launch line (D7).
SHELL_TMPL = "#!/bin/bash\n# nodes <KNODES>\npython -u -m yoke.cli.train @<INPUTFILE>\n"


def _harness(directory: Path, csv_text: str, **config: int) -> Path:
    """Write a config harness: base config, templates, CSV, and data.

    Args:
        directory (Path): The harness directory.
        csv_text (str): The hyperparameter CSV.
        **config (int): ``total``/``cycle`` for the base config.

    Returns:
        Path: The harness directory.
    """
    table = write_table(directory)
    base = tabular_config(str(table), **config)
    (directory / "training_config.yaml").write_text(yaml.safe_dump(base))
    (directory / "training_input.tmpl").write_text(INPUT_TMPL)
    (directory / "training_shell.tmpl").write_text(SHELL_TMPL)
    (directory / "cp_files.txt").write_text("")
    (directory / "hyperparameters.csv").write_text(csv_text)
    return directory


def _study(directory: Path) -> HarnessStudy:
    """Make a dry-run shell ``HarnessStudy`` for a harness directory.

    Args:
        directory (Path): The harness directory.

    Returns:
        HarnessStudy: The study launcher.
    """
    return HarnessStudy(
        rundir=str(directory / "runs"),
        template_dir=str(directory),
        cp_file=str(directory / "cp_files.txt"),
        submission_type="shell",
        dryrun=True,
    )


def _codes(exc: pytest.ExceptionInfo) -> list[tuple[str, str]]:
    """Return ``(path, code)`` pairs of a raised :class:`StudyConfigError`.

    Args:
        exc (pytest.ExceptionInfo): The captured exception.

    Returns:
        list[tuple[str, str]]: One pair per error.
    """
    return [(err.path, err.code) for err in exc.value.errors]


CSV = (
    "studyIDX,model.args.hidden_dims,training.optimizer.args.lr,"
    "model.args.dropout,KNODES\n"
    '1,"[8, 8]",1e-3,0.0,1\n'
    '2,"[16]",5e-05,0.1,2\n'
)


def test_renders_study_configs(tmp_path: Path) -> None:
    """Dotted columns become config overrides; plain columns fill templates."""
    harness = _study(_harness(tmp_path, CSV))
    assert harness.config_enabled
    for study in harness.load_hyperparameters(str(tmp_path / "hyperparameters.csv")):
        harness.run_study(study)

    study_dir = tmp_path / "runs" / "study_002"
    text = (study_dir / "study002_config.yaml").read_text()
    assert text.startswith("# Written by yoke-start-study for study 002")
    cfg = yaml.safe_load(text)
    assert cfg["model"]["args"]["hidden_dims"] == [16]
    assert cfg["training"]["optimizer"]["args"]["lr"] == 5e-5
    assert cfg["model"]["args"]["dropout"] == 0.1  # A defaulted path, swept.
    # ``like: train`` was expanded when the config was loaded.
    assert cfg["data"]["validation"]["args"]["split"] == "holdout"

    start = (study_dir / "study002_START.input").read_text()
    assert start == (
        "--studyIDX\n002\n--config\nstudy002_config.yaml\n--submissionType\nshell\n"
    )
    restart = (study_dir / "training_input.tmpl").read_text()
    assert "--continuation\n--checkpoint\n<CHECKPOINT>\n" in restart
    assert "# nodes 2\n" in (study_dir / "study002_START.sh").read_text()


@pytest.mark.parametrize(
    ("cell", "value"),
    [
        ("true", True),
        ("null", None),
        ("1e-05", 1e-05),
        ('"[1, 2]"', [1, 2]),
        ("abc", "abc"),
    ],
)
def test_cells_are_yaml(tmp_path: Path, cell: str, value: object) -> None:
    """Dotted cells keep their raw text and parse as YAML, not via pandas."""
    harness = _study(_harness(tmp_path, f"studyIDX,a.b\n1,{cell}\n"))
    (study,) = harness.load_hyperparameters(str(tmp_path / "hyperparameters.csv"))
    assert parse_yaml_value(study["a.b"]) == value


def test_unknown_dotted_column(tmp_path: Path) -> None:
    """A misspelled leaf is caught by validation, with a suggestion."""
    harness = _study(_harness(tmp_path, "studyIDX,model.args.hiden_dims\n1,[4]\n"))
    (study,) = harness.load_hyperparameters(str(tmp_path / "hyperparameters.csv"))
    with pytest.raises(StudyConfigError) as exc:
        harness.run_study(study)
    assert _codes(exc) == [("model.args.hiden_dims", "unknown_arg")]
    assert exc.value.errors[0].hint.startswith("Did you mean 'hidden_dims'")
    assert "study 001" in str(exc.value)
    assert not (tmp_path / "runs" / "study_001").exists()


def test_unknown_dotted_parent(tmp_path: Path) -> None:
    """A column whose parent path does not exist is rejected before loading."""
    csv = "studyIDX,modle.args.hidden_dims,training.batch_size.x\n1,[4],1\n"
    harness = _study(_harness(tmp_path, csv))
    (study,) = harness.load_hyperparameters(str(tmp_path / "hyperparameters.csv"))
    with pytest.raises(StudyConfigError) as exc:
        harness.study_config(study)
    assert _codes(exc) == [
        ("modle.args.hidden_dims", "unknown_key"),
        ("training.batch_size.x", "unknown_key"),
    ]
    assert exc.value.errors[0].hint.startswith("Did you mean 'model'")
    assert "not a mapping" in exc.value.errors[1].message


def test_new_leaf_under_existing_block(tmp_path: Path) -> None:
    """A leaf absent from the base can be set if its parent block exists."""
    _harness(tmp_path, "studyIDX,model.init.method\n1,full\n")
    base = yaml.safe_load((tmp_path / "training_config.yaml").read_text())
    base["model"]["init"] = {}
    (tmp_path / "training_config.yaml").write_text(yaml.safe_dump(base))
    harness = _study(tmp_path)
    (study,) = harness.load_hyperparameters(str(tmp_path / "hyperparameters.csv"))
    assert harness.study_config(study).data["model"]["init"] == {"method": "full"}


def test_empty_cell(tmp_path: Path) -> None:
    """An empty dotted cell is an error, not NaN."""
    csv = "studyIDX,training.batch_size\n1,4\n2,\n"
    harness = _study(_harness(tmp_path, csv))
    studies = harness.load_hyperparameters(str(tmp_path / "hyperparameters.csv"))
    harness.study_config(studies[0])
    with pytest.raises(StudyConfigError) as exc:
        harness.study_config(studies[1])
    assert _codes(exc) == [("training.batch_size", "missing")]


def test_invalid_values_are_validation_errors(tmp_path: Path) -> None:
    """Rendered configs are validated: types, ranges, and compatibility."""
    csv = "studyIDX,training.batch_size,loss.args.reduction\n1,zero,mean\n"
    harness = _study(_harness(tmp_path, csv))
    (study,) = harness.load_hyperparameters(str(tmp_path / "hyperparameters.csv"))
    with pytest.raises(StudyConfigError) as exc:
        harness.study_config(study)
    assert _codes(exc) == [
        ("training.batch_size", "type"),
        ("loss.args.reduction", "incompatible"),
    ]


def test_bad_base_config(tmp_path: Path) -> None:
    """An unloadable base config fails every study with its load errors."""
    harness = _study(_harness(tmp_path, "studyIDX,KNODES\n1,1\n"))
    (tmp_path / "training_config.yaml").write_text("data: [unclosed\n")
    (study,) = harness.load_hyperparameters(str(tmp_path / "hyperparameters.csv"))
    with pytest.raises(StudyConfigError) as exc:
        harness.study_config(study)
    assert _codes(exc) == [("", "parse")]


def test_check_study_configs_collects_all(tmp_path: Path) -> None:
    """Every failing row is reported; passing rows are not."""
    csv = "studyIDX,training.batch_size\n1,4\n2,0\n3,\n"
    harness = _study(_harness(tmp_path, csv))
    studies = harness.load_hyperparameters(str(tmp_path / "hyperparameters.csv"))
    failures = harness.check_study_configs(studies)
    assert [f.studyIDX for f in failures] == [2, 3]


def test_script_harness_unchanged(tmp_path: Path) -> None:
    """Without training_config.yaml, dotted columns keep pandas' values."""
    _harness(tmp_path, "studyIDX,a.b\n1,2\n")
    (tmp_path / "training_config.yaml").unlink()
    harness = _study(tmp_path)
    assert not harness.config_enabled
    (study,) = harness.load_hyperparameters(str(tmp_path / "hyperparameters.csv"))
    assert study["a.b"] == 2
    assert harness.check_study_configs([study]) == []


def _start_study(harness_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Run ``yoke-start-study --dryrun`` (shell) from the harness directory.

    Args:
        harness_dir (Path): The harness directory.
        monkeypatch (pytest.MonkeyPatch): Used to set cwd and ``sys.argv``.
    """
    monkeypatch.chdir(harness_dir)
    monkeypatch.setattr(
        "sys.argv",
        [
            "yoke-start-study",
            "--csv",
            "hyperparameters.csv",
            "--rundir",
            "runs",
            "--submissionType",
            "shell",
            "--dryrun",
        ],
    )
    start_study.main()


def test_start_study_stops_on_bad_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    """One bad row stops the launch before any study directory is made."""
    _harness(tmp_path, "studyIDX,training.batch_size\n1,4\n2,-1\n")
    with pytest.raises(SystemExit) as exc:
        _start_study(tmp_path, monkeypatch)
    assert exc.value.code == 1
    err = capsys.readouterr().err
    assert "study 002: 1 config error(s):" in err
    assert "training.batch_size: [constraint]" in err
    assert "nothing was created or submitted" in err
    assert not (tmp_path / "runs" / "study_001").exists()


def test_launch_train_and_continue(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    """``yoke-start-study`` then two ``yoke-train`` cycles, as on a cluster."""
    csv = 'studyIDX,model.args.hidden_dims,KNODES\n1,"[4, 4]",1\n'
    _harness(tmp_path, csv, total=2, cycle=1)
    _start_study(tmp_path, monkeypatch)
    study_dir = tmp_path / "runs" / "study_001"
    assert "[DRY RUN]" in capsys.readouterr().out

    submitted: list[str] = []
    monkeypatch.setattr("yoke.harnesses.trainer.os.system", submitted.append)
    monkeypatch.chdir(study_dir)
    # Cycle 1, from the first-launch input file the template rendered.
    assert train.main(["@study001_START.input"]) == 0
    assert submitted == ["source study001_restart_training_epoch0002.sh"]
    restart_sh = (study_dir / "study001_restart_training_epoch0002.sh").read_text()
    assert "@study001_restart_training_epoch0002.input" in restart_sh

    # Cycle 2, from the restart input file, exactly as the restart script runs.
    assert train.main(["@study001_restart_training_epoch0002.input"]) == 0
    saved = torch.load(
        study_dir / "study001_modelState_epoch0002.pth",
        map_location="cpu",
        weights_only=False,
    )
    assert saved["epoch"] == 2
    assert saved["model_args"]["hidden_dims"] == [4, 4]
    assert len(submitted) == 1


def test_config_edited_mid_chain_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    """Editing a study's config between cycles stops the continuation."""
    _harness(tmp_path, "studyIDX,KNODES\n1,1\n", total=2, cycle=1)
    _start_study(tmp_path, monkeypatch)
    study_dir = tmp_path / "runs" / "study_001"
    monkeypatch.setattr("yoke.harnesses.trainer.os.system", lambda cmd: 0)
    monkeypatch.chdir(study_dir)
    assert train.main(["@study001_START.input"]) == 0

    config = study_dir / "study001_config.yaml"
    config.write_text(config.read_text().replace("batch_size: 4", "batch_size: 2"))
    capsys.readouterr()
    status = train.main(["@study001_restart_training_epoch0002.input"])
    assert status == train.EXIT_CONFIG_ERROR
    assert "changed mid-chain" in capsys.readouterr().err
    assert not (study_dir / "study001_modelState_epoch0002.pth").exists()
