"""Tests for the read-only ``yoke-config`` CLI.

Configs use the seeded synthetic table from :mod:`tests.config.synthetic`.
Every test that runs a subcommand also checks that no file was written.
"""

import json
from pathlib import Path

import pytest
import yaml

from tests.config.synthetic import tabular_config, write_table
from yoke.cli import config as config_cli
from yoke.config import registry


@pytest.fixture
def cfg_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Write the synthetic table and a valid config into the working directory.

    Args:
        tmp_path (Path): Pytest's temporary directory.
        monkeypatch (pytest.MonkeyPatch): Used to change directory.

    Returns:
        Path: The config file.
    """
    monkeypatch.chdir(tmp_path)
    write_table(tmp_path)
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(tabular_config("table.csv")))
    return path


def _run(argv: list[str], capsys: pytest.CaptureFixture) -> tuple[int, str]:
    """Run ``yoke-config``, checking that it writes no files.

    Args:
        argv (list[str]): Arguments.
        capsys (pytest.CaptureFixture): Captures stdout.

    Returns:
        tuple[int, str]: The exit status and stdout.
    """
    before = sorted(Path.cwd().rglob("*"))
    status = config_cli.main(argv)
    assert sorted(Path.cwd().rglob("*")) == before, "yoke-config wrote a file"
    return status, capsys.readouterr().out


def test_catalog_json(cfg_path: Path, capsys: pytest.CaptureFixture) -> None:
    """``catalog --json`` prints the catalog."""
    status, out = _run(["catalog", "--json"], capsys)
    assert status == 0
    data = json.loads(out)
    assert [c["name"] for c in data["components"]["model"]] == registry.names("model")


def test_catalog_text(cfg_path: Path, capsys: pytest.CaptureFixture) -> None:
    """The text catalog lists names; ``--name`` adds parameters and partners."""
    status, out = _run(["catalog", "--kind", "loss"], capsys)
    assert status == 0
    assert out.startswith("loss:\n  LpLoss: ")
    status, out = _run(["catalog", "--name", "train_DDP_loderunner_epoch"], capsys)
    assert 'dataset (str, default "pli")' in out
    assert "variant train_DDP_loderunner_epoch (dataset: pli_2frame_lp)" in out
    status, out = _run(["catalog", "--name", "TabularCSV_DataSet"], capsys)
    assert "csv_path (str, required)" in out
    assert 'contract: "array"' in out


def test_schema(cfg_path: Path, capsys: pytest.CaptureFixture) -> None:
    """``schema`` prints the JSON Schema."""
    status, out = _run(["schema"], capsys)
    assert status == 0
    assert json.loads(out)["title"] == "Yoke training config"


def test_validate(cfg_path: Path, capsys: pytest.CaptureFixture) -> None:
    """``validate`` exits 0 for a valid config and 1 with errors."""
    assert _run(["validate", "cfg.yaml"], capsys) == (0, "Config is valid.\n")
    assert _run(["validate", "cfg.yaml", "--check-paths"], capsys)[0] == 0

    status, out = _run(["validate", "cfg.yaml", "--set", "model.name=MLP"], capsys)
    assert status == 1
    assert out.startswith("1 config error(s):\n  model.name: [unknown_name]")

    status, out = _run(
        ["validate", "cfg.yaml", "--json", "--set", "training.batch_size=0"], capsys
    )
    assert status == 1
    data = json.loads(out)
    assert data["valid"] is False
    assert data["errors"][0]["path"] == "training.batch_size"


def test_validate_json_valid(cfg_path: Path, capsys: pytest.CaptureFixture) -> None:
    """``validate --json`` on a valid config reports no errors."""
    status, out = _run(["validate", "cfg.yaml", "--json"], capsys)
    assert status == 0
    assert json.loads(out) == {"valid": True, "errors": []}


def test_validate_check_paths(cfg_path: Path, capsys: pytest.CaptureFixture) -> None:
    """Path checks run only with ``--check-paths``."""
    argv = ["validate", "cfg.yaml", "--set", "data.train.args.csv_path=gone.csv"]
    assert _run(argv, capsys)[0] == 0
    status, out = _run([*argv, "--check-paths"], capsys)
    assert status == 1
    assert "[path_not_found]" in out


def test_load_error(cfg_path: Path, capsys: pytest.CaptureFixture) -> None:
    """Load errors are reported like validation errors."""
    status, out = _run(["resolve", "missing.yaml", "--json"], capsys)
    assert status == 1
    assert json.loads(out)["errors"][0]["code"] == "path_not_found"


def test_resolve(cfg_path: Path, capsys: pytest.CaptureFixture) -> None:
    """``resolve`` prints the defaults-filled config and its hash."""
    status, out = _run(["resolve", "cfg.yaml"], capsys)
    assert status == 0
    first, _, body = out.partition("\n")
    assert first.startswith("# sha256: ")
    resolved = yaml.safe_load(body)
    assert resolved["training"]["epochs"]["cycle"] == 2

    status, out = _run(["resolve", "cfg.yaml", "--json"], capsys)
    data = json.loads(out)
    assert data["config"] == resolved
    assert first == f"# sha256: {data['sha256']}"


def test_resolve_refuses_invalid(cfg_path: Path, capsys: pytest.CaptureFixture) -> None:
    """``resolve`` prints errors, not a config, when the config is invalid."""
    status, out = _run(["resolve", "cfg.yaml", "--set", "loss.name=L"], capsys)
    assert status == 1
    assert "[unknown_name]" in out


def test_inspect_model(cfg_path: Path, capsys: pytest.CaptureFixture) -> None:
    """``inspect-model`` reports the class, args, and parameter count."""
    status, out = _run(["inspect-model", "cfg.yaml", "--json"], capsys)
    assert status == 0
    report = json.loads(out)
    assert report["model_class"] == "SwiGLU_mlp"
    assert report["model_args"]["hidden_dims"] == [8, 8]
    assert report["parameters"] > 0
    status, out = _run(["inspect-model", "cfg.yaml"], capsys)
    assert out.startswith("model_class: SwiGLU_mlp\nparameters: ")
    assert "model_args (from config):" in out
