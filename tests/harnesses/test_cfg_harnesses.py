"""The two config-harness conversions, and their equivalence with the scripts.

``ro_tpbf_mlp_cfg`` and ``ch_ldrViT_lsc_cyl_cfg`` are config versions of the
script harnesses ``ro_tpbf_mlp`` and ``ch_ldrViT_lsc_cyl`` (plan, Phase 5).
Each test copies the harness directories into ``tmp_path`` and renders their
smoke CSVs with ``--dryrun`` semantics, so nothing is written into the repo
and no job is submitted.

No real data is used. The TPBF table is replaced by a seeded synthetic table
with the same column names. The LSC+CYL comparison checks the wiring without
building the 327.6M-parameter model or reading data; the full comparison on
real data was run once, outside the test suite, and its results are recorded in
``dev_plans/config_driven_harness.md`` (Phase 5).
"""

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tests.harnesses.equivalence import (
    compare,
    config_wiring,
    preflight,
    script_wiring,
)
from yoke.harnesses.base import HarnessStudy

HARNESSES = Path(__file__).resolve().parents[2] / "applications" / "harnesses"
TPBF_TABLE = "tpbf_training_set_261105.csv"


def _write_tpbf_like_table(path: Path, n_rows: int = 60, seed: int = 0) -> None:
    """Write a random table with the TPBF harness's column names only.

    Args:
        path (Path): Target CSV.
        n_rows (int): Number of rows.
        seed (int): Seed of the ``numpy`` generator.
    """
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.5, 2.0, size=(n_rows, 4))
    table = pd.DataFrame(
        {
            "name": [f"r{i:03d}" for i in range(n_rows)],
            "stratum": ["base" if i % 3 else "transition" for i in range(n_rows)],
            "melted": [i >= 2 for i in range(n_rows)],
            "power_W": x[:, 0],
            "scan_speed_mps": x[:, 1],
            "sigma_m": x[:, 2],
            "S_wpct": x[:, 3],
            **{
                col: x @ rng.normal(size=4) + 10.0
                for col in ("depth_um", "width_um", "fwhm_um", "length_um")
            },
        }
    )
    table.to_csv(path, index=False)


def _render(root: Path, name: str, csv: str, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Render a copied harness's study CSV into ``root/<name>_runs``.

    Args:
        root (Path): Where the harness copies live.
        name (str): Harness directory name.
        csv (str): Study CSV in that harness.
        monkeypatch (pytest.MonkeyPatch): Used to change directory.

    Returns:
        Path: The run directory holding ``study_###`` directories.
    """
    monkeypatch.chdir(root / name)
    rundir = root / f"{name}_runs"
    study = HarnessStudy(
        rundir=str(rundir),
        template_dir=".",
        cp_file="cp_files.txt",
        submission_type="slurm",
        dryrun=True,
    )
    assert not study.check_study_configs(study.load_hyperparameters(csv))
    for row in study.load_hyperparameters(csv):
        study.run_study(row)
    return rundir


@pytest.fixture
def tpbf(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    """Copy and render both TPBF harnesses, with a synthetic table.

    Args:
        tmp_path (Path): Pytest's temporary directory.
        monkeypatch (pytest.MonkeyPatch): Used to change directory.

    Returns:
        tuple[Path, Path]: The script and config run directories.
    """
    for name in ("ro_tpbf_mlp", "ro_tpbf_mlp_cfg"):
        shutil.copytree(
            HARNESSES / name,
            tmp_path / name,
            ignore=shutil.ignore_patterns(TPBF_TABLE, "runs", "__pycache__"),
        )
    # The config harness's cp_files.txt copies ../ro_tpbf_mlp/<table>.
    _write_tpbf_like_table(tmp_path / "ro_tpbf_mlp" / TPBF_TABLE)
    script_runs = _render(tmp_path, "ro_tpbf_mlp", "tpbf_kfold_smoke.csv", monkeypatch)
    config_runs = _render(
        tmp_path, "ro_tpbf_mlp_cfg", "tpbf_kfold_smoke.csv", monkeypatch
    )
    return script_runs, config_runs


def test_tpbf_cfg_renders(tpbf: tuple[Path, Path]) -> None:
    """Each study gets its config, the copied table, and the launch line."""
    _, config_runs = tpbf
    study = config_runs / "study_902"
    names = sorted(p.name for p in study.iterdir())
    assert names == sorted(
        [
            TPBF_TABLE,
            "study902_START.input",
            "study902_START.slurm",
            "study902_config.yaml",
            "training_input.tmpl",
            "training_slurm.tmpl",
        ]
    )
    slurm = (study / "study902_START.slurm").read_text()
    assert "python -u -m yoke.cli.train @study902_START.input" in slurm
    assert "#SBATCH --account=xd" in slurm


@pytest.mark.parametrize("study", [901, 902])
def test_tpbf_equivalence(tpbf: tuple[Path, Path], study: int) -> None:
    """The config harness trains exactly as the script harness does."""
    script_runs, config_runs = tpbf
    script_dir = script_runs / f"study_{study}"
    config_dir = config_runs / f"study_{study}"
    script = script_wiring(
        script_dir / "train_tpbf_mlp.py", [f"@study{study}_START.input"], script_dir
    )
    config = config_wiring(
        config_dir / f"study{study}_config.yaml", config_dir, studyIDX=study
    )
    result = compare(script, config)
    assert result["differences"] == []
    facts = result["facts"]
    assert facts["identical_initial_weights"] is True
    assert facts["parameters"] == 17796

    reports = [preflight(side) for side in (script, config)]
    assert reports[0]["losses"] == reports[1]["losses"]
    assert reports[0]["batch"] == reports[1]["batch"]


@pytest.fixture
def lsc_cyl(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    """Copy and render both LSC+CYL harnesses (no data is read).

    Args:
        tmp_path (Path): Pytest's temporary directory.
        monkeypatch (pytest.MonkeyPatch): Used to change directory.

    Returns:
        tuple[Path, Path]: The script and config run directories.
    """
    for name in ("ch_ldrViT_lsc_cyl", "ch_ldrViT_lsc_cyl_cfg"):
        shutil.copytree(
            HARNESSES / name,
            tmp_path / name,
            ignore=shutil.ignore_patterns("runs", "__pycache__"),
        )
    csv = "ldrViT_2frame_lsc_cyl_smoke.csv"
    return (
        _render(tmp_path, "ch_ldrViT_lsc_cyl", csv, monkeypatch),
        _render(tmp_path, "ch_ldrViT_lsc_cyl_cfg", csv, monkeypatch),
    )


@pytest.mark.parametrize("study", [1, 2, 3])
def test_lsc_cyl_wiring_equivalence(lsc_cyl: tuple[Path, Path], study: int) -> None:
    """Joint, LSC-only, and CYL-only studies wire up as the script does.

    The 327.6M-parameter model and the Chicoma data are not built here; the
    model args are compared through the script's own ``make_model_args``.
    """
    script_runs, config_runs = lsc_cyl
    script_dir = script_runs / f"study_{study:03d}"
    config_dir = config_runs / f"study_{study:03d}"
    script = script_wiring(
        script_dir / "train_ldrViT_2frame_lsc_cyl.py",
        [f"@study{study:03d}_START.input"],
        script_dir,
    )
    config = config_wiring(
        config_dir / f"study{study:03d}_config.yaml", config_dir, studyIDX=study
    )
    result = compare(script, config, build_model=False, build_data=False)
    assert result["differences"] == []
