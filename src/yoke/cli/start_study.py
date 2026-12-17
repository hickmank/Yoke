"""Yoke CLI: Launch a training or evaluation study from a harness directory.

This CLI tool prepares and configures job submission files for running a study
using a provided harness configuration (templates, scripts, and hyperparams).

Usage:
    yoke-start-study [--cpFile cp_files.txt] [--csv hyperparams.csv] [--rundir runs]

Expected Files in Harness Directory:
    - training_input.tmpl
    - training_slurm.tmpl
    - cp_files.txt
    - <study_parameters>.csv
    - <training_routine>.py, or training_config.yaml for a config harness

For a config harness, every row's ``study###_config.yaml`` is rendered and
validated first; if any row fails, the errors are printed and nothing is
created or submitted.
"""

import argparse
import sys

from yoke.helpers import cli
from yoke.harnesses.base import HarnessStudy


def main() -> None:
    """Entry point for the ``yoke-start-study`` console script.

    Parses command-line arguments, constructs a :class:`HarnessStudy` from the
    harness configuration in the current directory, loads the hyperparameter CSV,
    and runs each study row.
    """
    parser = argparse.ArgumentParser(
        prog="yoke-start-study",
        description="Starts execution of a Yoke training harness study.",
    )
    parser = cli.add_default_args(parser)
    args = parser.parse_args()

    harness = HarnessStudy(
        rundir=args.rundir,
        template_dir=".",
        cp_file=args.cpFile,
        submission_type=args.submissionType,
        dryrun=args.dryrun,
    )
    study_list = harness.load_hyperparameters(args.csv)

    failures = harness.check_study_configs(study_list)
    if failures:
        for failure in failures:
            print(failure, file=sys.stderr)
        print(
            f"yoke-start-study: {len(failures)} study config(s) invalid; nothing "
            "was created or submitted.",
            file=sys.stderr,
        )
        sys.exit(1)

    for study in study_list:
        harness.run_study(study)


if __name__ == "__main__":
    main()
