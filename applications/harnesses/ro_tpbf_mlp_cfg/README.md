TPBF melt-pool MLP - k-fold - rocinante (CPU) - config harness
==============================================================

Config-driven version of `../ro_tpbf_mlp`. It trains the same SwiGLU MLP on the
same table, splits, and schedule, but there is no train script: the whole run is
described by `training_config.yaml` and trained by `yoke-train`. See
`dev_plans/config_driven_harness.md` for the design. The original harness is
unchanged and remains the reference.

For the problem, the data, and the model, see `../ro_tpbf_mlp/README.md`. The
config states the same settings: inputs `power_W`, `scan_speed_mps`, `sigma_m`,
`S_wpct` (`log10`); the four melt-pool targets; `melted == True` rows only;
folds stratified by `stratum`; `SwiGLU_mlp` 4 -> [64, 64, 64] -> 4 (17,796
parameters); `VectorLpLoss`; AdamW; cosine LR with warmup, stepped every batch.

Files
-----

- `training_config.yaml`: the base config. Each study overrides it through
  the CSV's dotted columns.
- `training_input.tmpl`: only `--studyIDX`, `--config`, and the continuation
  block.
- `training_slurm.tmpl`: `../ro_tpbf_mlp/training_slurm.tmpl` with the launch
  line `python -u -m yoke.cli.train @<INPUTFILE>`.
- `cp_files.txt`: copies the table from `../ro_tpbf_mlp` into every study
  directory. The table is not duplicated in this harness; the config reads it
  as `./tpbf_training_set_261105.csv` from the study directory, where
  `yoke-train` runs.
- `tpbf_kfold_smoke.csv`: studies 901-902, as in the original smoke CSV.

Study columns
-------------

Columns whose names contain a `.` set that path in the config (cells are
read as YAML: `0.01`, `"[64, 64, 64]"`). The others fill `<KEY>` tokens in
`training_slurm.tmpl`.

| column | meaning |
| --- | --- |
| `data.train.args.fold`, `data.train.args.split_seed` | the k-fold split; the validation split copies them (`like: train`) |
| `training.epochs.total`, `training.epochs.cycle` | epoch budget, and epochs per SLURM job |
| `training.scheduler.args.terminal_steps` | LR schedule length; 19 x total epochs |
| `training.batches.train_per_val` | validate every N epochs |
| `model.args.hidden_dims` | hidden widths, e.g. `"[32, 32]"` |
| `training.optimizer.args.weight_decay` | AdamW weight decay |
| `PARTITION`, `QOS`, `WALLTIME`, `RESERVATION_OPT` | SLURM settings per job |
| `allocation` | SLURM account (`xd`) |

Any other config path can be swept the same way, for example
`data.train.args.input_cols` together with `model.args.input_dim` (the
validator checks that they agree). There is no expression language, so a
learning-rate sweep sets both `training.optimizer.args.lr` and
`training.scheduler.args.anchor_lr`.

Launch
------

From this directory, with the Yoke environment active:

```bash
yoke-config validate training_config.yaml --check-paths   # optional
yoke-start-study --csv tpbf_kfold_smoke.csv --rundir ./runs \
    --cpFile cp_files.txt --submissionType slurm
```

`yoke-start-study` renders and validates every study's config before creating
anything; add `--dryrun` to stop before `sbatch`. To preflight one study
without training:

```bash
cd runs/study_901
yoke-train @study901_START.input --preflight
```

Each study directory gains `study###_config.yaml` (the config for that row),
and, once training starts, `resolved_config.yaml` and `resolved_config.sha256`
(the config that ran, all defaults filled in). The checkpoints carry the
same config as the top-level keys `yoke_config` and `yoke_config_sha256`.

Differences from the script harness
-----------------------------------

- `summarize_kfold.py` and `baselines_kfold.py` are not included. They read
  the script harness's rendered argument files (`--fold`, `--input_cols`, ...),
  which a config study does not have.
- Record files are written per epoch from the first cycle on
  (`training_study901_epoch0001.csv`, `..._epoch0002.csv`, ...). The script
  harness writes its whole first cycle to `..._epoch0001.csv`.
- Equivalence with the script harness (model, initial weights, optimizer, LR
  schedule, loss, data, and preflight losses) is checked by
  `tests/harnesses/test_cfg_harnesses.py`.
