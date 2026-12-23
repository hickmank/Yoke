LodeRunner-ViT Joint LSC + CYL Training - DDP - Chicoma - config harness
========================================================================

Config-driven version of `../ch_ldrViT_lsc_cyl`. It trains the same 2-frame
`LodeRunnerViT` on the `lsc240420` and `cx241203` PAGOSA datasets, with the same
canonical material channels, `LpLoss`, warmup EMA, and gradient clipping, but
there is no train script: the run is described by `training_config.yaml` and
trained by `yoke-train`. See `dev_plans/config_driven_harness.md` for the
design. The original harness is unchanged and remains the reference.

For the datasets, the canonical channel vocabulary, and the loss conventions,
see `../ch_ldrViT_lsc_cyl/README.md`.

Files
-----

- `training_config.yaml`: the base config (the smoke CSV's study 1: joint
  LSC + CYL, embed 2304, 6 layers, 12 heads, 327.6M parameters).
- `training_input.tmpl`: only `--studyIDX`, `--config`, and the continuation
  block.
- `training_slurm.tmpl`: `../ch_ldrViT_lsc_cyl/training_slurm.tmpl` with the
  launch line `srun python -u -m yoke.cli.train @<INPUTFILE>`.
- `cp_files.txt`: empty. Nothing needs copying: the data paths in the config
  are absolute Chicoma paths, as in the original input template.
- `ldrViT_2frame_lsc_cyl_smoke.csv`: joint (study 1), LSC only (2), and CYL
  only (3), as in the original smoke CSV.

Study columns
-------------

Columns whose names contain a `.` set that path in the config (cells are
read as YAML). The others fill `<KEY>` tokens in `training_slurm.tmpl`.

| column | meaning |
| --- | --- |
| `data.train.mixture.0.weight`, `data.train.mixture.1.weight` | LSC and CYL sampling weights; `0` leaves that dataset out (it is not built and its paths are not checked) |
| `execution.num_workers` | dataloader workers |
| `training.batches.train`, `training.batches.val` | batches per epoch |
| `training.optimizer.args.lr`, `training.scheduler.args.anchor_lr` | the script's `--anchor_lr`: set both (there is no expression language) |
| `KNODES`, `NGPUS`, `allocation` | SLURM settings |

The validation split copies the training split (`like: train`), weights
included, with its own filelists.

Fine-tuning
-----------

Set `model.init.pretrained` to a checkpoint of the same architecture, as a
study column or with `yoke-train --set`. For example, fine-tune the LSC-only
study 2 checkpoint on Cylex alone with a row that sets
`data.train.mixture.0.weight` to `0` and `model.init.pretrained` to
`.../study002_modelState_epoch<E>_ema.pth`. Only the weights are loaded; the
optimizer, LR schedule, EMA warmup, and epoch count start fresh, so a lower
learning rate than the original run is usual. The config's `model.args` must
match the checkpoint's architecture (`yoke-config validate --check-paths`
checks this, reading only the checkpoint's metadata), or set
`model.args: from_pretrained` to take them from the checkpoint.

Launch
------

On Chicoma, from this directory, with the Yoke environment active:

```bash
yoke-start-study --csv ldrViT_2frame_lsc_cyl_smoke.csv --submissionType slurm
```

`yoke-start-study` renders and validates every study's config before creating
anything; add `--dryrun` to stop before `sbatch`. Checks that need the data
(`yoke-config validate <study config> --check-paths`, and
`yoke-train @study###_START.input --preflight`) can only run where the
Chicoma paths exist.

Each study directory gains `study###_config.yaml`, and, once training starts,
`resolved_config.yaml` and `resolved_config.sha256`. The main checkpoints and
their `_ema.pth` companions carry the same config as the top-level keys
`yoke_config` and `yoke_config_sha256`.

Verification status
-------------------

- `tests/harnesses/test_cfg_harnesses.py` checks, for all three smoke studies
  and without data, that this harness hands `HarnessTrainer` the same
  arguments as the script harness: run args, `model_args`, optimizer, LR
  schedule (300 steps), loss, epoch function and kwargs, and EMA settings.
- A full comparison on local Cylex frames, from the LSC-pretrained checkpoint
  (study 3, CPU), gave identical model weights, data, and preflight losses
  (results in the plan, Phase 5).
- Not yet run: LSC data, multi-GPU DDP, and a real SLURM launch. These need an
  HPC smoke test on Chicoma.

Records are written per epoch from the first cycle on
(`training_study001_epoch0001.csv`, `..._epoch0002.csv`, ...); the script
harness writes its whole first cycle to `..._epoch0001.csv`.
