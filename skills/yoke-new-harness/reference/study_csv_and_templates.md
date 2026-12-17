# Study CSV and Template Rules

How `yoke-start-study` (`yoke.cli.start_study`) and
`yoke.harnesses.base.HarnessStudy` turn a harness directory into
`runs/study_###/` directories, and how continuation re-renders them. Knowing
these rules prevents silent mistakes: a misspelled `<KEY>` is **not** an
error, it just stays in the file.

## The study CSV

Read with
`pd.read_csv(csv, sep=",", header=0, index_col=0, comment="#", engine="python")`.

- The **first column** is the study index. Name it `studyIDX`. Each row
  becomes `runs/study_<NNN>/`.
- Every other column is a substitution key. Column `FOO` replaces `<FOO>` in
  the templates.
- Lines starting with `#` are comments. A `#` inside a value cuts the value
  off.
- Don't put spaces after commas: string values would keep them.
- Empty cells become NaN and render as `nan`. Fill every cell.
- An all-integer column renders as integers. A float column renders with
  Python's `str` (for example `0.0001`, `1e-05`).
- Conventional columns: `KNODES`, `NGPUS` (used by GPU SLURM templates; a
  CPU-mode template runs one task on one node and needs neither),
  `train_script` (the script filename, also listed in `cp_files.txt`), and
  `allocation` (the SLURM account, if the template uses `<allocation>`).
- Keep a small **smoke-test CSV** (2–3 rows, few batches) next to the
  production one, as `ch_ldrViT_lsc_cyl/ldrViT_2frame_lsc_cyl_smoke.csv`
  does, with `#` comment lines explaining each row.

## Dotted columns (config harnesses)

In a harness with `training_config.yaml`, a column whose name contains a `.`
is a **config override**: `model.args.embed_dim` sets that path in the
study's config, exactly like `yoke-train --set model.args.embed_dim=<cell>`.
`HarnessStudy` writes each row's config to
`runs/study_NNN/studyNNN_config.yaml`. Rules:

- Cells are read as **YAML values** from the raw text: `512` (int), `5e-5`
  (float), `true` (bool), `null`, `abc` (string). A list needs a quoted flow
  list: `"[density, energy]"`, `"[64, 64]"`. Integer path segments index
  lists: `data.train.mixture.0.weight`.
- An **empty cell is an error** (it is not `nan`). Move a setting that not
  every study gives into `training_config.yaml`.
- The column's **parent path must exist** in the base config, with defaults
  filled. The leaf may be new (`model.init.pretrained` under `init: {}`);
  normal validation then checks it, so a misspelled leaf fails with a
  did-you-mean hint.
- There is no expression language. Values that must agree are separate
  columns set together (for example `model.args.embed_dim` and
  `model.args.attention_head_dim`, or `training.optimizer.args.lr` and
  `training.scheduler.args.anchor_lr`); the validator checks the registered
  constraints.
- Submission-template keys (`KNODES`, `NGPUS`, `allocation`) never contain a
  dot, and still fill `<KEY>` tokens. There is no `train_script` column.
- `yoke-start-study` renders and validates **every** row's config before it
  creates any study directory. One bad row stops the launch, with each
  failing study's errors printed, including under `--dryrun`.

## Value formatting (`yoke.helpers.strings.replace_keys`)

| Key or type | Rendered as |
| --- | --- |
| `studyIDX` | 3 digits, zero-padded (`007`) |
| float | `str(value)` |
| bool | `True` / `False` |
| int | `%d` |
| str | as is |
| anything else | `ValueError` |

## `training_input.tmpl`

The train script's `@`-file: one argparse token per line (flag on one line,
value on the next; a list flag is followed by one value per line).

```
--studyIDX
<studyIDX>
--FILELIST_DIR
/path/on/the/cluster/applications/filelists/
--some_flag
<SOME_KEY>
--trn_rcrd_filename
./training_study<studyIDX>_epoch<epochIDX>.csv
--val_rcrd_filename
./validation_study<studyIDX>_epoch<epochIDX>.csv
--total_epochs
100
--cycle_epochs
3
# <<optional:CONTINUATION>>
--continuation
--checkpoint
<CHECKPOINT>
# <<end>>
```

- **Required**: the `# <<optional:CONTINUATION>>` block at the end, exactly as
  above.
- Optional blocks: lines between `# <<optional:KEY>>` and `# <<end>>` are kept
  only if `KEY` is present in the substitutions (presence, not truth). The
  marker lines are never written out. Blocks can't be nested. Only input
  and evaluation templates support them; the training submission template
  does not.
- Machine-specific paths (data and filelist directories) live here, never in
  `src/yoke`.
- Values that never vary are written literally. Values that vary per study
  are `<KEY>`s with a CSV column.
- Every flag must exist in the train script's parser. The `@`-file is parsed
  by argparse, so a typo is an error at job start.

## Config harness `training_input.tmpl`

A config harness's input template holds only the run identity:

```text
--studyIDX
<studyIDX>
--config
study<studyIDX>_config.yaml
# <<optional:CONTINUATION>>
--continuation
--checkpoint
<CHECKPOINT>
# <<end>>
```

Continuation works as below, unchanged.

## Submission template

`training_slurm.tmpl` (made by `yoke-slurm-template`) or `training_shell.tmpl`.
Plain `<KEY>` substitution, no optional blocks. Required tokens:
`<studyIDX>`, `<epochIDX>`, `<train_script>`, `<INPUTFILE>`, plus `<KNODES>`
and `<NGPUS>` for a GPU SLURM template. A CPU-mode SLURM template
(`device_type="cpu"`) needs only the first four (and `<allocation>`, if
used).

For a config harness there is no `<train_script>` token: the template runs
`python -u -m yoke.cli.train @<INPUTFILE>` (`srun python -u -m
yoke.cli.train @<INPUTFILE>` for multi-GPU).

For `shell` submission, the script is run with `source`. Its job is to run
`python <train_script> @<INPUTFILE>` (see
`applications/harnesses/moving_mnist/training_shell.tmpl`). Continuation
resubmits with the type in `args.submissionType` (declared by
`yoke.helpers.cli.add_default_args`, default `slurm`). `HarnessStudy` appends
`--submissionType <type>` to `studyNNN_START.input` and to the study's
`training_input.tmpl`, unless the template already sets it, so restarts keep
the type given to `yoke-start-study`. Studies created before this was added
(2026-12-15) need the line in `training_input.tmpl` by hand.

## What happens at study creation (`HarnessStudy.run_study`)

For each CSV row, in `runs/study_NNN/`:

1. Config harness only: render and validate the row's config, and write it
   as `studyNNN_config.yaml` (see "Dotted columns").
2. Copy every line of `cp_files.txt` (paths relative to the harness dir)
   into the study dir. The train script and any evaluator script must be
   listed.
3. Write the **continuation templates** `training_input.tmpl` and the
   submission template, with CSV keys substituted. `<epochIDX>`,
   `<INPUTFILE>`, and `<CHECKPOINT>` are left as is, and the CONTINUATION
   block is kept.
4. If evaluation is configured, write `evaluation_input.tmpl` and the
   evaluation submission template, with `<CHECKPOINT>`, `<INPUTFILE>`,
   `<STEM>`, and `<epochIDX>` left as is.
5. Write the first-launch files `studyNNN_START.input` and
   `studyNNN_START.<slurm|sh>`, with `epochIDX=0001` and
   `INPUTFILE=studyNNN_START.input`, and the CONTINUATION block dropped.
6. Submit (`cd study_NNN; sbatch|source studyNNN_START.<ext>`), or with
   `--dryrun` print `[DRY RUN] Would execute: ...` instead. Files are
   written either way.

## Continuation (`HarnessStudy.continuation_setup`)

At the end of each cycle, the trainer (rank 0, inside the study dir):

- writes `studyNNN_restart_training_epochMMMM.input` from the study's
  `training_input.tmpl`, replacing only `<CHECKPOINT>`;
- writes `studyNNN_restart_training_epochMMMM.<ext>` from the study's
  submission template, replacing `<INPUTFILE>` and `<epochIDX>`;
- submits it.

So every other `<KEY>` must already be filled in at study creation. The
literal `<epochIDX>` left in a restart `.input` file is fine for record
filenames, because the epoch functions replace it at run time.

## Evaluation (optional)

Enabled when the harness has both `evaluation_input.tmpl` and
`evaluation_<slurm|shell>.tmpl`. Only one of them is a `ValueError`. Also
pass `evaluate_after_training=True` to `HarnessTrainer`.

- Tokens: CSV keys, `<CHECKPOINT>`, `<INPUTFILE>`, `<STEM>` (the checkpoint
  file stem), and `<studyIDX>`. **Not** `<epochIDX>`.
- Rendered as `studyNNN_evaluation_<stem>.input` / `.<ext>`.
- The evaluator script (for example `eval_<harness>.py`) must be in
  `cp_files.txt`.
- Example: `applications/harnesses/ch_DDP_loderunner/` (`evaluation_input.tmpl`,
  `evaluation_slurm.tmpl`, `eval_LodeRunner.py`).
- Manual use: `yoke-evaluate-study --studyIDX N --checkpoint <path>
  [--dryrun]`.

## CLI flags

`yoke-start-study`: `--csv` (default `./hyperparameters.csv`), `--rundir`
(`./runs`), `--cpFile` (`./cp_files.txt`), `--submissionType`
(`slurm`|`shell`), `--dryrun`. Run it **from inside the harness directory**
(templates are read from `.`).

`yoke-evaluate-study`: `--studyIDX` (required), `--checkpoint` (required),
`--rundir`, `--csv`, `--cpFile`, `--submissionType`, `--dryrun`.
