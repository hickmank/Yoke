# Plan: Config-Driven Harnesses

Started 2026-12-16 on branch `config_driven_harness`. Status: **D1-D8 accepted
2026-12-16 (all as recommended); implementation approved 2026-12-17. Phases
1-6 done** (see §10 for progress and the small choices made while implementing). The
pre-work fixes in §8 are done. Supersedes the rough idea doc
`config_driven_harness_idea.md` (written 2026-11-10), deleted in Phase 6 after
`skills/README.md` was repointed here (it is in git history, commit
`39ebbd2`). Revised 2026-12-16 after a review against the agent skills (§9).

## 1. Goal

Let a Yoke training run be fully described by a **declarative config** (YAML, or the
same structure as JSON or a Python `dict`) that **names registered components and
gives their arguments**. One generic installed entry point, `yoke-train`, builds
and runs it through the existing `HarnessTrainer`.

### The steering motivation: agents should never have to write code

Two cases drive this:

1. **An agent using an MCP server** (Nomad + `nomad_yoke`) fine-tunes or trains a
   Yoke model. It has no Yoke checkout and no Yoke Python.
2. **An agent working inside Yoke** with a user to train on the user's data.

Today both have to write or wire Python:

- Writing a harness means a train script of about 370 lines, even with
  `HarnessTrainer` (`applications/harnesses/ch_ldrViT_lsc_cyl/
  train_ldrViT_2frame_lsc_cyl.py`).
- The MCP server can only offer a fine-tune by flag-mapping a spec onto one
  hand-written harness. This is the `ModelRecipe`/`DataKind`/`training_flags`/
  `fixed_args` layer in `nomad_yoke/src/nomad_yoke/finetune/config.py:27-120`.
  It also hardcodes architecture numbers that must match the checkpoint
  (`examples/finetune_demo/finetune.yml:50-60`). And it parses preflight text
  (`finetune/service.py:719-742`).

So the design target is not only "a config file for humans". It is a
**machine interface**. An agent must be able to do all of these as data, with no
code:

- **discover** what exists,
- **compose** a run,
- **validate** it and get structured, fixable errors,
- **preflight** it,
- **run** it,
- **record** exactly what ran.

### What this plan adds to the idea doc for that motivation

- **Discovery.** Registries are not only for compatibility checks; they are the
  discovery API. `yoke-config catalog --json` lists components, their parameters
  (type, default, doc), and their contracts.
- **Structured errors.** Instead of "clear config errors", validation returns
  structured errors (`path`, `code`, `message`, `hint`), all collected at once,
  from `yoke-config validate --json`. It is a separate, cheap step before any
  preflight.
- **Always-valid configs.** Not `<KEY>` templates: configs are always valid
  YAML/JSON, and variation comes from overlays (`extends:`, `--set a.b=c`, CSV
  columns named by dotted path). An agent edits data, not template text.
- **JSON-equivalent.** A config can be passed as a `dict` over MCP, and a JSON
  Schema is generated from the registry.
- **First-class fine-tuning.** `model.init.pretrained`, with
  `model.args: from_pretrained`, so nobody restates the checkpoint's
  architecture.
- **Inline data series.** Train/validation series can be inline lists;
  `yoke-train` writes the filelists.
- **Machine-readable preflight.** Preflight can also write a JSON report (the
  dict `HarnessTrainer.preflight` already returns).
- **Experiment vs execution.** Data, model, loss, and training are separate from
  device, workers, and submission. Operators own execution; agents own the
  experiment.
- **Provenance.** The resolved config and its hash go into the run dir and into
  checkpoint `extra_state`, as the funded workplan requires.
- **No code escape hatch in v1.** No import-by-path; bespoke train scripts stay
  the escape hatch. A config can only name registered components, which matters
  for a server running agent-supplied configs.

## 2. What stays the same

- `HarnessTrainer`, `TrainerHooks`, `HarnessStudy`, `yoke-start-study`,
  continuation via `HarnessStudy.continuation_setup`, `.pth` checkpoint format
  (`model_class`, `model_args`), `yoke-evaluate-study`.
- Existing train scripts keep working. Config-driven is an option, not a
  replacement. Bespoke scripts remain for things the config cannot express (§6).
- Registries list **components**, not per-harness subclasses. This is consistent
  with "a single generic `HarnessStudy`, no per-harness registry" (`AGENTS.md` §5).

## 3. Design

### 3.1 Config shape (v1)

The example below is the `ch_ldrViT_lsc_cyl` fine-tune that `nomad_yoke` runs
today.

```yaml
yoke_config: 1                       # schema version
description: Fine-tune the LSC LodeRunnerViT on Cylex only

data:
  train:
    mixture:                         # optional; a plain dataset is the common case
      - weight: 1.0
        dataset: CYL_2frame_canonical_DataSet
        args:
          npz_dir: /data/cx241203_sample/
          csv_filepath: /data/design_cx241203_MASTER.csv
          file_prefix_list: {series: [cx241203_id00001, cx241203_id00002]}
          max_timeIDX_offset: 1
          max_file_checks: 10
          half_image: true
          thermo_kinds: [density, energy, pressure]
  validation:
    like: train                      # same structure; override only what differs
    set: {"mixture.0.args.file_prefix_list": {series: [cx241203_id00004]}}

model:
  name: LodeRunnerViT
  args: from_pretrained              # or a full dict of constructor args
  init:
    pretrained: /models/lsc_prtrn_study002_modelState_epoch0006_ema.pth

loss:
  name: LpLoss
  args: {d: 2, p: 2, method: abs, eps: 1.0e-4, reduction: none}

training:
  epoch_fn: train_DDP_loderunner_multidataset_epoch
  epoch_args: {}
  optimizer: {name: AdamW, args: {lr: 1.0e-5, weight_decay: 0.01}}
  scheduler:
    name: CosineWithWarmupScheduler
    args: {anchor_lr: 1.0e-5, warmup_steps: 100, terminal_steps: 1000,
           num_cycles: 0.5, min_fraction: 0.5}
  ema: {max_decay: 0.9999, inv_gamma: 1.0, power: 0.6667, update_after_step: 1000}
  grad_clip: 1.0                     # null disables
  batch_size: 1
  epochs: {total: 10, cycle: 10}     # cycle defaults to total (no resubmission)
  batches: {train: 400, val: 50, train_per_val: 4}

execution:                           # operator/launcher-owned
  device_type: cpu
  num_workers: 0
```

Rules:

- **Names are the Python names** of the class or function (`LodeRunnerViT`,
  `CYL_2frame_canonical_DataSet`, `AdamW`). This adds no second vocabulary, and the
  names match checkpoint `model_class`, the docs, and the skills. *(Decision D3.)*
- `args` maps straight onto constructor keyword arguments. Optimizer and scheduler
  get `params`/`optimizer` injected. The registry converts YAML-unfriendly types
  (§3.3).
- **No expression language.** Derived values such as `attention_head_dim =
  embed_dim / heads`, or the LR scaling in the cylex scripts, are written as
  literals. Instead, registry **constraints** check consistency, for example
  `embed_dim % num_attention_heads == 0`. Agents then have no mini-language to
  learn.
- The run identity flags stay on the command line, as `HarnessStudy` passes them
  today: `--studyIDX`, `--continuation`, `--checkpoint`, `--submissionType`, and the
  record filenames, which default to today's `training_study<IDX>_epoch<E>.csv`
  pattern. `yoke-train` reads `@`-files (`fromfile_prefix_chars="@"`), so the
  `@<INPUTFILE>` launch convention and the `--submissionType` line that
  `HarnessStudy` appends both keep working.
- **`file_prefix_list: {series: [...]}`**: `yoke-train` writes
  `filelists/<split>_<n>.txt` in the run dir and passes that path. A plain string
  is still taken as a path.
- **`model.args: from_pretrained`** takes `model_args` from the checkpoint. This
  removes nomad's "architecture must match the checkpoint" fixed args. Explicit args
  plus a pretrained checkpoint are checked against each other, as
  `build_from_pretrained` already does (`src/yoke/utils/builders.py:231`).
- `model.init` reserves slots for the LoRA plan (`dev_plans/lora_finetuning.md`):
  `method: full | lora`, `trainable:`. v1 implements `pretrained` only.

### 3.2 Loading, overlays, resolution

`yoke.config.load(source, overrides=()) -> ResolvedConfig`. The source can be a
path (`.yaml`/`.yml`/`.json`) or a `dict`. Loading goes in this order:

1. **`extends: [base.yaml, ...]`** deep-merges in order. Dicts merge; lists and
   scalars replace.
2. **`--set dotted.path=value`** overrides apply, with values parsed as YAML
   scalars or flow collections.
3. **`like:` / `set:`** inside `data.validation` apply.
4. **Defaults** are filled from the registered signatures.
5. **Validation** runs (§3.4).

`yoke-config resolve` prints the fully resolved config. That printout is what
gets recorded (§3.6).

**Studies (sweeps).** The base `training_config.yaml` in a harness dir is valid
YAML. CSV columns whose names contain a `.` are config overrides. For example, the
column `model.args.embed_dim` gives the value for each study. `HarnessStudy`
writes `runs/study_###/study###_config.yaml` as the base plus that row's
overrides. Columns without a dot (`KNODES`, `NGPUS`, ...) still substitute
`<KEY>` into the submission template, as today. *(Decision D4.)*

Dotted-column rules (these go into the skills' `study_csv_and_templates.md`):

- A dotted column naming a path that the config does not have is an **error**
  at study creation, not a silently unused value, as an unknown `<KEY>` is today.
- Cell values are parsed as YAML scalars (`1e-05`, `true`, `abc`). Lists need a
  quoted flow list (`"[density, energy]"`). An empty cell (`NaN`) is an error.
- Submission-template keys (`KNODES`, `NGPUS`, `allocation`) never have dots.

The `training_input.tmpl` of a config harness shrinks to:

```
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

So `continuation_setup` works unchanged.

### 3.3 Registries (`src/yoke/config/registry.py`)

The registry is **one explicit table module**, not decorators. Agents and
reviewers can read it in one place, and it does not need every dataset module
imported to be complete. Each entry holds a lazy `"module:Name"` target plus
metadata:

- **Datasets**: the batch contract the dataset returns, a short description,
  argument adapters, and constraints. For example, varchan contract datasets
  require `training.batch_size == 1`, and the model's `default_vars` must equal
  the dataset's channel vocabulary.
- **Models**: forward-call family (`loderunner(x, in_vars, out_vars, lead_times)`,
  `single(x)`, `hybrid(y, h1, h2)`, ...), adapters, and constraints
  (`num_input_frames` must match the 2-frame contracts).
- **Losses**: output shape for each `reduction` (`elementwise`, `(B,C)`, `(B,1)`,
  `scalar`), and whether it wraps another loss.
- **Epoch functions**: the contract each one consumes, and the loss shape and
  model family it expects. This covers the `dataset` sub-tags of
  `train_DDP_loderunner_epoch` (`pli`, `pli_2frame`, `pli_2frame_lp`, `cylex`,
  `flyerplate`; `src/yoke/utils/training/epoch/loderunner.py:60`). Only
  DDP-signature epoch functions are registered, because the others cannot run
  under `HarnessTrainer`.
- **Optimizers** (`AdamW`, more on demand) and **schedulers** (the three in
  `src/yoke/lr_schedulers.py`).
- **Named constants** usable as values, for example
  `default_vars: {const: CANONICAL_FIELDS}` (`src/yoke/datasets/pagosa_fields.py`).

**Adapters** convert YAML-unfriendly arguments:

- list to `np.ndarray` (for `hydro_fields`, `in_vars`);
- list to tuple, and nested lists of tuples (`window_sizes`);
- activation and norm names to classes (`act_layer: GELU` becomes `nn.GELU`);
- nested component specs (wrapper losses, `noise_schedule`).

v1 implements only what the migrated harnesses need, plus the trivial ones. The
rest are listed as follow-ups.

**Contracts** come from the existing table in `skills/shared/batch_contracts.md`.
A registry **contract ID is exactly the table's contract name** (for example
`loderunner 2-frame varchan`). The table lists datasteps, and the registry lists
epoch functions, so the agreement test maps each epoch function (and each
`DATASTEP_FN` tag) to its datasteps. The table keeps its
`<!-- contracts:begin -->` markers and three-column layout, which
`tests/skills/test_skill_files.py` parses. Later the table is generated from the
registry (Phase 6).

Further registry details:

- **Model call families are a fixed, enumerated list**, taken from the forward
  signatures in `skills/yoke-model/reference/model_catalog.md`. A new model
  either fits one of them, or its skill adds a family, and the epoch-function
  entries that can call it.
- **Epoch-function entries** also declare:
  - the keyword arguments the trainer supplies itself, which `epoch_args` may
    not set (`training_data`, `model`, `loss_fn`, `rank`, ...; injected
    `ema_model` and `global_step`);
  - whether the function supports `training.ema` and `training.grad_clip`, so
    `ema:` with a function that ignores it is rejected.
- **Constraints** are pure-Python checks on resolved arguments. They do no torch
  work. They may call existing pure helpers, such as
  `yoke.helpers.training_design.validate_patch_and_window`, which uses only
  NumPy and SciPy.
- **Adding a component means editing `registry.py` by hand**, in the same change
  as the component and its tests. The skill that creates the component does this
  (Phase 6).
- **Completeness test.** Every public `Dataset` class in `src/yoke/datasets/`, the
  model and loss classes in the catalogs, every DDP-signature epoch function, and
  every `DATASTEP_FN` tag is either registered, or listed in an explicit
  `UNREGISTERED` table with a one-line reason. New components then cannot be
  silently missing. This is the same idea as `test_all_public_datasteps_listed`.

### 3.4 Validation (no torch work, no data reads by default)

`yoke.config.validate(cfg) -> list[ConfigError]` collects **all** problems. Each
`ConfigError` has these fields:

- `path`, for example `model.args.embed_dim`;
- `code`: `unknown_name`, `missing`, `type`, `unknown_arg`, `incompatible`,
  `constraint`, or `path_not_found`;
- `message`;
- `hint`, with did-you-mean suggestions and the allowed values.

The checks are:

1. **Structure**: known sections and keys, and the schema version.
2. **Names** exist in the registry.
3. **Arguments** are checked against `inspect.signature` and the type hints:
   unknown or missing args, basic types (int, float, bool, str, `list[T]`, tuple,
   `Literal`, optional).
4. **Compatibility**: dataset contract to epoch function, loss shape to epoch
   function, model family to epoch function, and mixture members sharing one
   contract.
5. **Constraints** registered per component.
6. Optional `--check-paths`: data paths, the pretrained checkpoint, and that the
   filelist series exist. Pretrained `model_args` are read with `mmap=True`.
   The checks are **bounded**, following the shared-file-system rule in
   `skills/yoke-launch-study/reference/launch_checks.md` (check 3): they read
   filelists, check data files for only the first 3 entries of each, and never
   scan a directory.
7. `epochs.cycle < epochs.total` needs a `training_input.tmpl` in the run dir.
   Otherwise there is nothing to resubmit from.

The validator is hand-written on the standard library. *(Decision D2: no
pydantic.)* `yoke-config schema --json` emits a JSON Schema generated from the
registry. Nomad's host, which cannot import Yoke, can serve that schema as data.

### 3.5 Entry points

- **`yoke-train --config cfg.yaml [--set k=v ...] [--studyIDX N]
  [--continuation --checkpoint P] [--submissionType slurm|shell]
  [--preflight [--preflight-report out.json]]`**. It validates (and stops on
  errors), builds the `HarnessTrainer` kwargs from the config (`yoke.config.build`),
  and runs.
- **`yoke-config`** subcommands. All of them support `--json` for agents:
  - `catalog [--kind datasets|models|...] [--name X]`: components with
    parameters, defaults, docstring summaries, contracts, and compatible
    partners.
  - `schema`: the JSON Schema.
  - `validate cfg [--set ...] [--check-paths]`: exits nonzero on errors.
  - `resolve cfg [--set ...]`: prints the resolved config.
  - `inspect-model cfg [--set ...]`: builds only the model, on the CPU with no
    data, and reports the class, the resolved `model_args` (including
    `from_pretrained`), and the parameter count. This replaces the skills'
    "build from `make_model_args` and count parameters" steps
    (`yoke-model` sizing, `yoke-new-harness` step 9.6, `launch_checks.md`
    check 4.1). It is the only `yoke-config` command that does torch work.

  `yoke-config` **never writes files**. It prints to stdout only. The skills'
  read-only rules therefore allow it everywhere, including `yoke-run-doctor`.
- **`yoke-train` without `--preflight` is training.** The skills keep their rule
  that agents never train: they may run `yoke-train ... --preflight` only.
  `--preflight` writes nothing into the run directory. Inline-series filelists
  go to a temporary directory, no provenance is written, and the only output
  file is an explicitly requested `--preflight-report`. The text preflight
  report stays as it is, because `launch_checks.md` check 4 reads its
  `batch:`, `parameters:`, `losses:`, and `Preflight passed.` lines.
- **Python API** (`yoke.config`): `load`, `validate`, `resolve`, `build`,
  `catalog`, `json_schema`. In-process agents and Nomad's training-side
  subprocess can use these directly.

### 3.6 Provenance

`yoke-train` writes these into the run dir:

- `resolved_config.yaml`;
- `resolved_config.sha256`;
- the `yoke` version and git commit, when available.

It also adds `{"yoke_config": <resolved dict>, "yoke_config_sha256": ...}` to the
checkpoint `extra_state`, through `save_model_and_optimizer`'s existing
`extra_state` argument (`src/yoke/utils/checkpointing.py:232`). `model_class` and
`model_args` are saved exactly as today, so evaluation tools keep working.

### 3.7 Package layout

```
src/yoke/config/
  __init__.py      # public API
  loader.py        # load, extends, --set, like/set, defaults
  registry.py      # the component table, adapters, constraints, contracts
  validate.py      # ConfigError, validate, json_schema
  build.py         # resolved config -> HarnessTrainer kwargs + args Namespace
src/yoke/cli/train.py       # yoke-train
src/yoke/cli/config.py      # yoke-config
```

`pyproject.toml` gains the two `[project.scripts]` entries and declares the
dependency `pyyaml`. *(Decision D1.)* PyYAML 6.0.3 is already importable in
`.venv`, but it is not declared.

### 3.8 Launching a config harness, and what the study directory holds

- **Launch line.** Submission templates for config harnesses run
  `python -u -m yoke.cli.train @<INPUTFILE>` (GPU: `srun python -u -m
  yoke.cli.train @<INPUTFILE>`). They do not use the console script. This uses
  the interpreter the template's activation line selects, keeps `-u`
  (unbuffered logs), and does not depend on `PATH` under `srun`. *(Decision D7;
  `yoke-train` remains for interactive use.)*
- **No `train_script` for config harnesses.** There is no `<train_script>` token
  and no `train_script` CSV column. `cp_files.txt` must still exist
  (`HarnessStudy.copy_files` opens it), but it may be empty or list only
  harness-local files such as the README.
- **Study directory additions.**
  - `study###_config.yaml`: written at study creation (base plus that row's
    dotted columns).
  - `resolved_config.yaml` and `resolved_config.sha256`: written by the first
    training cycle. Each continuation cycle re-resolves the config and **stops
    with a clear error if the hash differs**. That catches a config edited in the
    middle of a chain, and `yoke-run-doctor` can name it as a failure signature.
  - `filelists/`, for inline series. Every DDP rank writes the same bytes, so
    writes are atomic (temporary file, then rename), with no rank-0
    coordination.

  All of these go into `skills/yoke-run-doctor/reference/run_layout.md`.
- **Validation at study creation.** `HarnessStudy` validates each rendered
  `study###_config.yaml` without path checks, so
  `yoke-start-study --dryrun` (`yoke-new-harness` step 9,
  `launch_checks.md` check 2) catches bad dotted columns and config errors.
  `yoke-train` validates again at job start and writes structured errors to
  stderr, which `yoke-run-doctor` reads from the `.err` file.

## 4. Steps, in order

Each phase ends with `pytest -Werror` and `ruff check` / `ruff format --check`
clean, run in `yoke/.venv/bin/python`.

**Phase 1: loader and validator skeleton.** No behaviour change.

1. Add `yoke.config.loader`: YAML, JSON, and dict loading, `extends`, `--set`
   parsing, `like`/`set`.
2. Add `yoke.config.validate`: `ConfigError`, structure checks, and signature-based
   argument checks.
3. Tests: `tests/config/test_loader.py` and `tests/config/test_validate.py`. Cover
   merge semantics, override parsing, and every error code with its hint text.

**Phase 2: registry, contracts, catalog.**

4. Add `registry.py` with entries for every component the two target harnesses use
   (§5), plus the other DDP epoch functions and their contracts. Add adapters and
   constraints.
5. Add compatibility checks, `catalog()`, and `json_schema()`.
6. Tests:
   - every registry target imports;
   - signature introspection works for every entry;
   - registry contracts agree with the `batch_contracts.md` table;
   - deliberately mismatched configs produce the expected `incompatible` and
     `constraint` errors.

**Phase 3: build and `yoke-train`.**

7. Add `build.py`. It maps the config onto `HarnessTrainer` arguments:
   - a model builder that reuses `build_from_checkpoint` or
     `build_from_pretrained`, with `from_pretrained` args;
   - dataset and mixture builders, with `{series: [...]}` filelist writing;
   - optimizer, scheduler, and loss builders;
   - `epoch_kwargs`;
   - EMA via `make_ema_hooks`;
   - a `grad_clip`, `device_type`, and `args` Namespace carrying the attributes
     `HarnessTrainer` reads.
8. Add `yoke-train` with `--preflight-report`, and provenance writing.
9. Add `yoke-config` (catalog, schema, validate, resolve).
10. Tests: `tests/cli/test_train.py` and `tests/config/test_build.py`. These use a
    tiny `TabularCSV_DataSet` + `SwiGLU_mlp` config on a temporary CSV, CPU mode.
    They cover a preflight, a one-epoch run, a continuation from its checkpoint,
    the JSON report, and `extra_state` provenance.

**Phase 4: `HarnessStudy` integration.**

11. Extend `HarnessStudy`: when a harness dir has `training_config.yaml`, write
    `study###_config.yaml` as the base plus the dotted-column overrides from the
    CSV row, and validate it (§3.8). Everything else is unchanged.
12. Tests in `tests/harnesses/`:
    - rendering and dryrun;
    - that continuation files still render;
    - that an unknown dotted column and an empty cell are errors;
    - the config-hash check on continuation.

**Phase 5: convert two harnesses side by side.** The originals stay unchanged.
`HarnessStudy` reads fixed file names (`training_input.tmpl`, the submission
template), so a config variant cannot share a directory with the script
version. Each conversion is a **new sibling directory**. *(Decision D8.)*

13. `ch_ldrViT_lsc_cyl_cfg/`: `training_config.yaml`, the short
    `training_input.tmpl`, a `training_slurm.tmpl` using the §3.8 launch line,
    CSVs, `cp_files.txt`, and a README. This is the MCP-served model, and it
    exercises mixture, pretrained, EMA, `LpLoss`, varchan, and CPU mode. The
    original `ch_ldrViT_lsc_cyl/` stays, because nomad_yoke's `finetune.yml`
    points at it.
14. `ro_tpbf_mlp_cfg/`: tabular user data, `TabularCSV_DataSet`, `SwiGLU_mlp`,
    `VectorLpLoss`, array epoch, CPU. This is the closest existing case to "train
    on the user's own CSV". *(Decision D5.)* The table stays where it
    is: Yoke should not house a data directory. `cp_files.txt` copies
    `../ro_tpbf_mlp/tpbf_training_set_261105.csv` into each study directory, as
    the original harness does, and the config names it `./tpbf_training_set_261105.csv`
    (relative to the study directory, where `yoke-train` runs). Decided
    2026-12-17.
15. Equivalence checks, old script against config, on the same inputs:
    - identical `model_args` and parameter count;
    - optimizer hyperparameters;
    - scheduler LR sequence over N steps;
    - with seeds fixed, an identical first-batch preflight loss.

    Record the results in this plan.

**Phase 6: skills and docs.** This phase lands after Phases 1-5. The skills test
fails on any code span naming a repo path that does not exist yet
(`test_repo_paths_exist`), and on any `yoke.` name that does not import.

The principle for every skill: the **config route comes first**, and the script
route stays as the documented fallback (§6). Each card carries a **config
fragment**, so `yoke-new-harness` assembles `training_config.yaml` from the cards
instead of writing Python.

16. `skills/shared/cards.md`:
    - Dataset, Model, Loss, and Step cards each gain a `registry:` field (the
      registered name, or "needs entry") and a `config:` field holding the YAML
      fragment (`data.train`, `model`, `loss`, `training.epoch_fn` plus
      `epoch_args`).
    - Model `model args`, Loss `loss_builder`, and Step `loss builder` and
      `epoch_kwargs` keep their script-route meaning, marked as such.
    - The Slurm card's CSV keys drop `train_script` for config harnesses.
17. `skills/yoke-train-my-data`:
    - The stage table marks components as `registered: <name>`.
    - Step 2 asks "can registered components express this?" using
      `yoke-config catalog`.
    - The device mode is recorded as `execution.device_type`.
18. The component skills each gain a "register it" step and a matching check
    (`yoke-config catalog --name X`, plus `yoke-config validate` on a minimal
    config). Their hand-off now goes to the config route.
    - `yoke-new-dataset`:
      - constructor arguments must be YAML-friendly (scalars, strings, lists,
        tuples, paths), or come with an adapter;
      - the filelist argument accepts `{series: [...]}`;
      - `{mixture: ...}` is documented next to `MixedDataSet`;
      - constraints (such as `batch_size == 1`) go into the registry.
    - `yoke-model`:
      - `model.args` YAML, with sweeps as dotted columns;
      - `from_pretrained` for a same-architecture start, and a script for
        surgery;
      - the model's call family;
      - `{const: CANONICAL_FIELDS}`;
      - sizing via `yoke-config inspect-model`;
      - catalog entries marked "config-ready" or "script only in v1".
    - `yoke-new-loss`:
      - a `loss:` block;
      - the output shape for each reduction, declared in the registry;
      - wrapper losses with tensor or callable arguments (masks, crops) marked
        "script only in v1".
    - `yoke-new-training-step`:
      - a new `DATASTEP_FN` tag or epoch function becomes three edits:
        `DATASTEP_FN`, `registry.py`, and the `batch_contracts.md` table, with a
        `NEW` contract named the same in both places;
      - EMA and grad-clip support is declared in the registry.
19. `skills/yoke-new-harness`, `harness_checklist.md`, and
    `study_csv_and_templates.md`:
    - The config route is the default.
    - Step 9 becomes:
      - `yoke-start-study --dryrun`, which now also validates;
      - `yoke-config validate study001_config.yaml --json`;
      - `yoke-config inspect-model`;
      - a preflight via `python -m yoke.cli.train @study001_START.input
        --preflight --set <data paths>=<sample paths>`.
    - The dotted-column rules (§3.2) are added.
    - The script-route text stays as the fallback.
20. `skills/yoke-slurm-template` (skeleton and SKILL.md):
    - a config-harness variant of the launch line (§3.8);
    - required tokens without `<train_script>`;
    - a wall-time check against `training.epochs.cycle`;
    - the CPU check reads `execution.device_type`.
21. `skills/yoke-launch-study` and `launch_checks.md`:
    - check 1 adds `python -c "import yoke.config"`;
    - check 3 becomes `yoke-config validate --check-paths`;
    - check 4 uses the §3.8 preflight command and `inspect-model`;
    - the failure table gains rows for the `ConfigError` codes.
22. `skills/yoke-run-doctor` (`run_layout.md`, `failure_signatures.md`):
    - the new study-directory files (§3.8);
    - "config validation failed at job start";
    - "config hash changed mid-chain".
23. `skills/yoke-finetune-mcp`: no change until the server-side follow-up
    (the server's spec is unchanged).
24. `skills/README.md`:
    - repoint the idea-doc link to this plan, and only then delete the idea doc;
    - add the config route to the flow diagram.
25. `batch_contracts.md`: generate the contract table from the registry, or keep
    it hand-written with the agreement test (§3.3).
26. `tests/skills/test_skill_files.py`:
    - add a test that the model and loss names in `model_catalog.md` and
      `loss_catalog.md` are registry keys or `UNREGISTERED` entries;
    - update the stale "Yoke does not declare PyYAML" docstring
      (`tests/skills/test_skill_files.py:104`).
27. Add `docs/source/config_driven_harness.rst` and an `AGENTS.md` §5b, and
    mention `yoke-config` in `AGENTS.md` §6a. This is the minimal, established
    exception for docs.

**Server-side follow-up (outside Yoke).** Moving nomad_yoke's fine-tune tools
onto this config interface (a base config, an agent overlay, `yoke-config
validate --json`, `yoke-train --preflight-report`) is planned separately, in
the Yoke_With_Nomad workspace rather than in this repo (moved there
2026-12-17). The Yoke-side interfaces above were shaped for it.

## 5. Verification

- Unit and CLI tests above, with `pytest -Werror`. Then `ruff check` and
  `ruff format --check --diff`.
- `yoke-config validate` on both converted configs. Also on a set of deliberately
  broken configs, checking the error JSON. This is the agent-facing contract.
- Equivalence (step 15):
  - `ro_tpbf_mlp` runs fully on CPU with its in-repo table CSV.
  - `ch_ldrViT_lsc_cyl` preflight uses `cx241203_sample/` and the workspace
    `lsc_prtrn_study002_..._ema.pth`, loaded with mmap. That is about a 45 s CPU
    preflight, which I will run **only after your go-ahead**.
- Not verifiable here: SLURM/GPU multi-rank runs and HPC continuation chains. I
  will flag those for an HPC smoke test by you.

## 6. Out of scope for v1, with the reason

- **Bespoke logic** stays in scripts:
  - `ch_lsc_policy`: lambda blocks, per-block LR groups;
  - `se_DDP_loderunner_finetune_cylex`: shape-filtered partial load, epoch-phased
    freeze;
  - `ch_DDP_diffLDR`: device tensors built inside a wrapped epoch function;
  - `ch_lsc_inverse`: a deliberate reload-LR mismatch.

  Some of these could become config features later (freeze/trainable prefixes,
  LoRA).
- **Non-trainer harnesses** stay as they are: Lightning, `mnist_*`,
  `moving_mnist`, and the legacy flyerplate.
- Config-driven **evaluation** jobs (`evaluation_input.tmpl` stays) are a
  follow-up.
- **Data no registered dataset can read** still needs code. A configurable
  field-mapping NPZ dataset is a strong follow-up candidate for the "user's own
  data" case.
- Converting the remaining harnesses. Decide after Phase 5.
- **Adapters beyond the two migrated harnesses**:
  - loss wrappers with tensor or callable arguments (`MaskedLossMultiplicative`,
    `CroppedLoss2D`);
  - dataset transforms (`ResizePadCrop`);
  - `noise_schedule` objects;
  - act/norm classes for models not yet converted.

  The skills mark these components "script only in v1".
- **Execution settings that stay in the submission template**: threads
  (`OMP_NUM_THREADS`), node and GPU counts. `yoke-config validate` does not check
  the SLURM template against `execution:`. The trainer's existing
  `SLURM_NTASKS` check in CPU mode still catches a mismatch.

## 7. Decisions (accepted 2026-12-16, all as recommended)

- **D1. Declare `pyyaml` as a Yoke dependency?** This is a new declared
  dependency. It is already installed in `.venv`. *Recommend yes.* (TOML would
  avoid it, but YAML is what was discussed, and JSON is accepted either way.)
- **D2. Validator without pydantic?** pydantic is not installed in `.venv`, and
  adding it would be another dependency. *Recommend a hand-written validator plus
  a generated JSON Schema.* Nomad already has pydantic on its side if it needs it.
- **D3. Registry names = Python class/function names** (no short aliases).
  *Recommend yes.*
- **D4. Sweeps via dotted-path CSV columns over a valid base YAML**, instead of
  `<KEY>` placeholders inside the YAML. *Recommend dotted columns.* Configs then
  always stay parseable and validatable. `<KEY>` remains for the submission
  template.
- **D5. Second conversion target: `ro_tpbf_mlp`** (tabular, CPU, a different model
  family) rather than `se_DDP_loderunner`. *Recommend `ro_tpbf_mlp`.*
- **D6. No import-by-dotted-path escape hatch in v1**, for safety when a server
  runs agent-supplied configs. *Recommend no.*

Added by the skills review (2026-12-16), both accepted:

- **D7 (accepted 2026-12-16). Launch line for config harnesses**:
  `python -u -m yoke.cli.train @<INPUTFILE>` in the SLURM template, not the
  `yoke-train` console script (§3.8). The `yoke-start-study` and `sbatch`
  workflow, and harness directories holding `runs/study_###/`, are unchanged.
  *Recommend `python -u -m`.*
- **D8 (accepted 2026-12-16). Side-by-side conversions as sibling directories**
  (`ch_ldrViT_lsc_cyl_cfg/`, `ro_tpbf_mlp_cfg/`), because `HarnessStudy` reads
  fixed template names. *Recommend siblings with a `_cfg` suffix.*

## 8. Pre-work (before Phase 1)

Fixes for problems found while planning, done first at the user's request.
**Done 2026-12-16** (EMA uses a separate `--no_ema` flag, per the user; the
missing trailing comma in `DATASTEP_FN["flyerplate"]` was fixed too):

1. `skills/shared/batch_contracts.md` omits the `flyerplate` key of `DATASTEP_FN`.
2. `SequentialDataSet` returns `(img_seq, Dt, channel_map)`, a tuple no datastep
   consumes; the contracts doc does not say so.
3. `--use_ema` is `store_true` with `default=True` in five `ch_ldrViT*` scripts, so
   EMA cannot be turned off.

## 9. Review against the agent skills (2026-12-16)

The plan was checked against every skill in `skills/`, `shared/cards.md`, and
`tests/skills/test_skill_files.py`. These gaps were found and fixed above:

- **Plan bugs.**
  - The config `training_input.tmpl` lacked `--studyIDX`, which
    `HarnessTrainer` needs for checkpoint names (§3.2).
  - Side-by-side conversions could not share a directory (§4 Phase 5, D8).
  - Deleting the idea doc would break `skills/README.md:47` (header).
- **Launch path.** The skills, the SLURM skeleton
  (`skills/yoke-slurm-template/reference/slurm_template_skeleton.md:85,155`),
  and the failure signatures all assume `python -u <train_script> @<INPUTFILE>`
  and a `train_script` column. The plan now defines the config-harness launch
  line, `@`-file support, and `cp_files.txt` handling (§3.8, D7).
- **Agent read-only rules.** Preflight must not write into run directories;
  `yoke-config` never writes; agents still never train (§3.5).
- **Verification steps the skills rely on.**
  - Parameter counts without data: added `inspect-model`.
  - Bounded path checks.
  - The text preflight report is unchanged.
  - Dryrun now catches config errors (§3.4, §3.5, §3.8).
- **Registry upkeep.** How a new component is registered, by which skill, and
  how a missing entry is caught (completeness test). Contract IDs equal the
  table names. Epoch-function metadata covers trainer-supplied kwargs and
  EMA/grad-clip support (§3.3).
- **Skill coverage.** Phase 6 originally named two skills. It now lists every
  affected skill and reference file, plus card config fragments (§4 Phase 6).

## 10. Implementation log

### Phase 1 (done 2026-12-17)

Files: `src/yoke/config/{__init__,errors,loader,validate}.py`,
`tests/config/{__init__,conftest,test_loader,test_validate}.py`, and `pyyaml` in
`pyproject.toml` (D1, needed by the loader). Results: 96 new tests, full suite
1029 passed with `-Werror`; `ruff check` and `ruff format --check` are clean on
`src` and `tests`.

Small choices made while implementing (none changes the design):

- `ConfigError` and `ConfigLoadError` live in a small `errors.py`, not
  `validate.py`. The loader raises errors too, and this avoids an import cycle.
- Two error codes were added to the §3.4 list: `parse` (unreadable file, bad
  YAML/JSON, malformed `--set`) and `unknown_key` (a config key the schema does
  not define, as opposed to `unknown_arg`, a component argument).
- `load()` does steps 1-3 of §3.2 and raises `ConfigLoadError`; `validate()` is
  a separate call that returns the error list. Filling defaults (step 4) needs
  the registry and lands in Phase 2.
- YAML floats: PyYAML reads `1e-5` (no dot) as a **string** (YAML 1.1). The
  loader uses a `SafeLoader` subclass that reads it as a float, for files,
  `--set` values, and (Phase 4) CSV cells.
- A mixture spec may also set `length` (the `MixedDataSet` argument):
  `{mixture: [...], length: N}`. Mixture weights must be positive, matching
  `MixedDataSet`; drop a member instead of giving it weight 0.
- `model.init.method` accepts only `full` in v1, and `model.init.trainable` is
  rejected as reserved.
- Directive values (`{series: [...]}`, `{const: NAME}`) are recognized but
  skipped by argument type checks; the registry expands them in Phase 2.

### Phase 2 (done 2026-12-17)

Files: new `src/yoke/config/{registry,catalog}.py`; `loader.py` gains
`resolve()`; `validate.py` gains the registry checks and `json_schema()`; new
`tests/config/{test_registry,test_compatibility,test_catalog}.py`. The Phase 1
test fixture now uses real component names. Results: 144 new tests, full suite
1173 passed with `-Werror`; `ruff check` and `ruff format --check` clean on
`src` and `tests`.

Registered in v1:

- datasets: `TabularCSV_DataSet`, `CYL_2frame_canonical_DataSet`,
  `LSC_2frame_canonical_DataSet`, `LSC_rho2rho_temporal_DataSet`, and
  `LSC_rho2rho_temporal_2frame_DataSet` (the last two via a list-to-array
  adapter for `hydro_fields`);
- models: `LodeRunnerViT`, `SwiGLU_mlp`;
- losses: `LpLoss`, `VectorLpLoss`, `MSELoss`;
- epoch functions: `train_DDP_array_epoch`, `train_DDP_loderunner_epoch` (five
  variants, one per `DATASTEP_FN` tag), `train_DDP_loderunner_multidataset_epoch`,
  `train_lsc_reward_epoch`, and `train_lsc_policy_epoch`;
- optimizer `AdamW`, and the three schedulers;
- constants `CANONICAL_FIELDS`, `THERMO_KINDS`, `KINEMATIC_FIELDS`.

Everything else public is in `UNREGISTERED` with a reason, and the completeness
test covers datasets, losses, schedulers, and DDP-signature epoch functions.

Small choices made while implementing:

- **Epoch-function variants.** `train_DDP_loderunner_epoch` consumes a
  different contract (and loss shape) per `epoch_args.dataset` tag, so an epoch
  entry holds variants keyed by a *selector* argument. The `pli*` variants
  require `epoch_args.channel_map`.
- `catalog()` lives in its own small `catalog.py` (a read-only view of the
  registry), not in `registry.py`.
- `resolve()` (load step 4) is a separate call. `validate()` checks names and
  args on the config as written (so errors point at what the user wrote), then
  runs compatibility and constraints on a resolved copy (so they see defaults,
  for example `num_input_frames` defaulting to 1).
- Compatibility checks are skipped while any component name is unknown, to
  avoid a cascade of follow-on errors.
- Directives (`{const: ...}`, `{series: ...}`) stay in the resolved config, so
  the recorded config reads as written; the build expands them (Phase 3).
- Defaults YAML cannot hold (tensors, callables) are left out of the resolved
  config; the component's own default applies. `AdamW` hides `foreach`,
  `capturable`, `differentiable`, and `fused`; `MSELoss` hides its deprecated
  `size_average`/`reduce`.
- `torch.nn.MSELoss` defaults to `reduction: mean` (a scalar). Every registered
  epoch function rejects that, and the error hint says `Use reduction: none.`
- `--check-paths` (§3.4 item 6) moves to Phase 3, together with the
  `yoke-config validate` command that exposes it.
- The model-catalog completeness check stays in Phase 6 (item 26), as planned.

### Phase 3 (done 2026-12-17)

Files:

- new `src/yoke/config/build.py`, `src/yoke/cli/train.py` (`yoke-train`), and
  `src/yoke/cli/config.py` (`yoke-config`);
- `validate.py` gains `check_paths` and the checkpoint helpers; `registry.py`
  gains dataset path metadata;
- `pyproject.toml` gains the two console scripts;
- new tests `tests/config/{synthetic,test_build}.py` and
  `tests/cli/{test_train,test_config}.py`.

Results: 41 new tests, and the full suite passed (1214) with `-Werror`.
`ruff check` (also with `--preview`) and `ruff format --check` are clean on
`src` and `tests`. Coverage of `yoke.config` and the two CLIs is 98%.

All test data is synthetic (decided 2026-12-17):

- a seeded random table written to `tmp_path`;
- empty files with NPZ names, for the path checks;
- minimal checkpoints holding only `model_class` and `model_args`.

The CLI tests run real CPU training: a full run, and a two-cycle continuation
chain launched from the rendered restart `@`-file, with `os.system` replaced so
that nothing is submitted.

Small choices made while implementing:

- **Path checks run at job start.** `yoke-train` validates with
  `check_paths=True` (bounded, as in §3.4), so missing data stops a job before
  any torch setup. `yoke-config validate` checks paths only with
  `--check-paths`.
- **Frame-file probes.** All registered NPZ datasets name frames
  `<prefix>_pvi_idx<NNNNN>.npz`. A prefix passes if any of indices 0-9 exists,
  because subsampled data need not have index 0. At most 3 prefixes per filelist
  and 10 probes each are checked, and no directory is ever listed.
- **New constraint.** The `LSC_rho2rho_*` datasets join `LSC_NPZ_DIR` and file
  names as strings, so the registry now requires a trailing `/`.
- **Explicit `model.args` plus a pretrained checkpoint** are compared with
  missing keys filled from signature defaults, because script-written
  checkpoints hold only the keys the script set. The checkpoint's args are then
  used, so the saved `model_args` stay as trained.
- **On continuation, model args come from the continuation checkpoint.** Every
  checkpoint in a chain then records the same architecture.
- **Provenance:**
  - the yoke version and git commit are comment lines at the top of
    `resolved_config.yaml` (no extra file);
  - the hash is checked only on `--continuation`, and a fresh start overwrites
    it;
  - checkpoint `extra_state` gains `yoke_config` and `yoke_config_sha256`.
- **Record filenames** default to `./training_study<IDX>_epoch<epochIDX>.csv`
  with a literal `<epochIDX>`. The epoch function fills it in, so each epoch gets
  its own file, including in the first cycle. Script harnesses render `0001` at
  first launch instead.
- **Exit codes and error output:**
  - `yoke-train` exits 2 on config errors. It prints one line per error and
    then `YOKE_CONFIG_ERRORS <json>` on stderr.
  - `yoke-config` exits 1 on config errors.
  - A failed preflight still writes `{"passed": false, "error": ...}` to
    `--preflight-report`, then re-raises.
- **Console scripts are not yet installed.** The new entry points appear in
  `.venv/bin` only after reinstalling the editable package
  (`flit install --symlink`), which was not done. `python -m yoke.cli.train` and
  `python -m yoke.cli.config` work now.

Not verified here: CUDA and multi-rank runs, real SLURM submission, and building
the real 2-frame datasets or a full-size `LodeRunnerViT` from a config. The
build tests check the trainer arguments for those; Phase 5's preflight
exercises them.

### Phase 4 (done 2026-12-17)

Files:

- `src/yoke/harnesses/base.py`: `HarnessStudy` gains `config_enabled`,
  `study_config`, `check_study_configs`, `generate_study_config`, and
  `StudyConfigError`, and `run_study` writes the study config;
- `src/yoke/cli/start_study.py`: checks every row first;
- new `tests/harnesses/test_config_harness.py`.

Results: 15 new tests, and the full suite passed (1229) with `-Werror`. `ruff
check` and `ruff format --check` are clean on `src` and `tests`.

The integration tests run `yoke-start-study --dryrun` on a synthetic harness,
then `yoke-train` from the rendered `study001_START.input`, then the rendered
restart `@`-file. They also check that a config edited mid-chain is refused.

Small choices made while implementing:

- **Dotted-column paths are checked against the base config with defaults
  filled**, not as written. That rejects typos but lets a study sweep any real
  argument (for example `model.args.dropout`) without restating it in the base.
- **Dotted cells are read as raw text** in a second `pandas` read
  (`dtype=str`, `keep_default_na=False`), then parsed as YAML like `--set`
  values. So `null` is an explicit null, an empty cell is an error, and quoted
  lists work. This applies only to config harnesses. None of the 26 existing
  harness CSVs has a dotted column name.
- **Validate everything before creating anything.**
  - `yoke-start-study` renders and validates every row before creating any
    study directory. If any row fails, it prints all failures and exits 1, and
    nothing is created or submitted.
  - `run_study` also validates before making the study directory.
- **What `study###_config.yaml` holds.** It is the loaded config: `extends`
  merged, `like` expanded, dotted overrides applied, defaults not yet filled.
  `yoke-train` fills the defaults and records the result as
  `resolved_config.yaml`.
- **Dotted values stay in the template substitution dict**, so `<KEY>`-style
  use of them in a submission template (such as a job name) still works.
- **Regression found and fixed.** `yoke-evaluate-study` calls
  `load_hyperparameters` on an instance made with `__new__`, so the new check
  reads `config_enabled` with a `False` default.
- Relative paths inside a config resolve against the **study** directory
  (`runs/study_###/`), where `yoke-train` runs. The Phase 5 harness configs use
  absolute or study-relative paths accordingly.

### Phase 5 (done 2026-12-17)

New sibling harnesses (the originals are unchanged):

- `applications/harnesses/ro_tpbf_mlp_cfg/`:
  - `training_config.yaml`, the short `training_input.tmpl`, and
    `training_slurm.tmpl` (the original with only the launch line changed);
  - `cp_files.txt`, which copies `../ro_tpbf_mlp/tpbf_training_set_261105.csv`
    into each study;
  - `tpbf_kfold_smoke.csv` with dotted columns, and a README.
- `applications/harnesses/ch_ldrViT_lsc_cyl_cfg/`: the same set of files.
  The base config is smoke study 1 (joint LSC + CYL) with the original
  Chicoma paths, `cp_files.txt` is empty, and studies 2 and 3 set a mixture
  weight to 0.

Code and tests:

- `src/yoke/config/`: weight-0 mixture members (below), and a fix in
  `registry._to_list`.
- `src/yoke/harnesses/base.py`: the dotted-column parent rule (below).
- New `tests/harnesses/equivalence.py` (the comparison helper) and
  `tests/harnesses/test_cfg_harnesses.py`, plus updated tests.

Results: the full suite passed (1241) with `-Werror`. `ruff check` (also with
`--preview`) and `ruff format --check` are clean on `src` and `tests`.

**Equivalence (step 15).** How the comparison works:

- The script side runs the original train script's `__main__` with
  `HarnessTrainer` replaced by a recorder, which captures exactly what the
  script would train with.
- The config side is `yoke.config.build` on the rendered study config.
- `tests/harnesses/equivalence.py` compares the two.

| check | `ro_tpbf_mlp` (studies 901, 902) | `ch_ldrViT_lsc_cyl` (studies 1-3) | `ch_ldrViT_lsc_cyl`, study 3, real data |
| --- | --- | --- | --- |
| trainer args, device, epoch fn and kwargs, EMA | identical | identical | identical |
| `model_args` | identical | identical (absent keys = defaults) | identical (from the checkpoint) |
| parameter count | 17,796 both | not built | 327,568,492 both |
| initial weights (same seed / pretrained) | identical | not built | identical |
| optimizer hyperparameters | identical | identical | identical |
| LR schedule, 300 steps | identical | identical | identical |
| loss settings | identical | identical | identical |
| first validation sample | identical | not built | identical |
| preflight losses | identical | not run | identical: 501.95703125 both |

Where each column was run:

- **TPBF columns:** in CI, with a seeded synthetic table that only borrows the
  TPBF column names.
- **LSC+CYL studies 1-3:** in CI, wiring only. The 327.6M-parameter model is
  not built and no data is read.
- **The real-data column:** run once, outside the test suite, by
  `yoke_cfg_equivalence/lsc_cyl_preflight.py` at the workspace root. That script
  is deliberately not part of Yoke, because it needs local data. It used:
  - the 4 simulations of the workspace's `cx241203_sample/`;
  - `yoke/data_subsamples/design_cx241203_MASTER.csv`;
  - a start from `lsc_prtrn_study002_modelState_epoch0006_ema.pth`;
  - the CPU.

  It took about 23 s with a 10.6 GB peak, because both models are held at once.

Findings:

- **`registry._to_list` bug, fixed.** It did not recurse into dicts, so a
  checkpoint's tuple `model_args` (`image_size`, ...) never matched a config's
  lists, and explicit `model.args` plus a pretrained checkpoint was wrongly
  rejected. A regression test was added.
- **Stale README.** The original TPBF README's parameter count (17,804) is
  stale; the script builds 17,796. The original README was left unchanged.
- **Unseeded frame draws.** The PAGOSA 2-frame datasets draw frame triplets
  from an unseeded `np.random.default_rng()` (`pagosa_2frame.py:219`), so two
  runs of the same harness draw different frames. The comparison seeds each
  dataset's generator identically on both sides. Neither harness was changed.
- **`data_subsamples/` is too sparse for random draws.** Its 3 LSC frames
  (indices 1-3) rarely yield a usable sample from random triplets, which is
  why the real-data check is the CYL-only study on `cx241203_sample/`.

Decisions and changes made during this phase:

- **Weight 0 leaves a mixture member out** (decided by the user 2026-12-17).
  The member is not built and its paths are not checked, as `--lsc_weight 0`
  does in the script harness. Weights must be >= 0, with at least one > 0.
  This relaxes the Phase 1 rule.
- **Dotted columns:** the column's *parent* path must exist in the resolved
  base, and the leaf is checked by normal validation (`unknown_arg` /
  `unknown_key` with did-you-mean). This allows, for example,
  `model.init.pretrained` under a base `init: {}`. It refines the Phase 4 rule.
- The heavy real-data comparison does not live in Yoke's tests (user request,
  2026-12-17).
- `summarize_kfold.py` and `baselines_kfold.py` are not part of
  `ro_tpbf_mlp_cfg`: they read script-harness argument files.

Not verified here (HPC smoke test by the user): LSC data, multi-GPU DDP on
Chicoma, rocinante CPU runs, and real SLURM submission and continuation of
either `_cfg` harness.

### Phase 6 (done 2026-12-17)

Docs and skills now take the config route first, with the script route as the
fallback. Results: the full suite passed (1247) with `-Werror`. `ruff check`
(also with `--preview`) and `ruff format --check` are clean on `src` and
`tests`. The Sphinx build of `docs/source` (to a scratch directory) gives no
warnings for the new page; the two `modules` warnings are older.

Files, by plan item:

- **27, done first.** New `docs/source/config_driven_harness.rst`, added to the
  index. It is the full reference (config format, overlays, `yoke-config`,
  `yoke-train`, config harnesses, adding a component, limits of v1), and the
  skills point to it instead of repeating it. `AGENTS.md` gains §5b; §6a
  mentions the config route and `yoke-config`. Also, beyond the plan's
  wording: the §2 layout lists `config/`, `cli/train.py`, and `cli/config.py`,
  and §7 shows the `yoke-config` and `yoke-train --preflight` commands.
- **16.** `skills/shared/cards.md`: `registry:` and `config:` fields on the
  Dataset, Model, Loss, and Step cards; script-only fields marked *(script
  route)*; the Slurm card has a launch line, and no `train_script` for config
  harnesses.
- **17.** `yoke-train-my-data`: "can registered components express this?" (via
  `yoke-config catalog`), the `registered: <name>` stage status, and
  `execution.device_type`.
- **18.** The four component skills each gain a "register it" step (in
  `registry.py`) and `yoke-config catalog --name` / `validate` checks:
  - `yoke-new-dataset`: YAML-friendly constructor arguments and `{series}`;
    `dataset_patterns.md` documents `{mixture: ...}` and weight 0.
  - `yoke-model`: `model.args` YAML, dotted sweeps, `from_pretrained`, call
    families, `{const: ...}`, and sizing via `inspect-model`.
  - `yoke-new-loss`: the `loss:` block, output shapes per reduction, and
    wrappers marked script only.
  - `yoke-new-training-step`: a new contract is three edits that must agree
    (`DATASTEP_FN`, `batch_contracts.md`, `registry.py`).
- **19.** `yoke-new-harness`:
  - a "two routes" section, and per-round config-route instructions;
  - step 9's config route uses `--dryrun` (which validates every row),
    `yoke-config validate --json`, `inspect-model`, and
    `python -m yoke.cli.train @study001_START.input --preflight --set ...`;
  - `harness_checklist.md` has a config-harness section, and
    `study_csv_and_templates.md` has the dotted-column rules, the short input
    template, and the launch line.
- **20.** `yoke-slurm-template` and the skeleton: the config-harness launch
  line, required tokens without `<train_script>`, wall time against
  `training.epochs.cycle`, and the CPU check via `execution.device_type`.
- **21.** `yoke-launch-study` and `launch_checks.md`:
  - check 1: `import yoke.config`;
  - check 3: `yoke-config validate --check-paths`;
  - check 4: `inspect-model` and the `yoke.cli.train` preflight;
  - a `ConfigError` code table.
- **22.** `yoke-run-doctor`: `run_layout.md` lists the study config, resolved
  config and hash, and `filelists/`; `failure_signatures.md` adds "config
  validation failed at job start" and "config hash changed mid-chain".
- **23.** `yoke-finetune-mcp`: unchanged, as planned (until the server-side
  follow-up).
- **24.** `skills/README.md`: a config-harness section, the flow diagram, and
  the CI checks list. The idea doc's link now points at this plan, and
  `dev_plans/config_driven_harness_idea.md` was deleted (it is in git history,
  commit `39ebbd2`).
- **25.** `batch_contracts.md` stays hand-written, with a note that its
  contract names are shared with the registry and checked by
  `tests/config/test_registry.py`.
- **26.** `tests/skills/test_skill_files.py`:
  - new `test_catalog_matches_registry` (both directions: `config-ready` rows
    are registered, `script only in v1` rows have an `UNREGISTERED` reason,
    and every registered model and loss is in its catalog);
  - the stale "Yoke does not declare PyYAML" docstring is fixed.

Also:

- **Catalog Config column.** `model_catalog.md` and `loss_catalog.md` gain a
  Config column (`config-ready` / `script only in v1`).
  - Rows added: `SwiGLU_mlp` (model catalog) and `VectorLpLoss` (loss
    catalog), both previously missing.
  - `registry.py` adds `UNREGISTERED` reasons for the 8 script-only catalog
    models, and registers `torch.nn.L1Loss` (elementwise, like `MSELoss`).
- **Catalog correction.** `loss_catalog.md` said array datasteps accept
  `LpLoss(reduction="channel_mean")` `(B,)` and record it as is. In fact they
  collapse a `(B,)` loss to one value per batch (`loss.mean(dim=())` reduces
  everything), so the row and the "Array datasteps" note now say to use a
  `(B, 1)` loss. The registry already rejected `(B,)` for the array contract.
- **New conventions rule.** `skills/shared/interview_conventions.md` states
  the plan's §3.5 rule: `yoke-train` without `--preflight` is training, while
  `yoke-config` is read-only and allowed in every skill.

Not verified: an agent actually following the updated skills end to end, on a
cluster or here.

### Follow-up fixes from the nomad_yoke integration (2026-12-23)

Found while moving nomad_yoke's fine-tuning onto the config route
(`../NOMAD_YOKE_CONFIG_PLAN.md` in the workspace, outside Yoke):

- **Duplicate validator error.** With `model.args: from_pretrained`,
  `--check-paths` runs the constraints again on the checkpoint's args. A
  constraint that does not read model args (`batch_size_one`) fired twice:
  once plainly, once with the "(model args from the pretrained checkpoint)"
  suffix.
  - `validate.py` now skips a second-pass error that the first pass already
    reported.
  - Test: `tests/config/test_build.py::
    test_check_paths_pretrained_constraints_not_repeated`. It fails without
    the fix.
- **The EMA companion records the config (user decision, 2026-12-23).**
  Either checkpoint should be able to start a run on its own, and a fine-tune
  may start from an `_ema.pth`.
  - `make_ema_hooks` gains `companion_extra_state`, saved into every
    `_ema.pth` next to `global_step`. It defaults to none, so script
    harnesses are unchanged.
  - `build.py` passes the same `yoke_config` / `yoke_config_sha256` that the
    main checkpoint gets.
  - The registry's `EMA_HOOKS` lists the new argument as `supplied`, so it is
    not a `training.ema` config key.
  - `_ema_weights.pth` stays a plain state_dict.
  - Tests:
    - `tests/utils/test_ema.py::test_make_ema_hooks_companion_extra_state`;
    - `tests/config/test_build.py::test_ema_companion_gets_provenance` and
      `::test_ema_provenance_is_not_a_config_key`.
- **Provenance wording.** The docs said the config sits in a checkpoint's
  `extra_state`. That is only the name of `save_model_and_optimizer`'s
  argument; its entries become top-level checkpoint keys
  (`checkpointing.py:312`). Reworded in these places, and the wording now
  names both the main checkpoint and `_ema.pth`:
  - `docs/source/config_driven_harness.rst`;
  - `skills/yoke-run-doctor/reference/run_layout.md`;
  - both `_cfg` harness READMEs;
  - `AGENTS.md`;
  - the `build.py` module docstring.
- **Skill wording.** `yoke-finetune-mcp` no longer says the server "runs
  Yoke's own training harness".
