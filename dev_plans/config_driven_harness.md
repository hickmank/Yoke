# Plan: Config-Driven Harnesses

Started 2026-12-16 on branch `config_driven_harness`. Status: **D1-D6 accepted
2026-12-16 (all as recommended); implementation not yet approved.** Three small
pre-existing fixes go first (see §8). Supersedes the rough idea in
`dev_plans/config_driven_harness_idea.md` (written 2026-11-10), which can be deleted once this plan is approved.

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
  pattern.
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

The `training_input.tmpl` of a config harness shrinks to:

```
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
A test checks that the registry and the table agree, and later the table is
generated from the registry (Phase 6).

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
    CSV row. Everything else is unchanged.
12. Tests in `tests/harnesses/`: rendering, dryrun, and that continuation files
    still render.

**Phase 5: convert two harnesses side by side.** The originals stay.

13. `ch_ldrViT_lsc_cyl`: add `training_config.yaml`, a config-style
    `training_input.tmpl` variant, and CSV. This is the MCP-served model, and it
    exercises mixture, pretrained, EMA, `LpLoss`, varchan, and CPU mode.
14. `ro_tpbf_mlp`: tabular user data, `TabularCSV_DataSet`, `SwiGLU_mlp`,
    `VectorLpLoss`, array epoch, CPU. This is the closest existing case to "train
    on the user's own CSV". *(Decision D5.)*
15. Equivalence checks, old script against config, on the same inputs:
    - identical `model_args` and parameter count;
    - optimizer hyperparameters;
    - scheduler LR sequence over N steps;
    - with seeds fixed, an identical first-batch preflight loss.

    Record the results in this plan.

**Phase 6: skills and docs.**

16. `skills/yoke-new-harness`: prefer the config route. "Write a train script"
    becomes "fill in `training_config.yaml`, then `yoke-config validate`". Python
    stays only for genuinely new components.
17. `skills/yoke-train-my-data`: add a "can registered components express this?"
    branch that uses `yoke-config catalog`.
18. Generate the contract table in `batch_contracts.md` from the registry, or keep
    it hand-written with a test that it matches. Update
    `tests/skills/test_skill_files.py`.
19. Add `docs/source/config_driven_harness.rst` and an `AGENTS.md` §5b. This is
    the minimal, established exception for docs.

**Phase 7 (separate plan, nomad_yoke `main`, not this branch).** Replace the
recipe flag-mapping layer with these:

- a per-model **base config**, held by the operator;
- an **overlay** from the agent, with paths limited by the operator's allowlist;
- validation through `yoke-config validate --json` in the training env;
- `yoke-train --preflight-report` for preflight.

New MCP tools could later expose `catalog` and `validate`, so an agent can
compose a new training run, not only a fine-tune. Phase 7 is listed here so the
Yoke-side interfaces are shaped for it. It is not part of this plan's approval.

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

## 8. Pre-work (before Phase 1)

Fixes for problems found while planning, done first at the user's request.
**Done 2026-12-16** (EMA uses a separate `--no_ema` flag, per the user; the
missing trailing comma in `DATASTEP_FN["flyerplate"]` was fixed too):

1. `skills/shared/batch_contracts.md` omits the `flyerplate` key of `DATASTEP_FN`.
2. `SequentialDataSet` returns `(img_seq, Dt, channel_map)`, a tuple no datastep
   consumes; the contracts doc does not say so.
3. `--use_ema` is `store_true` with `default=True` in five `ch_ldrViT*` scripts, so
   EMA cannot be turned off.
