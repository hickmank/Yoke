---
name: yoke-model
description: Help the user pick an existing Yoke model (LodeRunner, LodeRunnerViT, CNN surrogates, ...) for their data and task, size it, and check its constraints - or, if none fits, compose a new nn.Module in src/yoke/models/ from Yoke building blocks (patch embeddings, ViT/Swin backbones, CNN modules, MLPs) with shape tests. Use when the user asks which model to use, needs a model for a new dataset, or wants a custom architecture.
---

# Choose or Compose a Yoke Model

You help the user find a model that fits their data and task. Pick an existing
Yoke model when one fits (the usual case). Otherwise build a new `nn.Module`
from Yoke's building blocks. Either way, check the result: input and output
shapes, constraints, and size. The user may not know the architectures, so
explain the trade-offs in plain terms.

Read first:

- `skills/shared/interview_conventions.md` (follow it throughout).
- `skills/yoke-model/reference/model_catalog.md`.
- `skills/shared/batch_contracts.md` (each model's forward call must match a
  datastep).
- The progress file and the Dataset card, if they exist.

Load when composing:

- `skills/yoke-model/reference/building_blocks.md`
- `skills/shared/cards.md`

## Procedure

### 1. Orient

- Ask which Python environment has Yoke installed.
- Read the Dataset card. Write down the input and target tensors (shapes,
  channels, frames, extra inputs such as lead times or vectors) and the batch
  contract.
- Run `yoke-config catalog --kind model` (read-only): the models a config can
  name, each with its call family and the epoch functions that can call it.
  `model_catalog.md` marks every model "config-ready" or "script only in v1".
- Create or extend the design notes file `dev_plans/<project>_model.md`.

### 2. Requirements (round 1)

Ask:

- The task in plain terms: fields to fields (surrogate or time stepping),
  image to numbers (inverse), numbers to image (forward), or a mix.
- Data scale: number of samples or simulations, image size, number of
  channels.
- Compute: GPU type and memory per GPU and number of GPUs, or, on a
  CPU-only machine, cores and memory per node; and the time budget (from the
  machine profile, if there is one). CPU mode (`device_type="cpu"`, one
  process per job) suits small models; check that the size fits a CPU's
  speed before recommending it.
- Any architecture the user prefers or must reproduce, or one that worked
  before.

### 3. Select

Using `model_catalog.md`, propose **one or two** candidates. For each:

- Fit: the forward call matches the batch contract, and inputs and outputs
  match the Dataset card.
- Constraints checked for the **real** sizes:
  - `LodeRunner` / `DiffusionLodeRunner`:
    `yoke.helpers.training_design.validate_patch_and_window` is all `True`.
    If not, propose a patch size or padding
    (`yoke.helpers.training_design.find_valid_pad`, `ResizePadCrop`).
  - `LodeRunnerViT`: `H, W` divisible by `patch_size`,
    `embed_dim == num_attention_heads * attention_head_dim`, an even head
    dimension, `num_input_frames` 1 or 2, and token count
    `N = (H/ph)*(W/pw)` (attention cost grows with `N²`).
  - CNN surrogates: the output size works out (shape walk-through).
- Size: write the `model:` block of a minimal config and run
  `yoke-config inspect-model <config>` (with the user's OK; it builds the
  model on the CPU, without data) for a small, a medium, and the proposed
  configuration. Report the parameter counts and a rough memory note.
  `yoke-config validate` on the same config checks the registered
  constraints (for `LodeRunnerViT`: the head dimensions, and that
  `num_input_frames` matches the contract).
- Config route: the `model.args` YAML, with constants as
  `default_vars: {const: CANONICAL_FIELDS}` and lists for tuples. Arguments a
  study sweeps become **dotted CSV columns** (`model.args.embed_dim`); there
  is no expression language, so derived values (`attention_head_dim =
  embed_dim / num_attention_heads`) are written out and swept together.
- Starting from a trained model of the same architecture: `model.init:
  {pretrained: <checkpoint>}`, with `model.args: from_pretrained` to take the
  architecture from the checkpoint. Anything that changes the architecture
  (partial loads, replaced layers, freezing) needs a train script.
- Script route only: which arguments go in `make_model_args` as fixed values,
  and which become CLI flags.

If one fits, skip to step 6 (no new code).

### 4. Compose (only if nothing fits)

Read `building_blocks.md`. Follow its composition rules, and design:

- the block sequence, with the tensor shape after each block for the real
  sizes (base it on the closest existing model's data flow);
- constructor arguments, plain types only (they are saved in checkpoints);
- a forward signature matching a batch contract. Otherwise, plan a new
  training step with `yoke-new-training-step`;
- constraint checks in `__init__`;
- parameter count and memory estimate.

Write this in the notes file and **wait for approval**.

### 5. Implement and test (composed models only)

- `src/yoke/models/<module>.py`: import the blocks, don't copy them. Use a
  Google docstring with the data flow and shapes, full annotations, and lines
  of 89 characters or fewer.
- `tests/models/test_<module>.py` (see the existing tests in `tests/models/`):
  - output shape on a tiny configuration (a small image and patch, a few
    channels);
  - a finite backward pass (`out.sum().backward()`, gradients not `None`);
  - the constraint errors;
  - a rebuild from `model_args`: construct, save with
    `yoke.utils.checkpointing.save_model_and_optimizer`, reload with
    `yoke.utils.checkpointing.load_model_and_optimizer`, and get the same output;
  - the parameter count for a reference configuration (guards against
    accidental changes).
- **Register it** in `src/yoke/config/registry.py`, in the same change: an
  `Entry("model", ...)` with its call `family` (a `FAMILIES` key; add a
  family only if no existing one describes the forward call, together with
  the epoch functions that can call it), `adapters` for tuple arguments, and
  `constraints` for the checks above. Add the model to the Summary table of
  `model_catalog.md` as config-ready.
- Verify: `pytest -Werror tests/models/test_<module>.py
  tests/config/test_registry.py tests/skills/test_skill_files.py`, plus
  `ruff check`, `ruff check --preview`, and `ruff format --check --diff`
  (`src/yoke/models` is lint-blocking in CI). Then
  `yoke-config catalog --name <ClassName>` and `yoke-config inspect-model` on
  a minimal config.

### 6. Hand off

Write the **Model card** (`skills/shared/cards.md`) in the notes file and the
progress file: class, the `registry:` name and `config:` fragment (with the
swept arguments), forward call, constraints, parameter count, memory note. Show it and return to the calling skill
(`yoke-train-my-data` or `yoke-new-harness`).
