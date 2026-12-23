Config-driven training: ``yoke-train`` and ``yoke-config``
==========================================================

A Yoke training run can be described entirely by a **declarative config**: a
YAML or JSON file (or a Python ``dict``) that names registered components and
gives their arguments. ``yoke-train`` builds the run from it and hands it to
:class:`yoke.harnesses.trainer.HarnessTrainer`, the same trainer hand-written
harness scripts use. No train script is written.

The design target is that a person or an AI agent, working in Yoke or only
through a Nomad MCP server, can **discover** what exists, **compose** a run,
**validate** it and get structured errors, **preflight** it, **run** it, and
**record** exactly what ran, all as data. The design notes are in
``dev_plans/config_driven_harness.md``.

Script harnesses keep working unchanged. Use a script when the config cannot
express what you need (see `Limits of v1`_).

A config
--------

This is the Cylex fine-tune of ``applications/harnesses/ch_ldrViT_lsc_cyl_cfg``
in short form:

.. code-block:: yaml

   yoke_config: 1
   description: Fine-tune the LSC LodeRunnerViT on Cylex only
   data:
     train:
       mixture:                          # or a single {dataset:, args:}
         - weight: 1.0
           dataset: CYL_2frame_canonical_DataSet
           args:
             npz_dir: /data/cx241203/
             csv_filepath: /data/design_cx241203_MASTER.csv
             file_prefix_list: {series: [cx241203_id00001, cx241203_id00002]}
             max_timeIDX_offset: 1
             max_file_checks: 10
             thermo_kinds: [density, energy, pressure]
     validation:
       like: train                       # copy train, change only what differs
       set: {"mixture.0.args.file_prefix_list": {series: [cx241203_id00004]}}
   model:
     name: LodeRunnerViT
     args: from_pretrained               # or the full constructor arguments
     init: {pretrained: /models/lsc_study002_modelState_epoch0006_ema.pth}
   loss:
     name: LpLoss
     args: {d: 2, p: 2, method: abs, eps: 1.0e-4, reduction: none}
   training:
     epoch_fn: train_DDP_loderunner_multidataset_epoch
     optimizer: {name: AdamW, args: {lr: 1.0e-5, weight_decay: 0.01}}
     scheduler:
       name: CosineWithWarmupScheduler
       args: {anchor_lr: 1.0e-5, warmup_steps: 100, terminal_steps: 1000}
     ema: {max_decay: 0.9999, update_after_step: 1000}
     grad_clip: 1.0
     batch_size: 1
     epochs: {total: 10, cycle: 10}      # cycle: epochs per job
     batches: {train: 400, val: 50, train_per_val: 4}
   execution:                            # operator-owned
     device_type: cpu
     num_workers: 0

Rules:

- **Names are the Python names** of the classes and functions
  (``LodeRunnerViT``, ``AdamW``). ``args`` are their constructor keyword
  arguments; Yoke supplies the rest (an optimizer's ``params``, a scheduler's
  ``optimizer`` and ``last_epoch``, the trainer's epoch-function arguments).
- **Lists stand in for tuples** (``image_size: [1120, 400]``), and adapters in
  the registry convert them, and other YAML-unfriendly types, as needed.
- **Directives**: ``{series: [prefix, ...]}`` gives a filelist inline (written
  to ``filelists/<split>_<member>.txt`` in the run directory);
  ``{const: CANONICAL_FIELDS}`` uses a registered constant.
- **No expression language.** Derived values are written out, and the
  registry's constraints check them (for example ``embed_dim ==
  num_attention_heads * attention_head_dim``).
- **Mixture weights** are relative sampling probabilities; weight ``0``
  leaves a member out (it is not built, and its paths are not checked).
- ``model.args: from_pretrained`` takes the architecture from the checkpoint
  in ``model.init.pretrained``. Explicit args with a pretrained checkpoint
  must match it (missing keys count as their defaults).
- YAML reads ``1e-5`` as a number here (plain PyYAML reads it as a string).

Overlays
--------

A config is always valid YAML/JSON; variation comes from overlays, applied in
this order by :func:`yoke.config.load`:

1. ``extends: [base.yaml, ...]`` merges base files under the config. Mappings
   merge key by key; lists and scalars replace.
2. ``--set dotted.path=value`` overrides (values parsed as YAML; integer
   segments index lists, as in ``mixture.0.args``).
3. ``like:``/``set:`` inside a ``data`` split.

:func:`yoke.config.resolve` then fills every default from the components'
signatures, giving the config that will run. Its hash identifies the run.

Discovery, validation, and inspection: ``yoke-config``
------------------------------------------------------

``yoke-config`` never writes files, and every subcommand takes ``--json``:

.. code-block:: bash

   yoke-config catalog [--kind dataset|model|loss|epoch_fn|optimizer|scheduler]
   yoke-config catalog --name LodeRunnerViT     # params, defaults, docs, partners
   yoke-config schema                           # JSON Schema of config files
   yoke-config validate cfg.yaml [--set k=v ...] [--check-paths]
   yoke-config resolve cfg.yaml                 # every default filled, with hash
   yoke-config inspect-model cfg.yaml           # class, model_args, parameter count

``validate`` collects **every** problem at once. Each error has a ``path``
(``model.args.embed_dim``), a ``code`` (``parse``, ``unknown_key``,
``unknown_name``, ``missing``, ``type``, ``unknown_arg``, ``incompatible``,
``constraint``, ``path_not_found``), a ``message``, and a ``hint`` with
did-you-mean suggestions or the value that would fit. It checks:

- structure and value types;
- that names are registered, and arguments against the real signatures;
- compatibility: the dataset's batch contract, the model's call family, and the
  loss's output shape against what the epoch function consumes; EMA and
  gradient-clip support;
- registered constraints (for example ``batch_size: 1`` for variable-channel
  data);
- with ``--check-paths`` only: data paths, filelists, a few data files per
  filelist (at most 3 entries, 10 probes each; no directory is ever listed),
  and the pretrained checkpoint, whose ``model_args`` are read without loading
  its weights.

``inspect-model`` builds only the model, on the CPU, without data. It is the
only ``yoke-config`` command that does torch work.

The same functions are a Python API: :func:`yoke.config.load`,
:func:`yoke.config.resolve`, :func:`yoke.config.validate`,
:func:`yoke.config.build`, :func:`yoke.config.catalog`,
:func:`yoke.config.json_schema`.

Training: ``yoke-train``
------------------------

.. code-block:: bash

   yoke-train --config cfg.yaml --preflight [--preflight-report report.json]
   yoke-train --config cfg.yaml --studyIDX 1 [--set k=v ...]
   python -u -m yoke.cli.train @study001_START.input      # as SLURM jobs run it

``yoke-train`` validates (with path checks), builds, and trains in the current
directory, like a train script. Without ``--preflight`` it **trains**. With
``--preflight`` it builds everything, runs one validation batch on the CPU,
prints the usual preflight report, and writes nothing into the run directory
except the optional JSON report.

Config errors go to stderr, one per line, followed by one
``YOKE_CONFIG_ERRORS <json>`` line; the exit status is then 2.

A training run writes, next to its checkpoints and records:

- ``resolved_config.yaml``: the config that ran, with every default, and the
  Yoke version and git commit in its header;
- ``resolved_config.sha256``: its hash. On ``--continuation`` the config is
  re-resolved, and the run stops if the hash differs (the config, an override,
  or a Yoke default changed mid-chain);
- ``filelists/``: inline ``{series: [...]}`` lists.

The main checkpoint (``study###_modelState_epoch####.pth``) and its EMA
companion (``_ema.pth``) also hold the top-level keys ``yoke_config`` (the
resolved config) and ``yoke_config_sha256``, so either one records what
trained it and can start a later run on its own. The plain
``_ema_weights.pth`` state_dict does not. ``model_class`` and ``model_args``
are saved as before, so evaluation tools are unaffected.

Config harnesses
----------------

A harness directory with a ``training_config.yaml`` is a **config harness**.
``yoke-start-study`` and the SLURM workflow are unchanged; what differs:

- ``training_input.tmpl`` holds only the run identity:

  .. code-block:: text

     --studyIDX
     <studyIDX>
     --config
     study<studyIDX>_config.yaml
     # <<optional:CONTINUATION>>
     --continuation
     --checkpoint
     <CHECKPOINT>
     # <<end>>

- the submission template launches ``python -u -m yoke.cli.train
  @<INPUTFILE>`` (``srun ...`` for multi-GPU); there is no train script and no
  ``train_script`` column;
- in the study CSV, **columns whose names contain a dot are config
  overrides**: ``model.args.embed_dim`` sets that path, like ``--set``. Cells
  are read as YAML (``512``, ``5e-5``, ``true``, ``"[64, 64]"``); empty cells
  are errors. A column's parent path must exist in the base config once
  defaults are filled; the leaf is then validated. Columns without a dot
  (``KNODES``, ``NGPUS``, ``allocation``) fill the submission template as
  before;
- ``yoke-start-study`` writes ``runs/study_###/study###_config.yaml`` per row,
  and validates every row before creating anything (``--dryrun`` included);
- relative paths in a config resolve against the **study** directory, where
  ``yoke-train`` runs; ``cp_files.txt`` can copy small inputs there.

Examples: ``applications/harnesses/ro_tpbf_mlp_cfg`` (tabular, CPU) and
``applications/harnesses/ch_ldrViT_lsc_cyl_cfg`` (2-frame ViT, DDP), each the
config version of the script harness of the same name, with matching results.

Adding a component
------------------

The components a config can name are listed in one hand-written table,
``src/yoke/config/registry.py``. Adding a dataset, model, loss, or epoch
function means adding its entry there, in the same change as the component and
its tests. An entry states:

- the target (``"module:Name"``);
- datasets: the batch contract they return (a contract name from
  ``skills/shared/batch_contracts.md``), filelist and path arguments;
- models: the forward-call family;
- losses: the output shape for each ``reduction``;
- epoch functions: the contract, loss shapes, and model family per variant,
  and EMA and gradient-clip support;
- adapters for YAML-unfriendly arguments, and constraints.

``tests/config/test_registry.py`` fails on any public dataset, loss, LR
scheduler, or DDP epoch function that is neither registered nor listed in
``UNREGISTERED`` with a reason, and checks the contracts against
``batch_contracts.md``. Check a new entry with ``yoke-config catalog --name
<Name>`` and ``yoke-config validate`` on a minimal config.

Limits of v1
------------

These stay in train scripts:

- architectural surgery (partial loads, freezing, replaced layers) and
  per-block learning rates;
- loss wrappers with tensor or callable arguments (``MaskedLossMultiplicative``,
  ``CroppedLoss2D``), dataset transforms, and epoch functions that need device
  tensors (diffusion);
- datasets no registered class can read;
- non-``HarnessTrainer`` harnesses (Lightning, the MNIST demos).

Config-driven evaluation jobs are a planned follow-up.
