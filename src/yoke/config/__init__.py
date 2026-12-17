"""Config-driven Yoke training runs.

A training run can be described by a declarative config (YAML, JSON, or a
``dict``) that names registered components and gives their arguments. This
package loads such configs, applies their overlays, and validates them.

The public API:

- :func:`load` reads a config and applies ``extends``, ``--set`` overrides, and
  ``like``/``set`` data splits, returning a :class:`ResolvedConfig`.
- :func:`resolve` fills every default, giving the config that will run.
- :func:`validate` returns every problem in a config as a :class:`ConfigError`.
- :func:`catalog` describes the registered components (the discovery API).
- :func:`json_schema` generates a JSON Schema for config files.
- :func:`build` turns a resolved, valid config into ``HarnessTrainer`` arguments
  (it imports torch only when called).
- :func:`check_call_args` checks keyword arguments against a signature.

The components a config may name are listed in :mod:`yoke.config.registry`.

See ``dev_plans/config_driven_harness.md`` for the design.
"""

from yoke.config.build import build
from yoke.config.catalog import catalog
from yoke.config.errors import ERROR_CODES, ConfigError, ConfigLoadError
from yoke.config.loader import SCHEMA_VERSION, ResolvedConfig, load, resolve
from yoke.config.validate import check_call_args, json_schema, validate

__all__ = [
    "ERROR_CODES",
    "SCHEMA_VERSION",
    "ConfigError",
    "ConfigLoadError",
    "ResolvedConfig",
    "build",
    "catalog",
    "check_call_args",
    "json_schema",
    "load",
    "resolve",
    "validate",
]
