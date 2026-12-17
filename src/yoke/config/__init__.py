"""Config-driven Yoke training runs.

A training run can be described by a declarative config (YAML, JSON, or a
``dict``) that names registered components and gives their arguments. This
package loads such configs, applies their overlays, and validates them.

The public API:

- :func:`load` reads a config and applies ``extends``, ``--set`` overrides, and
  ``like``/``set`` data splits, returning a :class:`ResolvedConfig`.
- :func:`validate` returns every problem in a config as a :class:`ConfigError`.
- :func:`check_call_args` checks keyword arguments against a signature.

See ``dev_plans/config_driven_harness.md`` for the design.
"""

from yoke.config.errors import ERROR_CODES, ConfigError, ConfigLoadError
from yoke.config.loader import SCHEMA_VERSION, ResolvedConfig, load
from yoke.config.validate import check_call_args, validate

__all__ = [
    "ERROR_CODES",
    "SCHEMA_VERSION",
    "ConfigError",
    "ConfigLoadError",
    "ResolvedConfig",
    "check_call_args",
    "load",
    "validate",
]
