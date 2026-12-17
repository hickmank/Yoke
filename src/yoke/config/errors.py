"""Structured configuration errors shared by the config loader and validator.

Every problem found while loading or validating a config is reported as a
:class:`ConfigError`. Errors are plain data (``path``, ``code``, ``message``,
``hint``) so that an agent or an MCP server can read them as JSON and fix the
config without parsing prose. The loader raises :class:`ConfigLoadError`, which
carries the full list; the validator returns the list.
"""

import difflib
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass

#: The closed set of error codes. Agents may branch on these, so add new codes
#: deliberately and document them in ``dev_plans/config_driven_harness.md``.
ERROR_CODES = (
    "parse",  # unreadable file, bad YAML/JSON, malformed ``--set``
    "unknown_key",  # a config key the schema does not define
    "unknown_name",  # a component name that is not registered
    "missing",  # a required key or argument is absent
    "type",  # a value has the wrong type
    "unknown_arg",  # an argument the component does not accept
    "incompatible",  # components that cannot be used together
    "constraint",  # a value is out of range or breaks a rule
    "path_not_found",  # a file or directory named by the config is absent
)


@dataclass(frozen=True)
class ConfigError:
    """One problem found in a config.

    Args:
        path (str): Dotted path of the offending value, for example
            ``model.args.embed_dim``. Empty for the config as a whole.
        code (str): One of :data:`ERROR_CODES`.
        message (str): What is wrong, in one sentence.
        hint (str): How to fix it: did-you-mean suggestions, allowed values, or
            the expected type. May be empty.
    """

    path: str
    code: str
    message: str
    hint: str = ""

    def __post_init__(self) -> None:
        """Reject codes outside :data:`ERROR_CODES`, so typos fail loudly."""
        if self.code not in ERROR_CODES:
            raise ValueError(f"Unknown ConfigError code {self.code!r}.")

    def to_dict(self) -> dict[str, str]:
        """Return the error as a JSON-ready dict.

        Returns:
            dict[str, str]: The ``path``, ``code``, ``message``, and ``hint``.
        """
        return asdict(self)

    def __str__(self) -> str:
        """Format the error as one human-readable line."""
        where = self.path or "<config>"
        text = f"{where}: [{self.code}] {self.message}"
        return f"{text} Hint: {self.hint}" if self.hint else text


class ConfigLoadError(Exception):
    """Raised when a config cannot be loaded; carries every error found.

    Args:
        errors (Sequence[ConfigError]): The problems, in the order found.
    """

    def __init__(self, errors: Sequence[ConfigError]) -> None:
        """Store the errors and build a multi-line message from them."""
        self.errors = list(errors)
        super().__init__("\n".join(str(err) for err in self.errors))


def suggest(name: str, choices: Iterable[str], noun: str = "values") -> str:
    """Build a hint naming close matches for ``name`` and the allowed choices.

    Args:
        name (str): The unrecognized name.
        choices (Iterable[str]): The names that would have been accepted.
        noun (str): What the choices are, used in the hint text.

    Returns:
        str: For example ``"Did you mean 'embed_dim'? Allowed keys: a, b."``.
            Empty if there are no choices.
    """
    choices = sorted(choices)
    if not choices:
        return ""
    close = difflib.get_close_matches(name, choices, n=3)
    allowed = f"Allowed {noun}: {', '.join(choices)}."
    if not close:
        return allowed
    quoted = " or ".join(repr(match) for match in close)
    return f"Did you mean {quoted}? {allowed}"
