"""Yoke CLI: inspect configs and the component catalog without training.

``yoke-config`` is the read-only, agent-facing side of config-driven training.
It **never writes files**; everything goes to stdout. Every subcommand takes
``--json`` for machine-readable output.

Subcommands::

    yoke-config catalog [--kind KIND] [--name NAME] [--json]
    yoke-config schema
    yoke-config validate CONFIG [--set k=v ...] [--check-paths] [--json]
    yoke-config resolve CONFIG [--set k=v ...] [--json]
    yoke-config inspect-model CONFIG [--set k=v ...] [--json]

``validate`` exits 1 when the config has errors (``resolve`` and
``inspect-model`` too, after printing them). ``inspect-model`` is the only
command that does torch work: it builds the model on the CPU, without data,
to count its parameters.
"""

import argparse
import json
import sys

from yoke.config import (
    ConfigError,
    ConfigLoadError,
    catalog,
    json_schema,
    load,
    registry,
    resolve,
    validate,
)
from yoke.config.build import inspect_model
from yoke.config.loader import ResolvedConfig


def make_parser() -> argparse.ArgumentParser:
    """Build the ``yoke-config`` argument parser.

    Returns:
        argparse.ArgumentParser: The parser, with one subparser per command.
    """
    parser = argparse.ArgumentParser(
        prog="yoke-config",
        description="Inspect Yoke training configs and the component catalog. "
        "Never writes files.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    cat = commands.add_parser("catalog", help="List registered components.")
    cat.add_argument("--kind", choices=list(registry.REGISTRY), default=None)
    cat.add_argument("--name", default=None, help="Show only this component.")
    cat.add_argument("--json", action="store_true", help="Print JSON.")

    schema = commands.add_parser("schema", help="Print the config JSON Schema.")
    schema.add_argument("--json", action="store_true", help="Accepted; always JSON.")

    for name, text in (
        ("validate", "Check a config; exit 1 on errors."),
        ("resolve", "Print the config with every default filled in."),
        ("inspect-model", "Build the model on the CPU and count its parameters."),
    ):
        sub = commands.add_parser(name, help=text)
        sub.add_argument("config", help="YAML or JSON config file.")
        sub.add_argument(
            "--set",
            dest="overrides",
            action="append",
            default=[],
            metavar="DOTTED.PATH=VALUE",
            help="Override one config value (repeatable).",
        )
        sub.add_argument("--json", action="store_true", help="Print JSON.")
        if name == "validate":
            sub.add_argument(
                "--check-paths",
                dest="check_paths",
                action="store_true",
                help="Also check data paths, filelists, a few data files, and "
                "the pretrained checkpoint (bounded; never lists a directory).",
            )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Entry point for the ``yoke-config`` console script.

    Args:
        argv (list[str] | None): Arguments; defaults to ``sys.argv[1:]``.

    Returns:
        int: Exit status: 0, or 1 if the config has errors.
    """
    args = make_parser().parse_args(argv)
    if args.command == "catalog":
        return _catalog(args)
    if args.command == "schema":
        _print_json(json_schema())
        return 0

    try:
        cfg = resolve(load(args.config, args.overrides))
    except ConfigLoadError as exc:
        return _print_errors(exc.errors, args.json)
    errors = validate(cfg, check_paths=getattr(args, "check_paths", False))
    if args.command == "validate":
        if args.json:
            _print_json({"valid": not errors, "errors": [e.to_dict() for e in errors]})
            return 1 if errors else 0
        if errors:
            return _print_errors(errors, False)
        print("Config is valid.")
        return 0
    if errors:
        return _print_errors(errors, args.json)
    if args.command == "resolve":
        return _resolve(cfg, args.json)
    return _inspect(cfg, args.json)


def _catalog(args: argparse.Namespace) -> int:
    """Print the catalog, as JSON or as a short listing.

    Args:
        args (argparse.Namespace): Parsed ``catalog`` arguments.

    Returns:
        int: Exit status 0.
    """
    data = catalog(args.kind, args.name)
    if args.json:
        _print_json(data)
        return 0
    for kind, components in data["components"].items():
        if not components:
            continue
        print(f"{kind}:")
        for component in components:
            print(f"  {component['name']}: {component['summary']}")
            if args.name:
                _print_params(component)
    return 0


def _print_params(component: dict) -> None:
    """Print one component's parameters and compatibility, indented.

    Args:
        component (dict): A catalog description.
    """
    for param in component["params"]:
        if param.get("required"):
            default = "required"
        elif "default" in param:
            default = f"default {json.dumps(param['default'])}"
        else:
            default = f"default {param['default_repr']}"
        doc = f" -- {param['doc']}" if param.get("doc") else ""
        print(f"      {param['name']} ({param['type']}, {default}){doc}")
    for key in ("contract", "family", "output_shapes", "epoch_fns", "constraints"):
        if component.get(key):
            print(f"    {key}: {json.dumps(component[key])}")
    for variant in component.get("variants", []):
        print(
            f"    variant {variant['label']}: contract {variant['contract']!r}, "
            f"datasets {variant['datasets']}, models {variant['models']}, "
            f"losses {variant['losses']}"
        )


def _resolve(cfg: ResolvedConfig, as_json: bool) -> int:
    """Print the resolved config with its hash.

    Args:
        cfg (ResolvedConfig): The resolved config.
        as_json (bool): Print JSON instead of YAML.

    Returns:
        int: Exit status 0.
    """
    if as_json:
        _print_json({"sha256": cfg.sha256(), "config": cfg.data})
    else:
        print(f"# sha256: {cfg.sha256()}")
        print(cfg.to_yaml(), end="")
    return 0


def _inspect(cfg: ResolvedConfig, as_json: bool) -> int:
    """Print the model class, its resolved args, and its parameter count.

    Args:
        cfg (ResolvedConfig): The resolved, valid config.
        as_json (bool): Print JSON instead of text.

    Returns:
        int: Exit status 0.
    """
    report = inspect_model(cfg)
    if as_json:
        _print_json(report)
        return 0
    print(f"model_class: {report['model_class']}")
    print(f"parameters: {report['parameters']:,}")
    print(f"model_args (from {report['args_source']}):")
    for key, value in report["model_args"].items():
        print(f"  {key}: {json.dumps(value)}")
    return 0


def _print_errors(errors: list[ConfigError], as_json: bool) -> int:
    """Print config errors to stdout.

    Args:
        errors (list[ConfigError]): The errors.
        as_json (bool): Print ``{"valid": false, "errors": [...]}``.

    Returns:
        int: Exit status 1.
    """
    if as_json:
        _print_json({"valid": False, "errors": [e.to_dict() for e in errors]})
    else:
        print(f"{len(errors)} config error(s):")
        for err in errors:
            print(f"  {err}")
    return 1


def _print_json(data: object) -> None:
    """Print data as indented JSON.

    Args:
        data (object): JSON-ready data.
    """
    print(json.dumps(data, indent=2))


if __name__ == "__main__":
    sys.exit(main())
