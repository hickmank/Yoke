"""Tests for :mod:`yoke.config.loader`: sources, overlays, and their errors."""

import json
from pathlib import Path

import pytest

from yoke.config import ConfigLoadError, load
from yoke.config.loader import (
    deep_merge,
    get_path,
    parse_override,
    parse_yaml_value,
    set_path,
)


def _codes(exc: pytest.ExceptionInfo) -> list[tuple[str, str]]:
    """Return ``(path, code)`` pairs from a raised :class:`ConfigLoadError`.

    Args:
        exc (pytest.ExceptionInfo): The captured exception.

    Returns:
        list[tuple[str, str]]: One pair per error.
    """
    return [(err.path, err.code) for err in exc.value.errors]


# --- sources ---------------------------------------------------------------


def test_load_yaml_json_and_dict_agree(tmp_path: Path, valid_config: dict) -> None:
    """YAML, JSON, and dict sources of the same config load identically."""
    yaml_path = tmp_path / "cfg.yaml"
    yaml_path.write_text("yoke_config: 1\nmodel: {name: M, args: {lr: 1e-5, n: 3}}\n")
    json_path = tmp_path / "cfg.json"
    json_path.write_text(
        json.dumps(
            {"yoke_config": 1, "model": {"name": "M", "args": {"lr": 1e-5, "n": 3}}}
        )
    )
    from_yaml = load(yaml_path)
    from_json = load(json_path)
    from_dict = load(
        {"yoke_config": 1, "model": {"name": "M", "args": {"lr": 1e-5, "n": 3}}}
    )
    assert from_yaml.data == from_json.data == from_dict.data
    assert from_yaml.sha256() == from_json.sha256() == from_dict.sha256()
    assert from_yaml.sources == (str(yaml_path.resolve()),)
    assert from_dict.sources == ()


def test_dict_source_is_not_mutated(valid_config: dict) -> None:
    """Loading a dict deep-copies it, so overlays never change the caller's data."""
    before = json.dumps(valid_config, sort_keys=True)
    load(valid_config, ["training.batch_size=8"])
    assert json.dumps(valid_config, sort_keys=True) == before


def test_sha256_ignores_key_order() -> None:
    """The config hash depends on content, not on key order."""
    assert load({"a": 1, "b": {"c": 2, "d": 3}}).sha256() == (
        load({"b": {"d": 3, "c": 2}, "a": 1}).sha256()
    )


def test_to_yaml_round_trips(valid_config: dict, tmp_path: Path) -> None:
    """``to_yaml`` output loads back to the same config."""
    resolved = load(valid_config)
    path = tmp_path / "resolved.yaml"
    path.write_text(resolved.to_yaml())
    assert load(path).data == resolved.data


@pytest.mark.parametrize(
    ("name", "text", "code"),
    [
        ("cfg.yaml", "a: [unclosed\n", "parse"),
        ("cfg.json", "{not json", "parse"),
        ("cfg.yaml", "- just\n- a list\n", "type"),
        ("cfg.toml", "a = 1\n", "parse"),
    ],
)
def test_bad_files(tmp_path: Path, name: str, text: str, code: str) -> None:
    """Unparseable, non-mapping, and wrong-suffix files are structured errors."""
    path = tmp_path / name
    path.write_text(text)
    with pytest.raises(ConfigLoadError) as exc:
        load(path)
    assert _codes(exc) == [("", code)]


def test_missing_file(tmp_path: Path) -> None:
    """A config file that does not exist is ``path_not_found``."""
    with pytest.raises(ConfigLoadError) as exc:
        load(tmp_path / "nope.yaml")
    assert _codes(exc) == [("", "path_not_found")]


# --- YAML value parsing ------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("3", 3),
        ("1e-5", 1e-5),
        ("1e-05", 1e-5),
        ("-2E3", -2000.0),
        ("1.0e-4", 1e-4),
        ("0.5", 0.5),
        ("true", True),
        ("abc", "abc"),
        ("[density, energy]", ["density", "energy"]),
        ("{a: 1}", {"a": 1}),
        ("", None),
        ("null", None),
    ],
)
def test_parse_yaml_value(text: str, value: object) -> None:
    """Values parse as YAML, and exponent-only floats like ``1e-5`` are floats."""
    assert parse_yaml_value(text) == value
    assert type(parse_yaml_value(text)) is type(value)


def test_exponent_floats_in_files(tmp_path: Path) -> None:
    """``1e-5`` in a YAML file is a float, not the YAML 1.1 string."""
    path = tmp_path / "cfg.yaml"
    path.write_text("lr: 1e-5\nname: 1e5x\n")
    assert load(path).data == {"lr": 1e-5, "name": "1e5x"}


# --- extends -----------------------------------------------------------------


def test_extends_merges_in_order(tmp_path: Path) -> None:
    """Bases merge in order under the config; dicts merge, lists replace."""
    (tmp_path / "a.yaml").write_text(
        "training: {batch_size: 1, epochs: {total: 10}}\nlist: [1, 2, 3]\n"
    )
    (tmp_path / "b.yaml").write_text("training: {batch_size: 2}\nonly_b: yes\n")
    (tmp_path / "cfg.yaml").write_text(
        "extends: [a.yaml, b.yaml]\ntraining: {epochs: {cycle: 5}}\nlist: [9]\n"
    )
    resolved = load(tmp_path / "cfg.yaml")
    assert resolved.data == {
        "training": {"batch_size": 2, "epochs": {"total": 10, "cycle": 5}},
        "list": [9],
        "only_b": True,
    }
    assert [Path(s).name for s in resolved.sources] == ["a.yaml", "b.yaml", "cfg.yaml"]


def test_extends_nested_and_relative(tmp_path: Path) -> None:
    """A base may extend another, with paths relative to the base's own file."""
    (tmp_path / "bases").mkdir()
    (tmp_path / "bases" / "root.yaml").write_text("x: 1\ny: 1\n")
    (tmp_path / "bases" / "mid.yaml").write_text("extends: root.yaml\ny: 2\n")
    (tmp_path / "cfg.yaml").write_text("extends: bases/mid.yaml\nz: 3\n")
    assert load(tmp_path / "cfg.yaml").data == {"x": 1, "y": 2, "z": 3}


def test_extends_from_dict_uses_base_dir(tmp_path: Path) -> None:
    """A dict source resolves ``extends`` against ``base_dir``."""
    (tmp_path / "base.yaml").write_text("x: 1\n")
    resolved = load({"extends": "base.yaml", "y": 2}, base_dir=tmp_path)
    assert resolved.data == {"x": 1, "y": 2}


def test_extends_cycle(tmp_path: Path) -> None:
    """A cycle of ``extends`` is a ``constraint`` error, not a recursion crash."""
    (tmp_path / "a.yaml").write_text("extends: b.yaml\n")
    (tmp_path / "b.yaml").write_text("extends: a.yaml\n")
    with pytest.raises(ConfigLoadError) as exc:
        load(tmp_path / "a.yaml")
    assert _codes(exc) == [("extends", "constraint")]
    assert "cycle" in exc.value.errors[0].message


def test_extends_errors_are_collected(tmp_path: Path) -> None:
    """Every missing base is reported, not just the first."""
    (tmp_path / "cfg.yaml").write_text("extends: [nope1.yaml, nope2.yaml]\n")
    with pytest.raises(ConfigLoadError) as exc:
        load(tmp_path / "cfg.yaml")
    assert _codes(exc) == [("extends", "path_not_found")] * 2


def test_extends_wrong_type() -> None:
    """``extends`` must be a path or a list of paths."""
    with pytest.raises(ConfigLoadError) as exc:
        load({"extends": 3})
    assert _codes(exc) == [("extends", "type")]
    assert "extends: [base.yaml]" in exc.value.errors[0].hint


# --- overrides ---------------------------------------------------------------


def test_overrides_apply_in_order(valid_config: dict) -> None:
    """Overrides set, create, and replace values, the last one winning."""
    resolved = load(
        valid_config,
        [
            "training.batch_size=8",
            "training.batch_size=16",
            "training.optimizer.args.lr=1e-4",
            "model.args.window_sizes=[[1, 2], [3, 4]]",
            "execution.new_key=abc",
        ],
    )
    data = resolved.data
    assert data["training"]["batch_size"] == 16
    assert data["training"]["optimizer"]["args"]["lr"] == 1e-4
    assert data["model"]["args"]["window_sizes"] == [[1, 2], [3, 4]]
    assert data["execution"]["new_key"] == "abc"


def test_override_list_index() -> None:
    """Integer segments index into lists such as a mixture."""
    cfg = {"data": {"train": {"mixture": [{"args": {"a": 1}}, {"args": {"a": 2}}]}}}
    resolved = load(cfg, ["data.train.mixture.1.args.a=5"])
    assert get_path(resolved.data, "data.train.mixture.1.args.a") == 5
    assert get_path(resolved.data, "data.train.mixture.0.args.a") == 1


@pytest.mark.parametrize(
    "text",
    ["no_equals", "=3", "a..b=3", ".a=3", "a.=3"],
)
def test_malformed_overrides(text: str) -> None:
    """An override that is not ``dotted.path=value`` is a ``parse`` error."""
    with pytest.raises(ConfigLoadError) as exc:
        parse_override(text)
    assert exc.value.errors[0].code == "parse"
    assert "--set" in exc.value.errors[0].hint


def test_override_bad_yaml_value() -> None:
    """An override value that is not valid YAML is a ``parse`` error."""
    with pytest.raises(ConfigLoadError) as exc:
        parse_override("model.args.x=[unclosed")
    assert _codes(exc) == [("model.args.x", "parse")]
    assert "Quote" in exc.value.errors[0].hint


def test_override_errors_are_collected() -> None:
    """All bad overrides are reported together."""
    cfg = {"a": {"b": 1}, "lst": [1]}
    with pytest.raises(ConfigLoadError) as exc:
        load(cfg, ["oops", "a.b.c=1", "lst.5=1", "lst.x=1", "extends=x.yaml"])
    assert [err.code for err in exc.value.errors] == ["parse"] * 5
    paths = [err.path for err in exc.value.errors]
    assert paths == ["oops", "a.b.c", "lst.5", "lst.x", "extends"]
    assert "index existing lists" in exc.value.errors[2].hint


# --- like / set --------------------------------------------------------------


def test_like_copies_and_sets(valid_config: dict) -> None:
    """``like: train`` copies the train split and applies ``set`` paths."""
    data = load(valid_config).data["data"]
    assert data["validation"]["dataset"] == "TabularCSV_DataSet"
    assert data["validation"]["args"]["split"] == "holdout"
    assert data["validation"]["args"]["csv_path"] == "table.csv"
    assert "split" not in data["train"]["args"]


def test_overrides_reach_like_splits(valid_config: dict) -> None:
    """Overrides apply before ``like``, so the copied split sees them."""
    data = load(valid_config, ["data.train.args.csv_path=/new.csv"]).data["data"]
    assert data["validation"]["args"]["csv_path"] == "/new.csv"
    assert data["validation"]["args"]["split"] == "holdout"


def test_like_set_into_mixture() -> None:
    """``set`` paths may index into a copied mixture."""
    cfg = {
        "data": {
            "train": {"mixture": [{"weight": 1, "dataset": "D", "args": {"f": "t"}}]},
            "validation": {"like": "train", "set": {"mixture.0.args.f": "v"}},
        }
    }
    data = load(cfg).data["data"]
    assert data["validation"]["mixture"][0]["args"]["f"] == "v"
    assert data["train"]["mixture"][0]["args"]["f"] == "t"


@pytest.mark.parametrize(
    ("validation", "path", "code", "hint"),
    [
        ({"like": "test"}, "data.validation.like", "constraint", "train"),
        ({"like": "validation"}, "data.validation.like", "constraint", "train"),
        (
            {"like": "train", "dataset": "X"},
            "data.validation.dataset",
            "unknown_key",
            "set:",
        ),
        ({"like": "train", "set": [1]}, "data.validation.set", "type", "Example"),
        (
            {"like": "train", "set": {"args.csv_path.x": 1}},
            "data.validation.set.args.csv_path.x",
            "parse",
            "index",
        ),
    ],
)
def test_like_errors(
    valid_config: dict, validation: dict, path: str, code: str, hint: str
) -> None:
    """Bad ``like``/``set`` blocks are reported with paths and hints."""
    valid_config["data"]["validation"] = validation
    with pytest.raises(ConfigLoadError) as exc:
        load(valid_config)
    assert _codes(exc) == [(path, code)]
    assert hint in exc.value.errors[0].hint


# --- helpers -----------------------------------------------------------------


def test_deep_merge_does_not_mutate() -> None:
    """``deep_merge`` returns a new dict and leaves both inputs unchanged."""
    base = {"a": {"b": 1, "c": [1]}}
    overlay = {"a": {"c": [2], "d": 3}}
    merged = deep_merge(base, overlay)
    assert merged == {"a": {"b": 1, "c": [2], "d": 3}}
    assert base == {"a": {"b": 1, "c": [1]}}
    merged["a"]["c"].append(9)
    assert overlay == {"a": {"c": [2], "d": 3}}


def test_get_and_set_path_errors() -> None:
    """Path helpers raise ``KeyError`` naming the failing segment."""
    data = {"a": {"b": [10, 20]}, "s": "text"}
    assert get_path(data, "a.b.1") == 20
    with pytest.raises(KeyError, match="'a.c' does not exist"):
        get_path(data, "a.c")
    with pytest.raises(KeyError, match="not a mapping or list"):
        get_path(data, "s.x")
    with pytest.raises(KeyError, match="not a valid index"):
        set_path(data, "a.b.2", 1)
    with pytest.raises(KeyError, match="not a mapping or list"):
        set_path(data, "s.x", 1)
    set_path(data, "a.b.0", 11)
    set_path(data, "new.deep.key", 1)
    assert data["a"]["b"] == [11, 20]
    assert data["new"] == {"deep": {"key": 1}}
