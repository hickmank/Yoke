"""Tests for the catalog, the JSON Schema, and default filling.

These cover :func:`yoke.config.catalog` (the discovery API),
:func:`yoke.config.json_schema`, and :func:`yoke.config.resolve`.
"""

import json

import pytest

from yoke.config import catalog, json_schema, load, registry, resolve, validate
from yoke.config.catalog import param_docs


def _component(kind: str, name: str) -> dict:
    """Return one component's catalog description.

    Args:
        kind (str): Registry kind.
        name (str): Component name.

    Returns:
        dict: The description.
    """
    (described,) = catalog(kind, name)["components"][kind]
    return described


def _param(described: dict, name: str) -> dict:
    """Return one parameter of a catalog description.

    Args:
        described (dict): A component description.
        name (str): Parameter name.

    Returns:
        dict: The parameter description.
    """
    return next(p for p in described["params"] if p["name"] == name)


# --- catalog -------------------------------------------------------------------


def test_catalog_is_json_and_complete() -> None:
    """The full catalog serializes to JSON and lists every registered name."""
    full = catalog()
    json.dumps(full)
    for kind, entries in registry.REGISTRY.items():
        assert [c["name"] for c in full["components"][kind]] == list(entries)
    assert set(full["contracts"]) == set(registry.CONTRACTS)
    assert full["constants"]["THERMO_KINDS"] == ["density", "energy", "pressure"]


def test_catalog_filters() -> None:
    """``kind`` and ``name`` filter the components; unknown kinds raise."""
    assert list(catalog("loss")["components"]) == ["loss"]
    assert catalog("loss", "Nope")["components"] == {"loss": []}
    assert [c["kind"] for c in catalog(name="AdamW")["components"]["optimizer"]] == [
        "optimizer"
    ]
    with pytest.raises(ValueError, match="Unknown kind 'losses'"):
        catalog("losses")


def test_catalog_params() -> None:
    """Parameters carry types, defaults or required flags, and docstring text."""
    vit = _component("model", "LodeRunnerViT")
    assert _param(vit, "default_vars") == {
        "name": "default_vars",
        "type": "list[str]",
        "required": True,
        "doc": "List of default variables to be used for training.",
    }
    image_size = _param(vit, "image_size")
    assert image_size["type"] == "tuple[int, int]"  # from the adapter
    assert image_size["default"] == [1120, 800]
    assert "num_attention_heads" in _param(vit, "embed_dim")["doc"]
    assert vit["family"] == "loderunner"
    assert "train_DDP_loderunner_multidataset_epoch" in vit["epoch_fns"]
    assert any("head sizes" in c for c in vit["constraints"])


def test_catalog_hides_supplied_and_excluded() -> None:
    """Yoke-supplied and hidden args are not offered as parameters."""
    adamw = _component("optimizer", "AdamW")
    names = [p["name"] for p in adamw["params"]]
    assert "params" not in names and "fused" not in names
    assert adamw["supplied_by_yoke"] == ["params"]
    assert _param(adamw, "betas")["default"] == [0.9, 0.999]


def test_catalog_dataset_and_loss() -> None:
    """Datasets show their contract and series args; losses their shapes."""
    cyl = _component("dataset", "CYL_2frame_canonical_DataSet")
    assert cyl["contract"] == "loderunner 2-frame varchan"
    assert cyl["epoch_fns"] == ["train_DDP_loderunner_multidataset_epoch"]
    assert _param(cyl, "file_prefix_list")["accepts_series"] is True
    lsc = _component("dataset", "LSC_rho2rho_temporal_DataSet")
    assert _param(lsc, "hydro_fields")["default"][0] == "density_case"
    lp = _component("loss", "LpLoss")
    assert lp["output_shapes"]["none"] == "(B,C)"


def test_catalog_epoch_variants() -> None:
    """Epoch functions list each variant with its partners."""
    epoch = _component("epoch_fn", "train_DDP_loderunner_epoch")
    assert epoch["selector"] == "dataset"
    assert epoch["supports_ema"] is True
    lp = next(v for v in epoch["variants"] if v["key"] == "pli_2frame_lp")
    assert lp["contract"] == "loderunner 2-frame"
    assert lp["datasets"] == ["LSC_rho2rho_temporal_2frame_DataSet"]
    assert lp["models"] == ["LodeRunnerViT"]
    assert lp["losses"] == ["LpLoss (reduction: none)"]
    assert lp["requires"] == ["channel_map"]
    names = [p["name"] for p in epoch["params"]]
    assert names == ["dataset", "channel_map"]


def test_param_docs_parsing() -> None:
    """Google-style ``Args:`` entries, including continuation lines, are read."""

    def sample(a: int, b: str = "x") -> None:
        """Do something.

        Args:
            a (int): First line
                continues here.
            b (str): Second.

        Returns:
            None: Nothing.
        """

    assert param_docs(sample) == {"a": "First line continues here.", "b": "Second."}
    assert param_docs(lambda: None) == {}


# --- JSON Schema ---------------------------------------------------------------


def test_json_schema_shape() -> None:
    """The schema is JSON, names every component, and types their args."""
    schema = json_schema()
    json.dumps(schema)
    assert schema["$schema"].endswith("2020-12/schema")
    assert schema["required"] == ["yoke_config", "data", "model", "loss", "training"]
    assert "extends" in schema["properties"]
    model = schema["properties"]["model"]
    assert model["properties"]["name"]["enum"] == registry.names("model")
    for kind, entries in registry.REGISTRY.items():
        for name in entries:
            assert f"{kind}.{name}" in schema["$defs"]


def test_json_schema_component_args() -> None:
    """Per-component args have types, requirements, and directive options."""
    defs = json_schema()["$defs"]
    vit = defs["model.LodeRunnerViT"]
    assert vit["required"] == ["default_vars"]
    assert vit["additionalProperties"] is False
    image_size = vit["properties"]["image_size"]["anyOf"][0]
    assert image_size["prefixItems"] == [{"type": "integer"}] * 2
    cyl = defs["dataset.CYL_2frame_canonical_DataSet"]
    refs = cyl["properties"]["file_prefix_list"]["anyOf"]
    assert {"$ref": "#/$defs/series"} in refs
    assert defs["const"]["properties"]["const"]["enum"] == sorted(registry.CONSTANTS)
    epoch = defs["epoch_fn.train_DDP_loderunner_epoch"]
    assert list(epoch["properties"]) == ["dataset", "channel_map"]


def test_json_schema_name_switch() -> None:
    """``if name == X then args: $defs/kind.X`` ties args to the chosen name."""
    loss = json_schema()["properties"]["loss"]
    clause = next(
        c for c in loss["allOf"] if c["if"]["properties"]["name"]["const"] == "LpLoss"
    )
    assert clause["then"]["properties"]["args"] == {"$ref": "#/$defs/loss.LpLoss"}


# --- resolve -------------------------------------------------------------------


def test_resolve_fills_defaults(varchan_config: dict) -> None:
    """Structural and signature defaults are filled; the input is unchanged."""
    loaded = load(varchan_config)
    before = loaded.to_yaml()
    data = resolve(loaded).data
    assert loaded.to_yaml() == before
    assert data["training"]["epochs"]["cycle"] == 10
    assert data["training"]["ema"] == {
        "max_decay": 0.9999,
        "update_after_step": 1000,
        "inv_gamma": 1.0,
        "power": pytest.approx(2.0 / 3.0),
    }
    assert data["training"]["scheduler"]["args"]["min_fraction"] == 0.5
    assert data["training"]["optimizer"]["args"]["betas"] == [0.9, 0.999]
    assert data["model"]["args"]["num_layers"] == 6
    assert data["model"]["args"]["default_vars"] == {"const": "CANONICAL_FIELDS"}
    member = data["data"]["train"]["mixture"][0]["args"]
    assert member["half_image"] is True
    assert member["file_prefix_list"] == {"series": ["cx_id00001", "cx_id00002"]}
    assert data["data"]["train"]["length"] == 1000000
    assert data["training"]["epoch_args"] == {}


def test_resolve_is_idempotent_and_valid(
    valid_config: dict, varchan_config: dict
) -> None:
    """Resolving twice changes nothing, and resolved configs still validate."""
    for cfg in (valid_config, varchan_config):
        once = resolve(load(cfg))
        assert resolve(once).data == once.data
        assert validate(once) == []


def test_resolve_leaves_unknowns_and_pretrained(varchan_config: dict) -> None:
    """Unknown names and ``from_pretrained`` args are left as written."""
    varchan_config["model"] = {
        "name": "LodeRunnerViT",
        "args": "from_pretrained",
        "init": {"pretrained": "m.pth"},
    }
    varchan_config["loss"] = {"name": "NoSuchLoss", "args": {"x": 1}}
    data = resolve(load(varchan_config)).data
    assert data["model"]["args"] == "from_pretrained"
    assert data["loss"]["args"] == {"x": 1}


def test_resolve_defaults_for_minimal_blocks(valid_config: dict) -> None:
    """Absent optional blocks get their defaults."""
    del valid_config["execution"]
    for key in ("scheduler", "ema", "grad_clip"):
        del valid_config["training"][key]
    data = resolve(load(valid_config)).data
    assert data["execution"] == {"device_type": "cuda", "num_workers": 0}
    assert data["training"]["scheduler"] is None
    assert data["training"]["grad_clip"] is None
    assert data["data"]["validation"]["args"]["n_folds"] == 5
