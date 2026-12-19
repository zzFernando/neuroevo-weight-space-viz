"""Validate run JSON files against schema/run.schema.json (docs/run-format.md).

The schema is applied with jsonschema (draft 2020-12) and the invariants of section 4.6 with
neuroevo_field.invariant_errors, the checks that `neuroevo-field build` applies to its own
output. The published runs in site/data are checked when that folder exists; the synthetic
fixture is checked always.
"""

import copy
import json
from pathlib import Path

import jsonschema
import pytest

from neuroevo_field import validate_output as _validate

ROOT = Path(__file__).resolve().parent.parent
SCHEMA = json.loads((ROOT / "schema" / "run.schema.json").read_text())
FIXTURE = json.loads((ROOT / "tests" / "fixtures" / "run_v1_1.json").read_text())
DATA = ROOT / "site" / "data"


def test_schema_is_a_valid_draft_2020_12_schema():
    assert SCHEMA["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    jsonschema.Draft202012Validator.check_schema(SCHEMA)


def _legacy(run):
    old = copy.deepcopy(run)
    for key in ("schema_version", "parameters", "provenance", "run", "files"):
        del old[key]
    del old["summary"]["by_window"]
    return old


def test_fixture_is_valid_in_both_versions():
    assert _validate(FIXTURE) == []
    assert _validate(_legacy(FIXTURE)) == []


def _minimized(run):
    """The fixture as a run whose recorded fitness is a loss to be minimised."""
    run = copy.deepcopy(run)
    run["run"]["fitness"]["direction"] = "minimize"
    run["fitness"] = [-f for f in run["fitness"]]
    run["mean_fitness"] = [-f for f in run["mean_fitness"]]
    N = run["N"]
    run["best_fitness"] = [min(run["fitness"][g * N:(g + 1) * N]) for g in range(run["T"])]
    return run


def test_minimized_fitness_keeps_values_and_orders_by_direction():
    run = _minimized(FIXTURE)
    assert _validate(run) == []
    wrong = copy.deepcopy(run)
    N = run["N"]
    wrong["best_fitness"] = [max(run["fitness"][g * N:(g + 1) * N]) for g in range(run["T"])]  # highest loss
    assert any("best_fitness[0]" in e for e in _validate(wrong))
    wrong = copy.deepcopy(run)
    wrong["fitness_rank"] = [1 - r for r in run["fitness_rank"]]  # 1 for the highest loss
    assert any("fitness_rank is lower" in e for e in _validate(wrong))


def _without(key):
    def change(run):
        del run[key]
    return change


def _set(path, value):
    def change(run):
        node = run
        for part in path[:-1]:
            node = node[part]
        node[path[-1]] = value
    return change


@pytest.mark.parametrize(("change", "message"), [
    (_without("provenance"), "'provenance' is a required property"),
    (_without("parameters"), "'parameters' is a required property"),
    (lambda run: run["summary"].pop("by_window"), "'by_window' is a required property"),
    (_set(["schema_version"], "2.0.0"), "does not match"),
    (_set(["schema_version"], 1), "1 is not of type 'string'"),
    (_set(["schema_version"], "1.0.0"), "does not match"),
    (lambda run: run["parameters"]["decimals"].pop("z"), "'z' is a required property"),
    (_set(["T"], "80"), "'80' is not of type 'integer'"),
    (_set(["hid"], 16), "'wq' is a dependency of 'hid'"),
    (_set(["windows", "all", "tier", 0], 4), "4 is not one of [0, 1, 2, 3]"),
    (_set(["windows", "all", "u", 0], None), "null exactly when count is 0"),
    (_set(["z"], [0.0] * 4), "z: length 4, expected 16"),
    (_set(["parent", 0], 0), "generation 0 must be -1"),
    (_set(["summary", "supported_cells"], 3), "summary.supported_cells disagrees"),
    (_set(["summary", "by_window", "late", "supported_cells"], 1), "by_window.late disagrees"),
    (_set(["parameters", "stability", "seed"], 1), "seed_base + seed"),
    (_set(["provenance", "input", "sha256"], "abc"), "does not match"),
    (_set(["run", "fitness", "direction"], "up"), "'up' is not one of ['maximize', 'minimize']"),
    (_set(["run", "data"], "run.npz"), "paths of the manifest"),
    (_set(["files", "weights"], "data/x.w.bin"), "does not match"),
    (_set(["best_fitness", 1], -0.75), "best_fitness[1]"),
])
def test_fixture_corruptions_are_rejected(change, message):
    run = copy.deepcopy(FIXTURE)
    change(run)
    errors = _validate(run)
    assert any(message in e for e in errors), errors


RUN_FILES = sorted(p for p in DATA.glob("*.json") if p.name != "index.json" and not p.name.startswith("data_")) \
    if DATA.is_dir() else []


@pytest.mark.skipif(not RUN_FILES, reason="site/data is not present")
@pytest.mark.parametrize("path", RUN_FILES, ids=lambda p: p.stem)
def test_published_run_is_valid(path):
    run = json.loads(path.read_text())
    assert _validate(run) == []
    # Optional keys of version 1.0.0 follow the run's network and algorithm.
    assert ("parent" in run) == run["algo"].startswith("ga")
    mnist = run["task"].startswith("mnist")
    assert ("hid" in run) == mnist and ("wscale" in run) == (not mnist)
