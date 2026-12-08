"""The Prime Intellect environment (``environments/causal_agent_bench``) stays faithful to the reference code."""

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from causalagentbench.dataset import world_from_dict
from causalagentbench.sandbox import PythonSession
from causalagentbench.world import simulate

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import export_tasks

ROOT = Path(__file__).resolve().parent.parent
PACKAGE = ROOT / "environments" / "causal_agent_bench" / "causal_agent_bench"
TASKS = [json.loads(line) for line in (ROOT / "data" / "v3_sample.jsonl").read_text(encoding="utf-8").splitlines()]


def _env_module(name: str) -> ModuleType:
    """A module of the environment package, loaded on its own: the package itself needs verifiers."""
    spec = importlib.util.spec_from_file_location(f"causal_agent_bench_{name}", PACKAGE / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


data = _env_module("data")


@pytest.mark.parametrize("name", ["grading.py", "sandbox.py"])
def test_copied_modules_match_the_reference(name):
    """The environment grades and runs code with exactly the reference implementation."""
    assert (PACKAGE / name).read_bytes() == (ROOT / "src" / "causalagentbench" / name).read_bytes()


def test_regenerated_rows_match_the_reference_simulator():
    for task in TASKS:
        world = world_from_dict(task["world"])
        expected = simulate(world.edges, world.weights, world.noise_var, data.ROWS, world.data_seed)
        rows = data.simulate(world.edges, world.weights, world.noise_var, data.ROWS, world.data_seed)
        assert np.array_equal(rows, expected)


def test_data_csv_is_the_file_the_reference_session_reads():
    task = TASKS[0]
    world = world_from_dict(task["world"])
    session = PythonSession(world.data(), world.names)
    try:
        expected = (Path(session.directory) / "data.csv").read_bytes()
    finally:
        session.close()
    assert data.data_csv(export_tasks.export_record("train", task)) == expected


def test_data_csv_rejects_a_world_that_does_not_regenerate():
    record = export_tasks.export_record("train", TASKS[0])
    record["data_seed"] += 1
    with pytest.raises(RuntimeError, match="regenerated data differ"):
        data.data_csv(record)
