"""CausalAgentBench: answer one causal question about a dataset, analyzing it with a sandboxed ``python`` tool.

Each task is a simulated causal world with a known answer. The agent sees 2,000 rows as the DataFrame ``df`` and one
question, calls the ``python`` tool up to ten times, and ends its reply with "Answer: <answer>", which is graded 1
or 0. The default harness is ``null``, so ``python`` is the agent's only tool.

The task file is the answer key, so it stays on the evaluator. Task data carries only the prompt and the task's id;
task setup writes just the regenerated ``data.csv`` into the sandbox, and scoring looks the answer up by id. The
sandbox has no internet access while the agent runs, so the public task file cannot be fetched from inside it.
"""

from __future__ import annotations

import functools
import gzip
import hashlib
import json
import os
import tempfile
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Literal

import verifiers.v1 as vf
from pydantic import Field

from causal_agent_bench.data import data_csv
from causal_agent_bench.grading import NUMBER_TOLERANCE, final_answer, grade
from causal_agent_bench.tools import DATA_PATH, MAX_TOOL_CALLS, PythonToolset, ToolState

DATA_URL = "https://github.com/Ruichu-Xia/causal-agent-benchmark/releases/download/tasks-v3/tasks-v3.jsonl.gz"
DATA_SHA256 = "1765747da92fa1f617a7359e85aec5fe01b280168e3b859d11f6f6c85e118e42"
"""The task file of ``scripts/export_tasks.py``: 4,000 training tasks and four 500-task test splits."""
CACHE = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "causal-agent-bench"

Split = Literal["train", "iid", "ood_wording", "ood_size", "ood_vocab"]
Family = Literal["independence", "structure", "adjustment", "effect"]


def _local(source: str) -> Path:
    """A local copy of the task file: ``source`` itself if it is a path, else a cached download."""
    if not source.startswith(("https://", "http://")):
        return Path(source)
    path = CACHE / f"{hashlib.sha256(source.encode()).hexdigest()[:16]}.jsonl.gz"
    if not path.exists():
        with urllib.request.urlopen(source, timeout=120) as response:
            content = response.read()
        if source == DATA_URL and hashlib.sha256(content).hexdigest() != DATA_SHA256:
            raise ValueError(f"the task file at {source} does not match its pinned checksum")
        CACHE.mkdir(parents=True, exist_ok=True)
        # Write and rename, so concurrent loaders never read a partial file.
        with tempfile.NamedTemporaryFile(dir=CACHE, delete=False) as handle:
            handle.write(content)
        os.replace(handle.name, path)
    return path


@functools.cache
def records(source: str) -> dict[str, dict[str, Any]]:
    """The task file's records by task id; each holds the prompt, the answer and the hidden world."""
    with gzip.open(_local(source), "rt", encoding="utf-8") as handle:
        return {record["id"]: record for record in map(json.loads, handle)}


class CausalData(vf.TaskData):
    """What the agent's side may see: the prompt, and where to look the task up for scoring."""

    source: str
    """The task file; the answer and hidden world are looked up there by ``id``, on the evaluator only."""
    split: str
    family: str


class CausalTaskConfig(vf.TaskConfig):
    """Per-task settings."""

    tools: vf.ToolsetConfig = vf.ToolsetConfig(colocated=True)
    """The ``python`` tool runs inside the agent's sandbox, where task setup wrote the data."""


class CausalTask(vf.Task[CausalData, ToolState, CausalTaskConfig]):
    """One question about one simulated dataset, graded against the hidden world's answer."""

    NEEDS_CONTAINER = True  # The model's code runs in the sandbox.

    @classmethod
    def toolsets(cls, config: CausalTaskConfig) -> list[vf.Toolset]:
        """The rollout's own ``python`` tool server."""
        return [PythonToolset(config.tools)]

    @property
    def key(self) -> str:
        """The task's id, stable across selections and runs."""
        return str(self.data.id)

    @property
    def record(self) -> dict[str, Any]:
        """This task's record in the task file, with its answer and hidden world."""
        return records(self.data.source)[str(self.data.id)]

    async def setup(self, runtime: vf.Runtime) -> None:
        """Write the regenerated data where the ``python`` tool loads it."""
        await runtime.write(DATA_PATH, data_csv(self.record))

    @vf.stop
    async def turn_limit(self, trace: vf.Trace) -> bool:
        """End a rollout that keeps calling the tool after its budget: one reply per call, then one to answer."""
        return trace.num_turns > MAX_TOOL_CALLS + 1

    @vf.metric
    async def answered(self, trace: vf.Trace) -> float:
        """1.0 if the final reply has an "Answer:" line."""
        return float(final_answer(trace.last_reply) is not None)

    @vf.metric
    async def tool_calls(self, trace: vf.Trace) -> float:
        """Calls of the ``python`` tool."""
        return float(trace.state.calls)

    @vf.reward
    async def correct(self, trace: vf.Trace) -> float:
        """1.0 if the final reply's last "Answer:" line matches the answer, else 0.0."""
        record = self.record
        return grade(record["kind"], record["answer"], trace.last_reply, record["tolerance"] or NUMBER_TOLERANCE)

    async def validate(self, runtime: vf.Runtime) -> bool:
        """The sandbox holds the task's data, and the reference answer as a final line scores 1."""
        record = self.record
        written = await runtime.read(DATA_PATH, max_bytes=16 * 1024 * 1024)
        reply = f"Answer: {record['answer']}"
        tolerance = record["tolerance"] or NUMBER_TOLERANCE
        return written == data_csv(record) and grade(record["kind"], record["answer"], reply, tolerance) == 1.0


class CausalAgentBenchConfig(vf.TasksetConfig):
    """Which tasks to load."""

    split: Split = "iid"
    """``train``, or a 500-task test split: ``iid`` (as training), ``ood_wording`` (new question wording),
    ``ood_size`` (7-8 variables), ``ood_vocab`` (unseen variable names)."""
    families: list[Family] = Field(default_factory=lambda: ["independence", "structure", "adjustment", "effect"])
    """Question types: test a relationship, find its direction, choose the controls, estimate the effect."""
    data: str = DATA_URL
    """URL or local path of the task file."""
    task: CausalTaskConfig = CausalTaskConfig()


class CausalAgentBenchTaskset(vf.Taskset[CausalTask, CausalAgentBenchConfig]):
    """The tasks of one split, in the task file's order."""

    def load(self) -> Iterator[CausalTask]:
        """Yield the split's tasks of the chosen families."""
        for record in records(self.config.data).values():
            if record["split"] == self.config.split and record["family"] in self.config.families:
                data = CausalData(
                    id=record["id"],
                    prompt=record["prompt"],
                    source=self.config.data,
                    split=record["split"],
                    family=record["family"],
                    network=vf.NetworkPolicyConfig(allow=[]),
                )
                yield CausalTask(data, self.config.task)


class CausalAgentBenchEnvConfig(vf.SingleAgentEnvConfig):
    """One agent, in the ``null`` harness unless overridden."""

    agent: vf.AgentConfig = vf.AgentConfig(harness={"id": "null"})


class CausalAgentBenchEnv(vf.Env[CausalAgentBenchEnvConfig]):
    """One agent per task; with the ``null`` harness, ``python`` is its only tool."""

    async def run(self, task: vf.Task, agents: vf.Agents) -> None:
        """Run the agent once on the task."""
        await agents.agent.run(task)
