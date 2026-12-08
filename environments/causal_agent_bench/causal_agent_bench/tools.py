"""The ``python`` tool: a persistent Python session over the task's data, served to the agent over MCP.

The server runs inside the agent's sandbox (a colocated tool server). Task setup has already written ``data.csv``
to ``DATA_PATH``; the session copies it into a fresh directory and runs the model's code there in a separate worker
process as the ``nobody`` user (``sandbox.PythonSession``). The worker cannot read this server's environment, which
holds the credential for the rollout's task channel, so the server must start as root. Each rollout gets
``MAX_TOOL_CALLS`` calls; the count is kept here and mirrored to the rollout state for the ``tool_calls`` metric.
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path

import verifiers.v1 as vf

from causal_agent_bench.sandbox import PythonSession

DATA_PATH = "/tmp/causal-agent-bench/data.csv"
"""Where task setup writes the data in the sandbox; the session's working copy keeps the name ``data.csv``."""
MAX_TOOL_CALLS = 10
"""Tool calls per rollout."""


class ToolState(vf.State):
    """Per-rollout state shared with the task."""

    calls: int = 0


class PythonToolset(vf.Toolset[vf.ToolsetConfig, ToolState]):
    """One ``python`` tool backed by a persistent session over the task's data."""

    TOOL_PREFIX = None  # The prompts call it "the python tool".

    async def setup_task(self, task: vf.TaskData) -> None:
        """Start the rollout's Python session over the data written by task setup."""
        if os.geteuid() != 0:
            raise RuntimeError("the python tool must start as root to run model code as an unprivileged user")
        self._session = PythonSession.from_files([Path(DATA_PATH)])
        self._calls = 0
        self._lock = asyncio.Lock()

    @vf.tool
    async def python(self, code: str) -> str:
        """Run Python code in a persistent session where the pandas DataFrame `df` holds the data.

        Variables persist between calls. Printed output is returned, and so is the value of a final expression.

        Args:
            code: Python source code to run.
        """
        # The lock serializes parallel calls: they share one worker process and one call budget.
        async with self._lock:
            if self._calls >= MAX_TOOL_CALLS:
                raise ValueError("Tool budget exhausted. Give your final answer now.")
            self._calls += 1
            self.state.calls = self._calls
            left = MAX_TOOL_CALLS - self._calls
            output = await asyncio.to_thread(self._session.run, code)
        return f"{output}\n[{left} of {MAX_TOOL_CALLS} tool calls left]"


if __name__ == "__main__":
    PythonToolset.run()
