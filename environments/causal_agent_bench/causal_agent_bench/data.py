"""Regenerate a task's data from its hidden world, as ``data.csv``.

This mirrors ``causalagentbench.world.simulate`` and the file that ``causalagentbench.sandbox.PythonSession``
writes, without networkx: each column is its noise plus its parents' weighted columns, added in sorted parent order
with elementwise operations only, so the rows are bit-identical on every platform. The order in which columns are
computed does not change their values. The regenerated rows are checked against the moments the build stored.
"""

from __future__ import annotations

import csv
import io
from collections.abc import Sequence
from typing import Any

import numpy as np

ROWS = 2000
"""Rows of every dataset."""
MOMENT_RTOL, MOMENT_ATOL = 1e-12, 1e-9
"""Tolerance of the moment check; numpy's normal sampler can differ in the last bit between machines."""


def simulate(
    edges: Sequence[Sequence[int]], weights: np.ndarray, noise_var: np.ndarray, n_rows: int, seed: int
) -> np.ndarray:
    """``n_rows`` draws from the linear-Gaussian model with the given edges, weights and noise variances."""
    n = len(noise_var)
    noise = np.random.default_rng(seed).standard_normal((n_rows, n)) * np.sqrt(noise_var)
    parents = [sorted(a for a, b in edges if b == j) for j in range(n)]
    rows = np.zeros((n_rows, n))
    done: set[int] = set()
    while len(done) < n:
        ready = [j for j in range(n) if j not in done and all(p in done for p in parents[j])]
        if not ready:
            raise ValueError("the causal graph has a cycle")
        for j in ready:
            column = noise[:, j].copy()
            for parent in parents[j]:
                column = column + weights[parent, j] * rows[:, parent]
            rows[:, j] = column
            done.add(j)
    return rows


def data_csv(record: dict[str, Any]) -> bytes:
    """The task's ``data.csv``, regenerated from its world and checked against the stored moments."""
    rows = simulate(
        record["edges"], np.array(record["weights"]), np.array(record["noise_var"]), ROWS, record["data_seed"]
    )
    moments = np.concatenate([rows.sum(axis=0), (rows**2).sum(axis=0)])
    if not np.allclose(moments, record["data_moments"], rtol=MOMENT_RTOL, atol=MOMENT_ATOL):
        raise RuntimeError(f"task {record['id']}: regenerated data differ from the data the task was built with")
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer)
    writer.writerow(record["names"])
    writer.writerows(rows.tolist())
    return buffer.getvalue().encode("utf-8")
