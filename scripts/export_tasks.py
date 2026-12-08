"""Write the task splits as one gzipped JSONL file for the Prime Intellect environment.

The environment (``environments/causal_agent_bench``) downloads this file on the evaluator. Each line holds one
task: its prompt, its answer and answer format, and the hidden world from which the evaluator regenerates the
2,000 rows. The file is the answer key, so the environment never copies it into the sandbox. Every world is
regenerated here and checked against its stored moments, and the output is byte-reproducible, so its checksum
can be pinned.

    uv run python scripts/export_tasks.py --tasks-dir outputs/dataenv/v3 --out outputs/prime/tasks-v3.jsonl.gz
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
from typing import Any

from causalagentbench.dataset import world_from_dict

SPLITS = {
    "train": "train.jsonl",
    "iid": "iid_test.jsonl",
    "ood_wording": "ood_wording_test.jsonl",
    "ood_size": "ood_size_test.jsonl",
    "ood_vocab": "ood_vocab_test.jsonl",
}
"""Environment split name -> task file of ``scripts/build_tasks.py``."""

WORLD_FIELDS = ("names", "edges", "weights", "noise_var", "data_seed", "data_moments")
"""The parts of a world the environment needs to regenerate its data."""


def export_record(split: str, task: dict[str, Any]) -> dict[str, Any]:
    """The environment's record of one task, after checking that its world regenerates the built data."""
    world_from_dict(task["world"]).data()
    return {
        "id": task["id"],
        "split": split,
        "family": task["family"],
        "kind": task["kind"],
        "answer": task["answer"],
        "tolerance": task["tolerance"],
        "prompt": task["prompt"],
        **{field: task["world"][field] for field in WORLD_FIELDS},
    }


def main() -> None:
    """Export every split to one gzipped JSONL file and print its SHA-256."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tasks-dir", type=Path, required=True, help="directory written by build_tasks.py")
    parser.add_argument("--out", type=Path, required=True, help="output .jsonl.gz file")
    args = parser.parse_args()

    lines = []
    for split, name in SPLITS.items():
        with (args.tasks_dir / name).open(encoding="utf-8") as handle:
            tasks = [json.loads(line) for line in handle]
        lines += [json.dumps(export_record(split, task), separators=(",", ":")) for task in tasks]
        print(f"{split}: {len(tasks)} tasks")
    ids = [json.loads(line)["id"] for line in lines]
    if len(set(ids)) != len(ids):
        raise ValueError("task ids must be unique across splits")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    # A zero mtime and no file name in the header make the output depend on the tasks only.
    with args.out.open("wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as handle:
        handle.write(("\n".join(lines) + "\n").encode("utf-8"))
    print(f"{args.out}: sha256 {hashlib.sha256(args.out.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
