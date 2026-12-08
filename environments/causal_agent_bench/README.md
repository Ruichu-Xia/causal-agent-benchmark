# causal-agent-bench

An environment for training and evaluating LLM agents on causal analysis of data. Each task is a simulated causal
world with a known answer. The agent gets 2,000 rows of data and one question, analyzes the data with a sandboxed
`python` tool, and ends its reply with `Answer: <answer>`. Every answer is graded exactly, with reward 1 or 0.

This is the Prime Intellect port of [CausalAgentBench](https://github.com/Ruichu-Xia/causal-agent-benchmark), where
RL training on these tasks raised a 4B model's held-out accuracy from 43% to 63%.

## Quick start

You need a recent [uv](https://docs.astral.sh/uv/) (tested with 0.13; 0.6 is too old) and a Prime Intellect
account. In a new folder:

```bash
uv tool install prime && prime login
uv init --bare && uv venv
prime env install ruichu-xia/causal-agent-bench
uv run vf-run causal-agent-bench -n 20
```

This evaluates the default model on 20 held-out tasks. The model runs on Prime Inference and its code runs in Prime
sandboxes, both billed to your Prime account. To use any OpenAI-compatible API instead, and run the model's code in
local Docker:

```bash
uv run vf-run causal-agent-bench -n 20 -m gpt-4.1-mini \
  --client.base-url https://api.openai.com/v1 --client.api-key-var OPENAI_API_KEY \
  --env.agent.runtime.type docker
```

The first run downloads the 2 MB task file and checks it against a pinned checksum. Each sandbox then spends a few
minutes installing the tool's packages before its rollout starts. Each run writes its traces and scores to
`outputs/`. To work on the environment itself, install it from a clone of the repository with
`uv pip install -e environments/causal_agent_bench`.

## Tasks

The questions follow the four steps of a causal analysis, one step per task.

| Step | Example question | Answer | Chance |
| --- | --- | --- | ---: |
| `independence` | Are X and Y related once Z is held fixed? | Yes / No | 51% |
| `structure` | Does X cause Y, Y cause X, or neither? | A / B / C | 35% |
| `adjustment` | Does regressing Y on X and Z recover X's effect? | Yes / No, or which of two analysts | 46% |
| `effect` | How much does Y change if X rises by one standard deviation? | a number, within 0.10 | 5% |

Chance is the score from giving the same answer to every question, picking whichever answer is correct most often.
Variables are named after real cause-and-effect concepts from [CauseNet](https://causenet.org/), and each world is
built so that neither the data alone nor the names alone are enough to answer.

| Split | Tasks | What differs from training |
| --- | ---: | --- |
| `train` | 4,000 | |
| `iid` | 500 | nothing; new tasks from the same distribution |
| `ood_wording` | 500 | question wording held out of training |
| `ood_size` | 500 | larger graphs, 7 to 8 variables |
| `ood_vocab` | 500 | variable names held out of training |

## The agent

The default harness is `null`, so the agent's only tool is `python`. It runs code in a persistent session with the
data loaded as the pandas DataFrame `df`, along with numpy, pandas, scipy, statsmodels and three helpers:
`partial_corr`, `pc` (the PC algorithm from causal-learn) and `ols`. Each rollout gets 10 tool calls, a call may run
for 20 seconds, and printed output is cut at 2,000 characters.

## Settings and metrics

| Setting | Default | Meaning |
| --- | --- | --- |
| `--env.taskset.split` | `iid` | which split to load |
| `--env.taskset.families` | all four | which question types to load, e.g. `effect structure` |
| `--env.taskset.data` | the release file | URL or local path of the task file |

The model's code needs a container runtime, so the rollout refuses to run as a plain subprocess. The original study
capped each rollout at 8,192 completion tokens over all turns; `--env.agent.max-output-tokens 8192` is the closest
setting. Run `uv run vf-run causal-agent-bench --help` for every option.

| Metric | Meaning |
| --- | --- |
| `correct` | the reward: 1 if the last `Answer:` line is right, else 0 |
| `answered` | 1 if the final reply has an `Answer:` line |
| `tool_calls` | calls of the `python` tool |

## How the answer key is protected

The task file holds every answer and hidden world, and it is public, so the design keeps it out of the agent's reach.

- The file is downloaded and read only on the evaluator. A task's data carries just its prompt and id, and scoring
  looks the answer up by id.
- Task setup writes only the regenerated `data.csv` into the sandbox, so neither the answers nor the worlds are
  ever there.
- The sandbox has no internet access while the agent runs, so the file cannot be fetched from inside it.
- The `python` tool runs the model's code in a separate process as the unprivileged `nobody` user, with memory and
  CPU limits. That process cannot read the tool server's memory or credentials, so it cannot change the call budget
  or reach the rollout's task channel.

## License

Code is Apache-2.0. The task file is derived from CauseNet and is licensed CC BY 4.0
([details](https://github.com/Ruichu-Xia/causal-agent-benchmark/blob/main/data/README.md)).
