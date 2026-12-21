# xmas 🎄

[![CI](https://github.com/gepromptet/xmas/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/gepromptet/xmas/actions/workflows/ci.yml)

**xmas** (**eXtreme Multi-Agentic Systems**) is a Python framework for building, running, and systematically optimizing multi-agent systems. Built on peer-reviewed research in prompt and agentic optimization, xmas is aimed at replacing fragile hand-wired pipelines with multi-agent workflows that are verifiable before they run, bounded in cost while they execute, and end-to-end optimizable against your task metrics.

## ✨ Features

- **Static Wiring Verification:** Checks value types, conditional/loop/race edges, and model media capabilities before making the first model call.
- **Research-Backed Optimization:** Integrates natively with [promptolution](https://github.com/gepromptet/promptolution) so every `MAS` acts as a predictor whose per-agent prompts (`CantanteOptimizer`) and graph structure (`EvolutionaryTopologyOptimizer`) can be optimized directly on a task.
- **Budgets, Tracing & Durable Execution:** Tracks per-visit tokens, latency, cost, and typed errors under configurable `Budget` caps, with SQLite-backed durable pauses for human-in-the-loop workflows.
- **Portable `.mas` Bundles:** Packages graph specs, prompts, callable references, and SHA-256 lockfiles into reproducible, shareable snapshots free of secrets or hardcoded endpoints.

## 🎁 Installation

```bash
pip install extreme-mas
```

Import the package as `xmas` (this also installs the `xmas` CLI). For tools served over MCP, install the optional extra:

```bash
pip install "extreme-mas[mcp]"
```

xmas runs on Python 3.12 and newer. On 3.13 and newer, pip refuses promptolution, which still declares `<3.13`: install with `uv pip install extreme-mas`, or with `pip install --ignore-requires-python extreme-mas`.

`APILLM` targets any OpenAI-compatible endpoint and reads `XMAS_BASE_URL` and `XMAS_API_KEY` from the environment (or `~/.config/xmas/config.toml`).

## 🚀 Quickstart

A **plain** system connects `Agent` nodes with plain edges and text values. Adding a `ScriptNode`, typed outputs, conditional/loop edges, `ForEach` chains, `SubsystemNode`, or `HumanNode` makes it a **typed** system, which is statically checked before any model call.

```python
from xmas import MAS, APILLM, Agent, ScriptNode, tool


@tool
def count_words(draft: str) -> int:
    """Count the words of a draft."""
    return len(draft.split())


llm = APILLM(model="llama-3.1-8b")  # reads XMAS_BASE_URL and XMAS_API_KEY

writer = Agent("writer", prompt="Write a short answer to: {query}", output="draft")
judge = Agent(
    "judge",
    prompt="Question: {query}\nDraft ({count_words} words): {draft}\nJudge the draft.",
    inputs=["query", "draft", "count_words"],
    output="verdict",
    output_type="json",
    schema={"fits": {"type": "bool", "means": "answers the question in under 50 words"}},
)

mas = MAS(
    [writer, judge],
    script_nodes=[ScriptNode("count", uses="count_words")],
    edges=[("writer", "count"), ("count", "judge")],
    tools=[count_words],
    llm=llm,
)

trace = mas.run("Why is the sky blue?")
print(trace.output)
print([(r.agent, r.kind) for r in trace.records])
```

Runs are logged to `~/.local/share/xmas/runs.sqlite` by default; pass `store=":memory:"` or set `XMAS_RUNS=:memory:` to opt out.

## 📦 Bundles (`.mas`)

A `.mas` bundle is a portable, versionable snapshot of a system saved as a folder (`mas.save("team.mas")`) or a single zip archive (`zipped=True`). It stores the graph spec (`xmas.yaml`), callable references (`callables.yaml`), one plain-text Markdown file per prompt (`prompts/`), optional subsystems and warm-up examples, and an `xmas.lock` file containing SHA-256 checksums of every file and Python callable source.

Bundles never contain endpoints, API keys, or run logs. Models and tool servers resolve at load time from your environment or config file. `MAS.load()` defaults to `trust=False` (accepting only already-imported `@tool` callables, with zip path and 64 MiB size guards), and `verify()` checks lock checksums (level 0), static wiring with no model calls (level 1), or warm-up examples under a budget (level 2). From the shell, `xmas check` loads a bundle and checks it with no model call, `xmas verify` runs these levels, and `xmas run` runs the system.

## ❄️ Optimization

`xmas` builds directly on peer-reviewed research in prompt optimization, credit attribution, and agentic systems ([EACL 2026](https://aclanthology.org/2026.eacl-demo.21/), [arXiv:2504.16005](https://arxiv.org/abs/2504.16005), [arXiv:2605.13295](https://arxiv.org/abs/2605.13295), [arXiv:2610.29292](https://arxiv.org/abs/2610.29292)).

`MAS` subclasses `promptolution`'s `BasePredictor` and `MASTask` subclasses `BaseTask`, so single-agent systems work with any promptolution optimizer unchanged. For multi-agent systems, `xmas.optimizers` provides `CantanteOptimizer` with `ContrastiveAttributor` (from [CANTANTE](https://arxiv.org/abs/2605.13295)) to attribute task reward per agent and optimize all prompts jointly, and `EvolutionaryTopologyOptimizer` to search graph wiring within a `TopologyBudget` while respecting `frozen=True` nodes and static checks.

## 🔗 Links

- **Documentation:** [github.com/gepromptet/xmas/tree/main/docs](https://github.com/gepromptet/xmas/tree/main/docs)
- **Changelog:** [CHANGES.md](https://github.com/gepromptet/xmas/blob/main/CHANGES.md)
- **Contributing:** [CONTRIBUTING.md](https://github.com/gepromptet/xmas/blob/main/CONTRIBUTING.md)
- **License:** [Apache-2.0](https://github.com/gepromptet/xmas/blob/main/LICENSE)

## 📜 Citation

If you use xmas in your research, please cite:

```bibtex
@misc{zehle2026cantante,
  title={CANTANTE: Optimizing Agentic Systems via Contrastive Credit Attribution},
  author={Zehle, Tom},
  year={2026},
  eprint={2605.13295},
  archivePrefix={arXiv}
}
```
