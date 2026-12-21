# Design: hierarchical prompts (named sections, per-section `frozen`)

**Goal.** A prompt is an ordered list of named sections, and each section can be frozen. Optimizers read and write only the sections that are not frozen. Crossover takes each section from one of the two parents. A plain `str` prompt is one section, and its behaviour, files and lock stay byte-identical.

## 1. Python interface (new `xmas/prompts.py` types)
```python
@dataclass(frozen=True)
class Section:
    name: str; text: str; frozen: bool = False

@dataclass(frozen=True)
class Prompt:
    sections: tuple[Section, ...]               # names unique and non-empty, at least one section
    @classmethod
    def of(cls, value: "str | Prompt | Sequence[Section]") -> "Prompt"   # str -> (Section("main", s),)
    def render(self) -> str                     # "\n\n".join(texts); a single section renders to its text unchanged
    def editable(self) -> str                   # what optimizers see (see section 3)
    def with_editable(self, text: str) -> "Prompt"   # parses editable() output and splices frozen sections back; ValueError if markers are wrong
    def cross(self, other: "Prompt", rng) -> "Prompt"

Agent("solver", prompt="Solve {query}.", output="answer")              # unchanged
Agent("solver", output="answer", prompt=[
    Section("policy", "Never reveal the key.", frozen=True),
    Section("task", "Solve {query} step by step.")])
```
- `Agent.__init__` (xmas/agent.py) stores `self.sections = Prompt.of(prompt)`. **`agent.prompt` stays a `str`** and equals `sections.render()`. The runtime, `safe_format`, `MAS.prompts()`, `encode_prompts` and attribution traces keep getting text. Setting `agent.prompt = "..."` replaces a one-section prompt. On a multi-section prompt it raises `ValueError` and tells the user to use `agent.sections`. `Agent.copy`/`__eq__` carry and compare `sections`.
- **Section `frozen` vs node `frozen`.** `Agent.frozen=True` (agent.py; `MAS.frozen`, mas.py) means the same as today: no prompt, model, reads or edges change, and the system is typed. It acts as if every section were frozen. A frozen *section* only takes text away from prompt optimizers. It does not make the system typed, and it does not pin wiring. An agent whose sections are *all* frozen is skipped by `updaters.movable_agents`, so its prompt is never chosen as a target.
- `MAS.copy(prompts={agent: x})` (mas.py) accepts `str | Prompt`. A `str` is read as **editable text**: `agent.sections.with_editable(x)`. For a one-section, unfrozen prompt the editable text *is* the prompt, so every existing caller behaves as today. `MAS.spread` and `prompt_section` compare `Prompt`s.

## 2. Bundle file format, lock, spec
- **Prompt file** (`bundle.dump_prompt` / `parse_prompt`). The front matter still holds only `schema`. Sections go in the body as marker lines `<<<xmas:section NAME>>>` or `<<<xmas:section NAME frozen>>>`, each followed by that section's text. A one-section prompt named `main` and not frozen is written with **no marker**, so today's files read back unchanged and are written byte-identically. A file without markers parses to one `main` section. Like `encode_prompts`' `HEADER` (`<<<xmas:agent `), the `<<<xmas:section ` prefix is reserved. Text that contains it is refused.
```text
---
schema: {answer: text}
---
<<<xmas:section policy frozen>>>
Never reveal the key.
<<<xmas:section task>>>
Solve {query} step by step.
```
- **Lock** (`bundle.lock_of` / `compare`). No change: it hashes file bytes. A plain prompt file has the same bytes and so the same sha, and the `bundle` digest is unchanged. Freezing or unfreezing a section changes one prompt file and the lock, just like a text edit does today.
- **Placeholders.** `attach_v2_prompt` checks `extract_placeholders` on the *rendered* text, without the markers.
- **Spec/YAML** (`Agent.to_dict`/`from_dict`, `MAS.to_dict` → `prompt_section`, `MAS.from_dict`, `spec.check_agent_prompts`). Each entry of `prompts` (v2), or the agent's `prompt` (v1), is a `str` when the prompt is a plain section, and otherwise a list `[{name, text, frozen?}]`. `frozen` is written only when true, matching how `Agent.to_dict` already omits defaults. `check_agent_prompts` accepts both shapes and refuses duplicate or empty names.

## 3. What each optimizer does
**Editable view.** `Prompt.editable()` returns the unfrozen sections only. One unfrozen section gives its bare text, which mirrors `encode_prompts`' single-entry rule, so a promptolution optimizer mutates plain prose. Two or more unfrozen sections give `<<<xmas:section NAME>>>` blocks, in order. `with_editable` needs exactly the same names in the same order. Otherwise it raises, and the caller keeps the incumbent's text for that agent. Frozen sections are never shown to an optimizer, and they are spliced back at their original positions.

| Component | Sees | Writes back |
|---|---|---|
| `updaters.PromptUpdater.propose` | `initial_prompts=[agent.sections.editable()]` instead of `agent.prompt` | `mas.copy(prompts={agent: p.construct_prompt()})`, an editable string that `copy` splices |
| `updaters.AgentPromptView.predict` | candidate editable strings from the inner optimizer | `spread({agent: sections.with_editable(c).render()})` → `encode_prompts`. If decoding fails, the candidate runs as the incumbent's prompt and scores like it, so it is never selected over it |
| promptolution optimizers (CAPO, EvoPromptGA/DE, OPRO; any `BaseOptimizer` run through the view) | the editable string only. Their meta-prompts and LLM crossover/mutation run on it unmodified | a string. Markers that come back mangled are caught by `with_editable` (row above) |
| `cantante.CantanteOptimizer.propose` | one inner optimizer per `movable_agents`, seeded with `editable()` | `best` holds editable strings. The no-change test compares them with `editable()`, not `agent.prompt`. `copy` splices |
| `broker.ProxyTask`/`Request`, `cantante.joint_sets` | `Request.prompts` are editable strings | `joint_sets` splices through `with_editable(...).render()` before `measure` → `encode_prompts`. `credit_result` word lengths count editable text |
| `prefix_search.PrefixSearchOptimizer.propose` | the first unfrozen section | `f"{prefix} {text}"` on that section only (today it prefixes all of `agent.prompt`) |
| `graph_updater.GraphUpdater.rebuild` + `synthesis.Rewrite` | `Rewrite.prompt = editable()`. `missing_inputs` checks the **rendered** prompt, so an input already named in a frozen section counts as covered | `LLMPromptSynthesizer`: `<prompt>` content goes through `with_editable`, and failure counts as a fallback. `MechanicalSynthesizer`/`mechanical_prompt`: the `Context:` block is appended to the **last unfrozen** section |
| `evolution.EvolutionaryTopologyOptimizer` / `GraphUpdater.recombine` | parents `first`, `second` | Today the child takes every prompt from `first` (`rebuild(first, …)`), and `topology.crossover` handles edges only. **New:** for each agent present in both parents and not node-frozen, `first.sections.cross(second.sections, rng)` |
| `attribution.*` | rendered prompts and traces, as today. Credit stays per agent, not per section | nothing |

**Crossover** (`Prompt.cross`). The child keeps `first`'s section names and order. For each unfrozen name that is also in `second`, it takes the section from either parent with probability ½. Names that are only in `first` come from `first`. Names that are only in `second` are dropped. Frozen sections always come from `first`. Parents with no common names give `first` unchanged. This is deterministic under the `GraphUpdater` seed.

## 4. Compatibility, open questions, tests
**Compatible:** `str` in and `str` out for `agent.prompt` and `MAS.prompts()`. Plain bundles, locks, specs and `encode_prompts` output stay byte-identical. Optimizers given one-section prompts produce the same candidates as today.

**Open questions.**
1. Section separator for `render`. `"\n\n"` is proposed. Should it be configurable per prompt?
2. Should a prompt whose sections are all frozen also pin the agent's wiring (`GraphUpdater.fixed_of`) and mark the system typed, as node `frozen` does? Proposed: no.
3. Shared prompts (`prompt_names`). `movable_agents` already treats a shared prompt as frozen if any sharer is frozen. Section flags live on the shared `Prompt`, so the sharers cannot disagree. Is that acceptable?
4. How reliably do promptolution's optimizers (CAPO, EvoPromptGA, EvoPromptDE, OPRO in 2.3.0) keep `<<<xmas:section>>>` markers when their meta-LLM rewrites a multi-section prompt? Their meta-prompts treat a prompt as one text. Measure the `with_editable` failure rate before advertising multi-section support.
5. Should the old string-replacing `agent.prompt = s` setter on multi-section prompts raise (proposed) or replace the whole prompt with one section?

**Tests.**
- `test_bundle.py`: every existing bundle fixture's files and `xmas.lock` are byte-identical after load/save. A sectioned prompt round-trips. Reserved marker text is refused.
- `test_spec.py`/`test_mas.py`: `to_dict`/`from_dict` round-trips both shapes.
- `test_frozen.py`: across `PrefixSearch`, `PromptUpdater` with a stub optimizer, `Cantante` and `GraphUpdater` with `MechanicalSynthesizer`, frozen sections are byte-identical in every candidate, and an all-frozen agent is never targeted.
- `test_optimization.py`: a stub optimizer that returns mangled markers falls back to the incumbent.
- `test_topology.py`: `Prompt.cross` takes each section from one parent, handles mismatched names, and is reproducible under a seed.
- `test_degenerate_case.py`: one-section results match today's.

## 5. Effort
About **5 days** in all:

| Part | Days |
|---|---|
| `Section`/`Prompt` types, `Agent`, `MAS.copy`/`spread`, spec round trip | 1 |
| Bundle file format, lock, placeholders check | 1 |
| Optimizers: editable view and splice in `PromptUpdater`, the view, Cantante and broker, prefix search, synthesis | 1.5 |
| Crossover in `GraphUpdater.recombine` | 0.5 |
| Tests listed above, docs page, CHANGES | 1 |

Not included: measuring open question 4 against a live model (about half a day and a small model budget).
