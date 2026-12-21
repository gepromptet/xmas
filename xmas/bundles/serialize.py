"""A MAS as a spec: writing it as plain data and a YAML file, and building it back from one."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

from xmas.bundles.spec import validate_spec, validate_typed_spec
from xmas.harnesses.records.health import HealthSettings
from xmas.topologies.edges.edge import dump_edges, parse_edges
from xmas.topologies.edges.predicates import parse_predicate
from xmas.topologies.graph import TYPED_VERSION, agent_names
from xmas.topologies.nodes.agent import Agent
from xmas.topologies.nodes.human import HumanNode
from xmas.topologies.nodes.script import ScriptNode
from xmas.topologies.nodes.subsystem import SubsystemNode
from xmas.values import QUERY_ONLY, parse_type, type_words

if TYPE_CHECKING:  # pragma: no cover
    from collections.abc import Mapping, Sequence

    from promptolution.llms.base_llm import BaseLLM

    from xmas.harnesses.tools import Tool, ToolSource
    from xmas.mas import MAS

__all__ = [
    "agent_spec",
    "callable_specs",
    "check_callables",
    "from_dict",
    "from_typed",
    "from_yaml",
    "health_settings",
    "health_spec",
    "prompt_section",
    "spec_entry",
    "to_dict",
    "to_yaml",
]


def to_dict(mas: MAS) -> dict[str, Any]:
    """Return the plain-data spec for this MAS: prompts, topology and model bindings by name.

    The LLM objects, tools and budget are runtime state, not spec. A
    typed spec is canonical: sections in :data:`~xmas.bundles.spec.TYPED_KEYS`
    order, empty or default sections left out, edges as
    :func:`~xmas.topologies.edges.edge.dump_edges` writes them, prompts in a top-level
    ``prompts`` section, and a ``callables`` entry for every callable a node
    uses.
    """
    if mas.version == 1:
        return {
            "version": 1,
            "agents": [mas.agents[name].to_dict() for name in agent_names(mas.graph)],
            "edges": [[source, target] for source, target in mas.graph.edges],
            "default_model": mas.default_model,
        }
    sections: dict[str, Any] = {
        "agents": [
            spec_entry(mas, name, agent_spec(agent, mas.prompt_names.get(name))) for name, agent in mas.agents.items()
        ],
        "script_nodes": [spec_entry(mas, name, step.to_dict()) for name, step in mas.script_nodes.items()],
        "subsystem_nodes": [spec_entry(mas, name, node.to_dict()) for name, node in mas.subsystem_nodes.items()],
        "human_nodes": [spec_entry(mas, name, human.to_dict()) for name, human in mas.human_nodes.items()],
        "edges": dump_edges(mas.edges),
        "state": {value: {"merge": rule} for value, rule in mas.merges.items()},
        "health": health_spec(mas.health),
        "models": {name: capabilities.to_spec() for name, capabilities in mas.models.items()},
        "callables": callable_specs(mas),
        "default_model": mas.default_model,
        "prompts": prompt_section(mas),
    }
    inputs = {} if mas.inputs == QUERY_ONLY else {"inputs": type_words(mas.inputs)}
    outputs = {"outputs": type_words(mas.outputs)} if mas.outputs else {}
    return {
        "version": 2,
        **inputs,
        **outputs,
        **{key: value for key, value in sections.items() if value not in (None, [], {})},
    }


def spec_entry(mas: MAS, name: str, data: dict[str, Any]) -> dict[str, Any]:
    """Return a node's spec entry with its ``for each`` after the keys that name it and its ``retry`` last."""
    items = list(data.items())
    named = sum(key in ("name", "model", "prompt", "uses", "form") for key in data)
    if name in mas.each:
        items.insert(named, ("for each", mas.each[name].to_spec()))
    if name in mas.retry:
        items.append(("retry", dict(mas.retry[name])))
    return dict(items)


def prompt_section(mas: MAS) -> dict[str, str]:
    """Return the ``prompts`` section: one text per agent, or per shared prompt name.

    Raises:
        ValueError: If agents that share a prompt hold different texts.
    """
    prompts: dict[str, str] = {}
    for name, agent in mas.agents.items():
        key = mas.prompt_names.get(name, name)
        if prompts.setdefault(key, agent.prompt) != agent.prompt:
            raise ValueError(
                f"The agents sharing the prompt {key!r} hold different texts; copy(prompts=...) sets one on all."
            )
    return prompts


def callable_specs(mas: MAS) -> dict[str, dict[str, Any]]:
    """Return the ``callables`` section: every callable a node or an edge condition uses, script nodes' first."""
    index = mas.callables()
    used = [step.uses for step in mas.script_nodes.values()] + [t for agent in mas.agents.values() for t in agent.tools]
    used += sorted({name for edge in mas.edges if edge.when for name, _ in parse_predicate(edge.when).calls()})
    specs: dict[str, dict[str, Any]] = {}
    for name in dict.fromkeys(used):
        item, source = index[name]
        if item.fn is not None:
            module = getattr(item.fn, "__module__", "?")
            entry: dict[str, Any] = {
                "kind": "python",
                "import": f"{module}:{getattr(item.fn, '__qualname__', name)}",
            }
        else:
            entry = {"kind": "mcp"}
            server = getattr(source, "name", None)
            if isinstance(server, str):
                entry["server"] = server
        if item.params:
            entry["params"] = dict(item.params)
        reads = type_words(item.reads)
        if reads:
            entry["reads"] = reads
        entry["writes"] = type_words(item.writes)
        specs[name] = entry
    return specs


def from_dict(
    cls: type[MAS],
    data: dict[str, Any],
    llm: BaseLLM | None = None,
    llms: dict[str, BaseLLM] | None = None,
    tools: Sequence[ToolSource | Tool] = (),
) -> MAS:
    """Rebuild a MAS from a spec.

    A spec with ``version: 2`` is read as a typed spec; any other goes through
    :func:`~xmas.bundles.spec.validate_spec` as a plain spec.

    ``llm``, ``llms`` and ``tools`` resolve the spec's model bindings, the
    agents' tool names and the script nodes' callables.

    Raises:
        ValueError: If the spec is malformed, binds to an unsupplied model,
            or its ``callables`` do not match those supplied.
    """
    if data.get("version") == TYPED_VERSION:
        return from_typed(cls, data, llm=llm, llms=llms, tools=tools)
    spec = validate_spec(data)
    return cls(
        agents=[Agent.from_dict(dict(item)) for item in spec["agents"]],
        edges=[(source, target) for source, target in spec.get("edges", [])],
        llm=llm,
        llms=llms,
        default_model=spec.get("default_model"),
        tools=tools,
    )


def from_typed(
    cls: type[MAS],
    data: dict[str, Any],
    llm: BaseLLM | None,
    llms: dict[str, BaseLLM] | None,
    tools: Sequence[ToolSource | Tool],
) -> MAS:
    """Rebuild a typed MAS and check its ``callables`` against those supplied."""
    spec: dict[str, Any] = dict(validate_typed_spec(data))
    prompts = spec.get("prompts", {})
    entries = [
        *spec.get("agents", []),
        *spec.get("script_nodes", []),
        *spec.get("subsystem_nodes", []),
        *spec.get("human_nodes", []),
    ]
    agents = []
    for item in spec.get("agents", []):
        ((output, output_type),) = item["writes"].items()
        settings = {key: item.get(key) for key in ("tools", "model", "schema")}
        text = prompts[item.get("prompt", item["name"])]
        frozen = item.get("frozen", False)
        agents.append(
            Agent(item["name"], text, output, item.get("reads"), output_type=output_type, frozen=frozen, **settings)
        )
    mas = cls(
        agents=agents,
        edges=parse_edges(spec.get("edges", [])),
        llm=llm,
        llms=llms,
        default_model=spec.get("default_model"),
        tools=tools,
        script_nodes=[
            ScriptNode(
                item["name"], item["uses"], item.get("reads", {}), item.get("writes", {}), item.get("frozen", False)
            )
            for item in spec.get("script_nodes", [])
        ],
        inputs=spec.get("inputs"),
        state=spec.get("state"),
        version=2,
        subsystem_nodes=[
            SubsystemNode(
                item["name"],
                from_typed(
                    cls, item["system"], (llms or {}).get(item["system"].get("default_model"), llm), llms, tools
                ),
                item["reads"],
                item["writes"],
                item.get("frozen", False),
            )
            for item in spec.get("subsystem_nodes", [])
        ],
        health=health_settings(spec["health"]) if "health" in spec else None,
        each={item["name"]: item["for each"] for item in entries if "for each" in item},
        outputs=spec.get("outputs"),
        retry={item["name"]: item["retry"] for item in entries if "retry" in item},
        prompt_names={item["name"]: item["prompt"] for item in spec.get("agents", []) if "prompt" in item},
        models=spec.get("models"),
        human_nodes=[HumanNode.from_dict(item) for item in spec.get("human_nodes", [])],
    )
    check_callables(mas, spec.get("callables", {}))
    return mas


def check_callables(mas: MAS, declared: Mapping[str, Mapping[str, Any]]) -> None:
    """Check a spec's ``callables`` section against the callables this system resolved.

    Raises:
        ValueError: Listing each callable the spec names that no node uses,
            or whose reads or writes differ from the supplied callable's.
    """
    actual = callable_specs(mas)
    problems = []
    for name, entry in declared.items():
        if name not in actual:
            problems.append(f"callables lists {name!r}, which no node uses")
            continue
        for key in ("reads", "writes"):
            want = {value: str(parse_type(word)) for value, word in entry.get(key, {}).items()}
            got = actual[name].get(key, {})
            if want != got:
                problems.append(f"callable {name!r} {key} {want} in the spec, but the one supplied {key} {got}")
    if problems:
        lines = "\n".join(f"- {problem}" for problem in problems)
        raise ValueError(f"The spec's callables do not match the callables supplied:\n{lines}")


def to_yaml(mas: MAS, path: str | Path) -> None:
    """Write the spec to a YAML file.

    Raises:
        ValueError: For a typed system, which :meth:`~xmas.mas.MAS.save` writes as a
            ``.mas`` bundle; :meth:`~xmas.mas.MAS.to_dict` gives its spec.
    """
    if mas.version == TYPED_VERSION:
        raise ValueError(
            "A typed system is not saved as one YAML file: it is saved as the .mas bundle "
            "(name.mas/): save(path) writes it; to_dict() gives its spec."
        )
    Path(path).write_text(
        yaml.safe_dump(to_dict(mas), sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )


def from_yaml(
    cls: type[MAS],
    path: str | Path,
    llm: BaseLLM | None = None,
    llms: dict[str, BaseLLM] | None = None,
    tools: Sequence[ToolSource | Tool] = (),
) -> MAS:
    """Read a MAS spec from a YAML file, as :func:`from_dict` reads it."""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return from_dict(cls, data, llm=llm, llms=llms, tools=tools)


def agent_spec(agent: Agent, prompt: str | None) -> dict[str, Any]:
    """Return one agent's typed entry, defaults left out; its prompt text goes to ``prompts``.

    ``prompt`` names a shared prompt; ``reads`` is a list unless a placeholder reads another name.
    """
    data: dict[str, Any] = {"name": agent.name}
    if agent.model is not None:
        data["model"] = agent.model
    if prompt is not None:
        data["prompt"] = prompt
    if agent.reads != {"query": "query"}:
        data["reads"] = dict(agent.reads) if agent.renamed else list(agent.reads)
    data["writes"] = {agent.output: str(parse_type(agent.output_type))}
    if agent.tools:
        data["tools"] = list(agent.tools)
    if agent.schema is not None:
        data["schema"] = deepcopy(agent.schema)
    if agent.frozen:
        data["frozen"] = True
    return data


def health_spec(settings: HealthSettings | None) -> dict[str, Any]:
    """Return the health settings that differ from the defaults, as a spec writes them."""
    if settings is None:
        return {}
    default = HealthSettings()
    return {
        name: list(value) if isinstance(value, tuple) else value
        for name in ("length_factor", "min_samples", "leak")
        if (value := getattr(settings, name)) != getattr(default, name)
    }


def health_settings(spec: Mapping[str, Any]) -> HealthSettings:
    """Read a spec's ``health`` section."""
    data: dict[str, Any] = {name: tuple(value) if name == "leak" else value for name, value in spec.items()}
    return HealthSettings(**data)
