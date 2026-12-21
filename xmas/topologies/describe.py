"""A MAS described: as plain data for drawing and naming it, and as the structure its compiled graph depends on."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from copy import deepcopy
from typing import TYPE_CHECKING, Any

from xmas.topologies.check import script_maps
from xmas.topologies.edges.edge import Edge, EdgeKind
from xmas.topologies.graph import CONTINUE_MARKER, END, START, back_edges, join_nodes
from xmas.topologies.nodes.agent import Agent
from xmas.topologies.nodes.human import HumanNode
from xmas.topologies.nodes.subsystem import SubsystemNode
from xmas.values import TEXT, parse_type, type_words

if TYPE_CHECKING:  # pragma: no cover
    from collections.abc import Iterable

    from xmas.mas import MAS
    from xmas.topologies.nodes.script import ScriptNode

__all__ = [
    "canonical",
    "describe",
    "describe_edge",
    "describe_node",
    "node_settings",
    "structure",
]


def describe(mas: MAS) -> dict[str, Any]:
    """Return the system as plain data, for drawing it and naming it; see :meth:`xmas.mas.MAS.describe`."""
    declared = {(edge.source, edge.target): edge for edge in mas.edges}
    loops = back_edges(mas.graph) if mas.info is None else set()
    wiring = [pair for pair in mas.graph.edges if pair not in declared]
    # Wiring from START first, then the declared edges in their order, then wiring to END.
    ordered = sorted([*declared, *wiring], key=lambda pair: (pair[0] != START) + (pair[1] == END))
    if mas.info is not None:
        joins = {name: join.kind for name, join in mas.info.joins.items()}
    else:
        joins = dict.fromkeys(sorted(join_nodes(mas.graph)), "join")
    description: dict[str, Any] = {
        "version": mas.version,
        "inputs": type_words(mas.inputs),
        "nodes": [describe_node(mas, name, node) for name, node in mas.nodes.items()],
        "edges": [describe_edge(mas, pair, declared.get(pair), loop=pair in loops) for pair in ordered],
        "joins": joins,
    }
    if mas.outputs:
        description["outputs"] = type_words(mas.outputs)
    chains = mas.info.chains if mas.info is not None else {}
    if chains:
        description["groups"] = [
            {"name": head, "for each": str(chain.each), "nodes": [n for n in mas.nodes if n in chain.nodes]}
            | chain.each.options
            for head, chain in chains.items()
        ]
    canonical = json.dumps(description, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    if mas.models:
        description["models"] = {name: capabilities.to_spec() for name, capabilities in mas.models.items()}
    description["id"] = "sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return description


def describe_node(mas: MAS, name: str, node: Agent | ScriptNode | SubsystemNode | HumanNode) -> dict[str, Any]:
    """Return one node of :func:`describe`."""
    info = mas.info
    chain = next((c for c in info.chains.values() if name in c.nodes), None) if info is not None else None
    types = chain.system.checked().types if chain is not None else info.types if info is not None else {}

    def typed(names: Iterable[str]) -> dict[str, str]:
        return {name: str(types.get(name, TEXT)) for name in names}

    if isinstance(node, Agent):
        entry: dict[str, Any] = {
            "name": name,
            "kind": "agent",
            "model": node.model if node.model is not None else mas.default_model,
            "reads": typed(node.inputs),
            "writes": {node.output: str(parse_type(node.output_type))},
            "tools": list(node.tools),
            "frozen": node.frozen,
        }
        if node.schema is not None:
            entry["schema"] = deepcopy(node.schema)
    elif isinstance(node, HumanNode):
        entry = {"name": name, "kind": "human", "form": node.form, "reads": typed(node.reads.values())}
        entry["writes"] = typed(node.written)
        if node.timeout_s is not None:
            entry["timeout_s"] = node.timeout_s
    elif isinstance(node, SubsystemNode):
        entry = {"name": name, "kind": "subsystem", "reads": typed(node.reads.values())}
        entry.update(writes=typed(node.writes.values()), system=node.system.describe())
    else:
        reads, writes = script_maps(node, mas.resolve_callable(node)[0])
        entry = {"name": name, "kind": "script", "uses": node.uses, "reads": typed(reads.values())}
        entry["writes"] = typed(writes.values())
    entry.update(node_settings(mas, name, node))
    return entry


def node_settings(mas: MAS, name: str, node: Agent | ScriptNode | SubsystemNode | HumanNode) -> dict[str, Any]:
    """Return what :func:`describe_node` adds for any kind: frozen, its chain form, read renames, retries."""
    settings: dict[str, Any] = {}
    if node.frozen:
        settings["frozen"] = True
    if name in mas.each:
        settings["for each"] = str(mas.each[name])
    if isinstance(node, Agent) and node.renamed:
        settings["placeholders"] = dict(node.reads)
    if name in mas.retry:
        settings["retry"] = dict(mas.retry[name])
    return settings


def describe_edge(mas: MAS, pair: tuple[str, str], edge: Edge | None, *, loop: bool) -> dict[str, Any]:
    """Return one edge of :func:`describe`: ``edge`` when declared, ``loop`` for a plain back edge."""
    source, target = pair
    item: dict[str, Any] = {"from": source, "to": target, "kind": EdgeKind.PLAIN.value}
    if loop:
        item.update(kind="loop", when=f"{CONTINUE_MARKER} in output", max_visits=mas.max_visits)
    elif edge is not None:
        item["kind"] = edge.kind.value
        fields = {"when": edge.when, "max_visits": edge.max_visits, "switch": edge.switch, "case": edge.case}
        item.update({key: value for key, value in fields.items() if value is not None})
        if edge.errors:
            item["errors"] = list(edge.errors)
    if mas.info is not None:
        implicit = edge is None
    else:
        implicit = (source == START and mas.graph.in_degree(target) == 1) or (
            target == END and mas.graph.out_degree(source) == 1
        )
    if implicit:
        item["implicit"] = True
    return item


def structure(mas: MAS) -> str:
    """Return what the compiled graph depends on; see :attr:`xmas.mas.MAS.structure`."""
    lines = [
        f"{agent.name} {','.join(agent.inputs)} -> {agent.output} model={agent.model} tools={','.join(agent.tools)}"
        for agent in sorted(mas.agents.values(), key=lambda a: a.name)
    ]
    lines += [f"{source} -> {target}" for source, target in sorted(mas.graph.edges)]
    if mas.info is None:
        return "\n".join(lines)
    lines += [
        f"script node {step.name} uses={step.uses} reads={canonical(step.reads)} writes={canonical(step.writes)}"
        for step in sorted(mas.script_nodes.values(), key=lambda s: s.name)
    ]
    lines += [f"edge {canonical(dataclasses.astuple(edge))}" for edge in mas.edges]
    lines += [
        f"form {agent.name} {parse_type(agent.output_type)} {canonical(agent.schema)}"
        for agent in sorted(mas.agents.values(), key=lambda a: a.name)
    ]
    lines += [f"input {name} {vtype}" for name, vtype in sorted(mas.inputs.items())]
    lines += [f"merge {value} {rule}" for value, rule in sorted(mas.merges.items())]
    lines += [f"output {name} {vtype}" for name, vtype in mas.outputs.items()]
    lines += [
        f"reads {a.name} {canonical(a.reads)}" for a in sorted(mas.agents.values(), key=lambda a: a.name) if a.renamed
    ]
    lines += [f"each {name} {f} at_once={f.at_once} key={f.key}" for name, f in sorted(mas.each.items())]
    lines += [f"retry {name} {canonical(rules)}" for name, rules in sorted(mas.retry.items())]
    lines += [
        f"human {name} "
        f"{canonical({k: v for k, v in human.to_dict().items() if k not in ('name', 'question', 'frozen')})}"
        for name, human in sorted(mas.human_nodes.items())
    ]
    for subsystem in sorted(mas.subsystem_nodes.values(), key=lambda b: b.name):
        lines.append(
            f"subsystem {subsystem.name} reads={canonical(subsystem.reads)} writes={canonical(subsystem.writes)}"
        )
        lines += [f"  {line}" for line in subsystem.system.structure.splitlines()]
    return "\n".join(lines)


def canonical(value: Any) -> str:
    """Write a structure part as canonical JSON, so equal parts give equal lines."""
    return json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)
