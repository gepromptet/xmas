"""How a compiled graph is wired: plain edges, routers, joins and the conditional edges of a typed system."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from xmas.topologies.edges.edge import Edge
from xmas.topologies.graph import END, back_edges

if TYPE_CHECKING:  # pragma: no cover
    from collections.abc import Callable, Mapping

    from langgraph.graph import StateGraph

    from xmas.mas import MAS
    from xmas.topologies.edges.chains import Chain
    from xmas.topologies.edges.routes import Join
    from xmas.topologies.nodes.agent import Agent
from xmas.harnesses.items import add_chain
from xmas.harnesses.state import MASState  # noqa: TC001 (LangGraph reads node annotations)
from xmas.topologies.check import system_chains
from xmas.topologies.graph import CONTINUE_MARKER

__all__ = [
    "add_joins",
    "cycle_router",
    "landing_node",
    "out_edges",
    "relay_arrival",
    "router",
    "wire_plain",
    "wire_typed",
]


def out_edges(mas: MAS) -> dict[str, list[Edge]]:
    """Return each node's out-edges: the declared ones in order, then the implicit start and end wiring.

    A chain's members are left out: the head stands for the chain, its exits
    leaving from it.
    """
    info = mas.checked()
    edges, flow = info.edges, info.flow
    out: dict[str, list[Edge]] = {}
    for edge in edges:
        out.setdefault(edge.source, []).append(edge)
    declared = {(edge.source, edge.target) for edge in edges}
    for source, target in flow.edges:
        if (source, target) not in declared:
            out.setdefault(source, []).append(Edge(source, target))
    return out


def relay_arrival(state: MASState) -> dict[str, Any]:  # noqa: ARG001 (a node's signature)
    """Pass a group's arrival on to a join's barrier; writes nothing."""
    return {}


def landing_node(name: str, chains: Mapping[str, Chain]) -> str:
    """Return the node an edge into ``name`` lands on: a chain head's ``in`` node, else ``name``."""
    return f"__each__.{name}.in" if name in chains else name


def add_joins(
    builder: StateGraph[MASState, Any, MASState, MASState],
    joins: Mapping[str, Join],
    chains: Mapping[str, Chain],
    exits: Mapping[str, str],
) -> tuple[set[tuple[str, str]], dict[tuple[str, str], str]]:
    """Add one barrier per join: it waits for each of the join's groups once per pass.

    A group without a relay (one plain edge from a node without error edges)
    is waited on at its node. Any other group gets the no-op relay node its
    :class:`~xmas.topologies.edges.routes.Join` names, which its sources route to. A merge needs
    nothing: its edges stay plain, and it runs on whichever arrives. Nor does a
    join at :data:`~xmas.topologies.graph.END`: the run ends once every branch has.
    ``exits`` names the node an edge out of a node leaves from, where that is
    another node.

    Returns the (source, join) pairs the barrier waits on directly, and the
    relay each other (source, join) pair goes to.
    """
    direct: set[tuple[str, str]] = set()
    relays: dict[tuple[str, str], str] = {}
    for node, join in joins.items():
        if join.kind != "join" or node == END:
            continue
        starts = []
        for group, relay in zip(join.groups, join.relays, strict=True):
            if relay is None:
                direct.add((group[0], node))
                starts.append(exits.get(group[0], group[0]))
                continue
            builder.add_node(relay, relay_arrival)
            relays.update(((member, node), relay) for member in group)
            starts.append(relay)
        builder.add_edge(starts, landing_node(node, chains))
    return direct, relays


def router(name: str, targets: dict[str, str]) -> Callable[[MASState], list[str]]:
    """Build the router of a deciding node: it reads the route its wrapper wrote, mapped to relays."""

    def route(state: MASState) -> list[str]:
        return [targets[target] for target in state["routes"].get(name, []) if target in targets]

    return route


def cycle_router(
    mas: MAS, agent: Agent, back_targets: list[str], forward_targets: list[str]
) -> Callable[[MASState], list[str]]:
    """Build the branch decision for a plain agent that closes a cycle.

    The agent decides by what it wrote: emitting :data:`CONTINUE_MARKER` takes the
    back edge, anything else moves on. Two guards make the loop finite regardless
    of what the model says: the agent's own visit count against ``mas.max_visits``,
    and the graph-wide recursion limit behind it.
    """
    onward = forward_targets or [END]

    def route(state: MASState) -> list[str]:
        visits = sum(1 for record in state["records"] if record.agent == agent.name)
        looping = CONTINUE_MARKER in str(state["values"].get(agent.output) or "")
        return back_targets if looping and visits < mas.max_visits else onward

    return route


def wire_plain(builder: StateGraph[MASState, Any, MASState, MASState], mas: MAS) -> None:
    """Wire a plain graph: plain edges, and a :func:`cycle_router` for each agent that closes a cycle.

    A static edge set cannot express a loop: the edge back and the edge onward
    would both fire on every pass. Routing the two exclusively, on the looping
    agent's own output, is what makes a cyclic topology end with an answer.
    """
    back = back_edges(mas.graph)
    for source in mas.graph.nodes:
        targets = sorted(mas.graph.successors(source))
        back_targets = [target for target in targets if (source, target) in back]
        if not back_targets:
            for target in targets:
                builder.add_edge(source, target)
            continue
        forward_targets = [target for target in targets if (source, target) not in back]
        router = cycle_router(mas, mas.agents[source], back_targets, forward_targets)
        builder.add_conditional_edges(source, router, back_targets + forward_targets + [END])


def wire_typed(
    builder: StateGraph[MASState, Any, MASState, MASState],
    mas: MAS,
    out: dict[str, list[Edge]],
    deciding: set[str],
    waits: Mapping[str, str],
) -> None:
    """Wire a typed graph: a deciding node routes by what its wrapper wrote, joins are barriers, the rest plain.

    Each chain becomes its three nodes (:func:`add_chain`); edges into its head
    land on the first, edges out of it leave from the last. Edges out of a
    human or a pausing subsystem leave from its wait node (``waits``).
    """
    chains = system_chains(mas)
    for chain in chains.values():
        add_chain(builder, mas, chain)
    exits = {**{head: f"__each__.{head}.out" for head in chains}, **waits}
    direct, relays = add_joins(builder, mas.checked().joins, chains, exits)
    for source, edges in out.items():
        targets = {
            edge.target: relays.get((source, edge.target), landing_node(edge.target, chains))
            for edge in edges
            if (source, edge.target) not in direct
        }
        leaves = exits.get(source, source)
        if source not in deciding:
            for target in targets.values():
                builder.add_edge(leaves, target)
        else:
            builder.add_conditional_edges(leaves, router(source, targets), sorted(set(targets.values())))
