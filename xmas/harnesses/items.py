"""For-each chains in the engine: fan a list out to items, run each, and gather what they wrote."""

from __future__ import annotations

import dataclasses
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import TYPE_CHECKING, Any

from langgraph.errors import GraphBubbleUp
from langgraph.types import Send, interrupt

from xmas.errors import (
    RUN_ENDS,
    ErrorKind,
    Unanswered,
)
from xmas.harnesses.records.trace import AgentRecord, Trace

if TYPE_CHECKING:  # pragma: no cover
    from collections.abc import Callable, Mapping
    from contextlib import AbstractContextManager

    from langgraph.graph import StateGraph

    from xmas.harnesses.budget import RunMeter
    from xmas.mas import MAS
    from xmas.topologies.edges.chains import Chain
from xmas.harnesses.asking import alone, answered, open_questions
from xmas.harnesses.state import (
    Asking,
    ChainState,
    MASState,
    current_asking,
    current_meter,
    initial_state,
    kind_of,
    pauses,
    run_config,
)

__all__ = [
    "ChainNodes",
    "add_chain",
    "chain_items",
    "total_cost",
]


def chain_items(chain: Chain, values: Mapping[str, Any]) -> list[tuple[Any, str | None]]:
    """Return a chain's items with their keys, from the list at its path.

    A missing path or ``None`` is no item. Anything else that is not a list,
    and with ``key`` an item without a scalar key or a key given twice, raises
    ``ValueError`` naming the path, before any item runs; so does a step of the
    path through a value that is no mapping.
    """
    each = chain.each
    found, path = values.get(each.root), each.root
    for field in each.fields:
        if found is None:
            break
        if not isinstance(found, dict):
            raise ValueError(f"for each {each}: {path} holds {type(found).__name__}, not a mapping with {field!r}")
        found, path = found.get(field), f"{path}.{field}"
    if found is None:
        return []
    if not isinstance(found, list):
        raise ValueError(f"for each {each}: {each.over} holds {type(found).__name__}, not a list")
    if each.key is None:
        return [(item, None) for item in found]
    keys = []
    for index, item in enumerate(found):
        key = item.get(each.key) if isinstance(item, dict) else None
        if isinstance(key, bool) or not isinstance(key, str | int | float):
            raise ValueError(f"for each {each}: item {index} of {each.over} has no key {each.key!r} (a text or number)")
        keys.append(str(key))
    repeated = sorted({key for key in keys if keys.count(key) > 1})
    if repeated:
        raise ValueError(f"for each {each}: {each.over} repeats the key {each.key!r}: {repeated}")
    return list(zip(found, keys, strict=True))


def total_cost(records: list[AgentRecord]) -> float | None:
    """Return the records' costs summed, ``None`` when there is none or any is unknown."""
    return Trace("", "", tuple(records)).cost_usd


def add_chain(builder: StateGraph[MASState, Any, MASState, MASState], mas: MAS, chain: Chain) -> None:
    """Add a chain's three nodes: a pass starts and fans out, each item runs, the writes are gathered.

    An item runs ``chain.system`` on the item and the outside values it reads,
    on the run's meter, which keeps its records with ``mas``'s, at most ``at
    once`` items at a time. An item whose run fails becomes a row with its
    error, and ``None`` in every gathered list, unless the error ends the run
    (:data:`~xmas.errors.RUN_ENDS`) or is ``money``, which every other item
    would meet too.

    A chain whose system can pause runs each item as a root run of its own
    thread, ``<thread>/<head>/<pass>/<index>``. An item that pauses becomes a
    paused row, and a fourth node, the deferred ``__each__.h.wait``, resumes
    the paused items whose questions are answered, then comes back while any
    item is still paused, and asks for all their questions at once when none
    can go on.
    """
    nodes = ChainNodes(mas, chain)
    builder.add_node(nodes.start, nodes.begin)
    builder.add_node(nodes.target, nodes.run_item)  # type: ignore[arg-type]
    builder.add_node(nodes.gather, nodes.finish)
    builder.add_conditional_edges(nodes.start, nodes.fan, [nodes.target, nodes.gather])
    if not nodes.pausing:
        builder.add_edge(nodes.target, nodes.gather)
        return
    builder.add_node(nodes.hold, nodes.wait, defer=True)
    builder.add_edge(nodes.target, nodes.hold)
    builder.add_conditional_edges(nodes.hold, nodes.onward, [nodes.hold, nodes.gather])


class ChainNodes:
    """The nodes of one ``for each`` chain in ``mas`` (:func:`add_chain`), and the names they go by.

    Attributes:
        mas: The system the chain sits in.
        chain: The chain.
        head: The chain's head, which names its nodes.
        start: The node that starts a pass and fans the items out.
        target: The node that runs one item.
        gather: The node that gathers the items' writes into lists.
        hold: The deferred node that resumes paused items.
        pausing: Whether the chain's system can pause.
    """

    def __init__(self, mas: MAS, chain: Chain) -> None:
        """Name the chain's nodes after its head."""
        self.mas, self.chain, self.head = mas, chain, chain.head
        self.start, self.target = f"__each__.{chain.head}.in", f"__each__.{chain.head}"
        self.gather, self.hold = f"__each__.{chain.head}.out", f"__each__.{chain.head}.wait"
        self.pausing = pauses(chain.system)

    def begin(self, state: ChainState) -> dict[str, Any]:
        """Start a pass: count its items and number it."""
        done = state.get("items", {}).get(self.head, {}).get("pass", 0)
        count = len(chain_items(self.chain, state["values"]))
        return {"items": {self.head: {"n": count, "pass": done + 1, "rows": {}}}}

    def fan(self, state: ChainState) -> list[Send] | list[str]:
        """Send each item to the item node with the outside values it reads; no items go straight to the gather."""
        items = chain_items(self.chain, state["values"])
        if not items:
            return [self.gather]
        values = {name: state["values"][name] for name in self.chain.inputs if name in state["values"]}
        passed = state["items"][self.head]["pass"]
        task = {"values": values, "prompts": state["prompts"], "pass": passed}
        return [
            Send(self.target, {**task, "index": index, "item": item, "key": key})
            for index, (item, key) in enumerate(items)
        ]

    def gate(self, run: RunMeter) -> AbstractContextManager[Any]:
        """Return the chain's ``at once`` gate on the run's meter: one per chain, whatever its head is called."""
        return run.gate(f"each:{id(self.chain.system)}", self.chain.each.at_once)

    def run_item(self, task: dict[str, Any]) -> dict[str, Any]:
        """Run one item once its ``at once`` place is free, as a root run of its own thread when the chain can pause."""
        run, system = current_meter(self.mas), self.chain.system
        run.adopt(system, into=self.mas)
        index, key = task["index"], task["key"]
        with self.gate(run):
            run.emit("item_start", self.head, item=index, item_key=key)
            state = initial_state({self.chain.each.item: task["item"], **task["values"]}, task["prompts"])
            if not self.pausing:
                config = run_config(system, run, item=(index, key))
                return self.outcome(run, index, key, lambda: system.compiled.invoke(state, config))
            asking, number = current_asking(), task["pass"]
            scope = asking.scope if number == 1 else f"{asking.scope}/{self.head}/{number}"
            thread = f"{asking.thread}/{self.head}/{number}/{index}"
            here = dataclasses.replace(asking, thread=thread, scope=scope)
            return self.outcome(run, index, key, lambda: alone(system, run, here, (index, key), state), here)

    def outcome(
        self, run: RunMeter, index: int, key: str | None, go: Callable[[], Any], here: Asking | None = None
    ) -> dict[str, Any]:
        """Run one item and turn what it did into its row and records: values, an error, or a pause."""
        kept = len(run.records_of(self.chain.system))
        try:
            result = go()
        except GraphBubbleUp:
            raise
        except Exception as error:
            failed = self.failed_item(run, index, key, error, kept)
            if failed is None:  # the error ends the run
                raise
            return failed
        if here is not None and "__interrupt__" in result:
            row: dict[str, Any] = {
                "paused": here.thread,
                "scope": here.scope,
                "key": key,
                "questions": open_questions(result),
            }
            return {"items": {self.head: {"rows": {index: row}}}}
        run.emit("item_end", self.head, status="ok", cost_usd=total_cost(result["records"]), item=index, item_key=key)
        produced = result["values"]
        row = {"values": {name: produced[name] for name in self.chain.writes if name in produced}}
        return {"items": {self.head: {"rows": {index: row}}}, "records": result["records"]}

    def failed_item(
        self, run: RunMeter, index: int, key: str | None, error: Exception, kept: int
    ) -> dict[str, Any] | None:
        """Turn an item's error into its row, keeping the records it made after the first ``kept``.

        ``None`` for an error that ends the run, ``money``, which every other
        item would meet too, or an unanswered question: the error goes on.
        """
        mine = [
            record
            for record in run.records_of(self.chain.system)[kept:]
            if record.agent in self.chain.nodes and record.item == index
        ]
        run.emit("item_end", self.head, status="failed", cost_usd=total_cost(mine), item=index, item_key=key)
        kind = kind_of(error)
        if kind in RUN_ENDS or kind is ErrorKind.MONEY or isinstance(error, Unanswered):
            return None
        row: dict[str, Any] = {"error": f"{type(error).__name__}: {error}", "kind": kind.value}
        return {"items": {self.head: {"rows": {index: row}}}, "records": mine}

    def wait(self, state: ChainState) -> dict[str, Any]:
        """Resume the paused items whose questions are answered; interrupt with all their questions while none is."""
        rows = state["items"][self.head]["rows"]
        paused = {index: row for index, row in rows.items() if "paused" in row}
        if not paused:
            return {}
        run, asking = current_meter(self.mas), current_asking()
        run.adopt(self.chain.system, into=self.mas)  # a resumed run's meter is new
        while not (ready := [index for index, row in paused.items() if answered(asking.store, row["questions"])]):
            interrupt({"questions": [question for row in paused.values() for question in row["questions"]]})
        with ThreadPoolExecutor(len(ready)) as pool:
            done = list(pool.map(lambda index: self.resume_item(run, asking, index, paused[index]), ready))
        rows = {index: row for part in done for index, row in part["items"][self.head]["rows"].items()}
        return {
            "items": {self.head: {"rows": rows}},
            "records": [record for part in done for record in part.get("records", [])],
        }

    def resume_item(self, run: RunMeter, asking: Asking, index: int, row: dict[str, Any]) -> dict[str, Any]:
        """Resume one paused item on its own thread, once its ``at once`` place is free."""
        here = dataclasses.replace(asking, thread=row["paused"], scope=row["scope"])
        with self.gate(run):
            go = partial(alone, self.chain.system, run, here, (index, row["key"]))
            return self.outcome(run, index, row["key"], go, here)

    def onward(self, state: ChainState) -> str:
        """Go back to the wait while any item is still paused, else to the gather."""
        rows = state["items"][self.head]["rows"]
        return self.hold if any("paused" in row for row in rows.values()) else self.gather

    def finish(self, state: ChainState) -> dict[str, Any]:
        """Gather each write into a list aligned to the items, ``None`` for an item that did not write it."""
        entry = state.get("items", {}).get(self.head, {})
        rows = [entry.get("rows", {}).get(index, {}).get("values", {}) for index in range(entry.get("n", 0))]
        return {"values": {name: [row.get(name) for row in rows] for name in self.chain.writes}}
