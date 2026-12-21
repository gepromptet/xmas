"""The state a run carries: its channels and keys, the run's meter and item in the config, and a first state."""

from __future__ import annotations

import dataclasses
import operator
import uuid
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Annotated, Any, TypedDict

from langgraph.config import get_config
from langgraph.errors import GraphBubbleUp, GraphRecursionError

from xmas.errors import (
    ErrorKind,
    classify,
)
from xmas.harnesses.budget import RunMeter, VisitMeter
from xmas.harnesses.records.trace import AgentRecord
from xmas.llms.parts import Part

if TYPE_CHECKING:  # pragma: no cover
    from xmas.harnesses.records.store import Store
    from xmas.mas import MAS
    from xmas.topologies.nodes.human import Asker
from xmas.topologies.check import system_chains

__all__ = [
    "ASKING_KEY",
    "BATCH_QUERIES",
    "BRANCH_THREADS",
    "ITEM_KEY",
    "RACES_KEY",
    "RUN_KEY",
    "AskState",
    "Asking",
    "ChainAskState",
    "ChainState",
    "MASState",
    "NodeBody",
    "Paused",
    "Prompt",
    "current_asking",
    "current_item",
    "current_meter",
    "initial_state",
    "kind_of",
    "merge_items",
    "pauses",
    "run_config",
    "run_value",
]


BRANCH_THREADS = 64
"""Threads one graph run (and each query of a batch) may use at once, as LangGraph's ``max_concurrency``.

Model calls wait on the network, not the CPU, and a chain item waiting for its
``at once`` place holds a thread too, so the pool is sized for waiting branches
rather than LangGraph's default of the host's cores plus four; threads start
only when a branch needs one.
"""


BATCH_QUERIES = 16
"""Queries a batch (:func:`run_many`) runs at once, each on its own pool of :data:`BRANCH_THREADS`.

Smaller than the branch pool because one query already fans out inside: 64
queries at once, each with its branches, could overload a model gateway. 16 is
near the old width on a desktop (cores plus four) and the same on every host.
"""


RUN_KEY = "xmas_run"
"""Key of the run's :class:`~xmas.harnesses.budget.RunMeter` in ``config["configurable"]``."""


ITEM_KEY = "xmas_item"
"""Key of the chain item a run works on, ``(index, key)``, in ``config["configurable"]``."""


ASKING_KEY = "xmas_asking"
"""Key of a run's :class:`Asking`, in ``config["configurable"]`` of a system that can pause."""


RACES_KEY = "xmas_races"
"""Key of a run's own prefix for its ``first of`` race keys, in ``config["configurable"]`` of a system with races:
a subsystem's or a chain item's inner run races on the outer run's meter, under keys of its own."""


Prompt = str | list[Part]
"""What an agent sends its model: one text, or content parts when it reads an image or audio."""


class MASState(TypedDict):
    """The state a run threads through the graph.

    Attributes:
        values: Every value, ``query`` included, keyed by name: a ``str`` for
            text, plain JSON data for json. Nodes writing concurrently each
            contribute their own key, so the reducer is a plain dict union.
        prompts: The run's prompt set, keyed by agent name. Prompts travel in
            the state, so one compilation serves every candidate an optimizer
            proposes.
        records: One record per visit, in completion order, so they also count
            the visits.
        routes: Where each deciding node's latest visit sent the run.
    """

    values: Annotated[dict[str, Any], operator.or_]
    prompts: dict[str, str]
    records: Annotated[list[AgentRecord], operator.add]
    routes: Annotated[dict[str, list[str]], operator.or_]


def merge_items(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    """Merge chain updates: an entry with ``n`` starts the chain's pass afresh, ``rows`` add items to it."""
    merged = dict(left)
    for head, part in right.items():
        if "n" in part:
            merged[head] = dict(part)
        else:
            entry = merged.get(head, {})
            merged[head] = {**entry, "rows": {**entry.get("rows", {}), **part["rows"]}}
    return merged


class ChainState(MASState):
    """The state of a system with chains.

    Attributes:
        items: Each chain's current pass by head: ``n`` items, the pass's
            number, and one row per finished item, ``{"values": ...}`` or
            ``{"error": ..., "kind": ...}``.
    """

    items: Annotated[dict[str, Any], merge_items]


class AskState(MASState):
    """The state of a system with human nodes or pausing subsystems.

    Attributes:
        asks: By node: a human's latest question (``Question.to_dict()``), or a
            subsystem's paused inner thread (``{"thread", "scope", "query"}``),
            ``None`` once it finished.
    """

    asks: Annotated[dict[str, Any], operator.or_]


class ChainAskState(ChainState, AskState):
    """The state of a system with chains and human nodes or pausing subsystems."""


@dataclasses.dataclass(frozen=True)
class Asking:
    """How a run that can pause asks: where it keeps questions, who it asks, and where in the run a node is.

    Attributes:
        store: Questions, answers and checkpoints.
        asker: The host's asker, or ``None``.
        run_id: The run's id, the top-level thread.
        thread: The checkpoint thread of the system running now: the run's
            id, or a chain item's or subsystem's own thread under it.
        scope: What the questions asked here start their ids with.
        unattended: A run no one can answer later (``run``, ``run_batch``):
            an unanswered question takes its default or fails the run.
        resumed: The questions the run was paused on when it was resumed.
    """

    store: Store
    asker: Asker | None
    run_id: str
    thread: str
    scope: str
    unattended: bool = False
    resumed: frozenset[str] = frozenset()


class Paused(GraphBubbleUp):
    """A subsystem's inner run paused: the subsystem's wait node finishes the visit once its questions are answered."""

    def __init__(self, marker: dict[str, Any]) -> None:
        """Keep what the wait node needs: the inner thread, its question scope and the subsystem's query."""
        super().__init__(marker)
        self.marker = marker


NodeBody = Callable[[MASState, VisitMeter], tuple[AgentRecord, dict[str, Any]]]
"""What a node does in one visit, on its share of the run's meter: its record, and the values it writes."""


def current_meter(mas: MAS) -> RunMeter:
    """Return the run's meter.

    A graph invoked without a run config, or inheriting another system's (a
    nested run inside a node), counts on a meter of its own.
    """
    meter = get_config().get("configurable", {}).get(RUN_KEY)
    return meter if isinstance(meter, RunMeter) and meter.owns(mas) else RunMeter(mas.budget, owner=mas)


def current_item() -> tuple[int, str | None] | None:
    """Return the chain item the running node works on, ``(index, key)``, or ``None`` outside a chain."""
    item: tuple[int, str | None] | None = get_config().get("configurable", {}).get(ITEM_KEY)
    return item


def current_asking() -> Asking:
    """Return the running node's :class:`Asking`."""
    asking: Asking = get_config()["configurable"][ASKING_KEY]
    return asking


def pauses(mas: MAS) -> bool:
    """Return whether a system can pause: it, or a chain or subsystem in it at any depth, holds a human node."""
    inner = [subsystem.system for subsystem in mas.subsystem_nodes.values()] + [
        chain.system for chain in system_chains(mas).values()
    ]
    return bool(mas.human_nodes) or any(pauses(system) for system in inner)


def run_value(meter: RunMeter, mas: MAS) -> dict[str, Any]:
    """Return the reserved value ``run``: what the run has spent so far, and the visits finished in ``mas``.

    ``cost_usd`` is ``None`` while a call's cost is unknown; ``records`` counts
    chain items' visits too.
    """
    return {
        "cost_usd": None if meter.uncosted_calls else meter.cost_usd,
        "elapsed_s": meter.elapsed_s,
        "calls": meter.calls,
        "records": len(meter.records_of(mas)),
    }


def kind_of(error: BaseException) -> ErrorKind:
    """Return the kind of the error that ended a run; hitting ``max_steps`` is ``BUDGET``."""
    if isinstance(error, GraphRecursionError):
        return ErrorKind.BUDGET
    return classify(error)


def initial_state(query: str | Mapping[str, Any], prompts: Mapping[str, str]) -> MASState:
    """Build the state a run starts from: the query, or a subsystem's inner values."""
    values = {"query": query} if isinstance(query, str) else dict(query)
    return MASState(values=values, prompts=dict(prompts), records=[], routes={})


def run_config(
    mas: MAS, meter: RunMeter, item: tuple[int, str | None] | None = None, asking: Asking | None = None
) -> dict[str, Any]:
    """Build one run's config: the step cap, the thread pool, the meter the nodes read, the chain item, if any.

    A run that can pause also carries its :class:`Asking` and its checkpoint thread.
    """
    configurable: dict[str, Any] = {RUN_KEY: meter}
    if mas.info is not None and mas.info.races:
        configurable[RACES_KEY] = uuid.uuid4().hex
    if item is not None:
        configurable[ITEM_KEY] = item
    if asking is not None:
        configurable.update({ASKING_KEY: asking, "thread_id": asking.thread})
    return {"recursion_limit": mas.max_steps, "max_concurrency": BRANCH_THREADS, "configurable": configurable}
