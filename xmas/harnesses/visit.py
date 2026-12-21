"""One visit of a node: the wrapper that meters it, keeps its record and decides where the run goes next."""

from __future__ import annotations

import dataclasses
import time
from collections import Counter
from contextlib import nullcontext
from typing import TYPE_CHECKING, Any, cast

from langgraph.config import get_config
from langgraph.errors import GraphBubbleUp

from xmas.errors import (
    RUN_ENDS,
    BudgetExceeded,
    ErrorKind,
    RaceLost,
    Stopped,
    Unanswered,
)
from xmas.harnesses.budget import RunMeter, VisitMeter, contestant
from xmas.harnesses.records.trace import AgentRecord, TokenUsage, Trace
from xmas.harnesses.tools import run_script
from xmas.llms.meta import (
    SupportsMeta,
    SupportsParts,
    supports_meta,
    supports_parts,
)
from xmas.topologies.edges.edge import ANY_ERROR, Edge, EdgeKind
from xmas.topologies.edges.predicates import Context, Predicate
from xmas.topologies.graph import TYPED_VERSION
from xmas.topologies.nodes.agent import Agent
from xmas.topologies.nodes.human import HumanNode
from xmas.topologies.nodes.script import ScriptNode
from xmas.topologies.nodes.subsystem import SubsystemNode

if TYPE_CHECKING:  # pragma: no cover
    from collections.abc import Callable, Mapping

    from promptolution.llms.base_llm import BaseLLM

    from xmas.llms.meta import CallMeta
    from xmas.mas import MAS
from xmas.harnesses.state import (
    RACES_KEY,
    ChainState,
    MASState,
    NodeBody,
    Paused,
    Prompt,
    current_item,
    current_meter,
    kind_of,
    run_value,
)
from xmas.topologies.check import system_chains

__all__ = [
    "KINDS",
    "PLAIN_ROLE",
    "Decision",
    "NodeRole",
    "Visit",
    "attempts",
    "call",
    "context",
    "generate",
    "joined",
    "paid_inside",
    "prompt_text",
    "wrap",
]


def generate(llm: BaseLLM, rendered: Prompt) -> tuple[str, CallMeta | None]:
    """Make a plain agent's one model call; the metadata is ``None`` unless the model opted in to ``full_response``.

    Content parts go through ``generate_parts_with_meta``, which the check
    made sure the model has.
    """
    if not isinstance(rendered, str):
        if not supports_parts(llm):
            raise TypeError(f"{type(llm).__name__} cannot send pictures or sound: it has no parts path turned on")
        return cast("SupportsParts", llm).generate_parts_with_meta(rendered)
    if supports_meta(llm):
        return cast("SupportsMeta", llm).generate_with_meta(rendered)
    return llm.get_response([rendered])[0], None


def prompt_text(prompt: Prompt) -> str:
    """Return a prompt's text parts, joined: what a token estimate counts."""
    return prompt if isinstance(prompt, str) else "".join(part for part in prompt if isinstance(part, str))


def joined(prompt: Prompt, text: str) -> Prompt:
    """Return a prompt with ``text`` added at its end, to its last text part when it ends in one."""
    if isinstance(prompt, str):
        return prompt + text
    if prompt and isinstance(prompt[-1], str):
        return [*prompt[:-1], prompt[-1] + text]
    return [*prompt, text]


def call(
    llm: BaseLLM, rendered: Prompt, meter: VisitMeter, *, batch_error: bool = False
) -> tuple[str, CallMeta | None]:
    """Make one metered model call.

    With ``batch_error`` (a plain agent) a failed call raises as
    promptolution's batch call does, ``RuntimeError: LLM batch failed: ...``,
    whichever path the model takes; :func:`~xmas.errors.classify` reads the
    kind from the cause.
    """
    try:
        return meter.metered(lambda: generate(llm, rendered), llm=llm)
    except Exception as error:
        if not batch_error or not supports_meta(llm) or isinstance(error, BudgetExceeded | GraphBubbleUp):
            raise  # promptolution's get_response wrapped it already, the meter refused the call, or LangGraph signals
        raise RuntimeError(f"LLM batch failed: {error}") from error


@dataclasses.dataclass(frozen=True)
class NodeRole:
    """How a wrapped node decides and reports, beyond what its body does.

    Attributes:
        decision: Where the node goes after a visit, ``None`` for a node
            without conditional or error edges.
        writes_error: Whether a visit an error edge routes writes ``error``.
        starts: Whether the visit starts here and emits its ``start``; a wait
            node finishes a visit its asking node started.
        race: The node's ``first of`` race, its source and how many race.
    """

    decision: Decision | None = None
    writes_error: bool = False
    starts: bool = True
    race: tuple[str, int] | None = None


PLAIN_ROLE = NodeRole()
"""The role of a node that starts its visits, decides nothing and races no one."""


def wrap(mas: MAS, name: str, body: NodeBody, role: NodeRole = PLAIN_ROLE) -> Callable[[MASState], dict[str, Any]]:
    """Turn a node's body into the node LangGraph runs.

    The node times the body, keeps its record on the run's meter and writes its
    values; a node with a decision also writes where it goes in ``routes``. It
    emits a ``start`` and an ``end`` event on the meter.

    In a typed system every record carries its visit number (among this node's
    records in the state, so per item inside a chain), the chain item it worked
    on, and the retries it used: a kind the node's ``retry`` names runs the body
    again, on the same visit meter, while attempts are left. A visit that raises
    gets a failed record (:meth:`Visit.failed_record`) holding every paid call,
    unless the error ends the run (:data:`~xmas.errors.RUN_ENDS`); a visit a
    stop cut after it made a call keeps one, with what its calls used and the
    answer received before the cut. When an error edge routes the error's kind,
    the visit takes it and writes only ``error`` (``{kind, message, node}``,
    when ``role.writes_error``); otherwise the error goes on. A plain system raises.

    A subsystem whose inner run paused keeps no record yet: the node writes the
    paused thread under ``asks`` for the subsystem's wait node, which finishes the
    visit (``role.starts`` false: the visit has started already), as a human's
    wait node finishes the visit its asking node started.

    A contestant of a ``first of`` race (``role.race``: its source and how many
    race) runs on the race's flag, keyed by its run, source, item and visit. The first
    to finish wins and writes; a later one, or one whose call the win cut,
    writes nothing and keeps a ``lost`` record of what it paid. A contestant
    that fails goes on no further, and the race fails with the last one when
    every contestant failed.
    """
    retry = mas.retry.get(name, {})

    def node(state: MASState) -> dict[str, Any]:
        visit = Visit.begin(mas, name, state, role)
        try:
            record, status, update = visit.attempt(body, state, retry)
        except Paused as paused:
            return {"asks": {name: paused.marker}}
        except GraphBubbleUp:  # LangGraph's own signals, such as an interrupt, pass untouched
            raise
        except Exception as error:
            routed = visit.failed(error)
            if routed is None:
                raise
            return routed
        return visit.end(record, status, **update)

    return node


KINDS = {Agent: "agent", ScriptNode: "script", SubsystemNode: "subsystem", HumanNode: "human"}
"""The record kind of each node class."""


@dataclasses.dataclass(frozen=True)
class Visit:
    """One visit of a wrapped node: where it runs, what it used, and its race, if it races.

    Attributes:
        mas: The system the node belongs to.
        name: The node's name.
        role: How the node decides and reports (:class:`NodeRole`).
        meter: The run's meter.
        here: The visit number and the chain item, stamped on its events and record.
        started: When the visit started, by ``time.perf_counter``.
        visit: The visit's share of the run's meter.
        used: The retries the visit used, by error kind.
        contest: The visit's race key, ``None`` outside a race.
    """

    mas: MAS
    name: str
    role: NodeRole
    meter: RunMeter
    here: dict[str, Any]
    started: float
    visit: VisitMeter
    used: Counter[str]
    contest: str | None

    @classmethod
    def begin(cls, mas: MAS, name: str, state: MASState, role: NodeRole) -> Visit:
        """Start a visit on the run's meter: count it, emit its ``start`` and key its race."""
        meter = current_meter(mas)
        meter.start()  # the run's wall clock starts with its first agent, not with the batch
        index, key = current_item() or (None, None)
        visits = 1 + sum(record.agent == name for record in state["records"])
        here: dict[str, Any] = {"visit": visits, "item": index, "item_key": key}
        if role.starts:
            meter.emit("start", name, **here)
        started, visit = time.perf_counter(), VisitMeter(meter, name)
        races = get_config().get("configurable", {}).get(RACES_KEY)
        contest = None if role.race is None else f"{races}:{role.race[0]}:{index}:{visits}"
        return cls(mas, name, role, meter, here, started, visit, Counter[str](), contest)

    @property
    def entrants(self) -> int:
        """How many race in the visit's race, ``0`` outside one."""
        return 0 if self.role.race is None else self.role.race[1]

    def attempt(
        self, body: NodeBody, state: MASState, retry: Mapping[str, int]
    ) -> tuple[AgentRecord, str, dict[str, Any]]:
        """Run the body with its retries, in the race if the node races; return the record, its status and its update.

        A contestant that finishes after the winner writes nothing and keeps a ``lost`` record.
        """
        with nullcontext() if self.contest is None else contestant(self.meter.race(self.contest)):
            record, values = attempts(body, state, self.visit, retry, self.used)
        if self.used and record.kind == "agent":  # its cost is that of every attempt
            paid = self.visit.meta
            record = dataclasses.replace(record, **paid.record_fields() if paid else {"cost_usd": None, "tokens": None})
        if self.contest is not None and not self.meter.win(self.contest, self.name):
            return dataclasses.replace(record, outputs={}, lost=True, route=()), "lost", {"routes": {self.name: []}}
        update: dict[str, Any] = {"values": values}
        decision = self.role.decision
        if decision is not None:
            route, capped = decision.route(context(self.mas, self.name, state, values, self.meter))
            record = dataclasses.replace(record, route=tuple(route), capped=capped)
            update["routes"] = {self.name: route}
        return record, "ok", update

    def end(self, record: AgentRecord, status: str, **update: Any) -> dict[str, Any]:
        """Stamp the visit's record, keep it on the meter, and emit the visit's end."""
        stamps = {**self.here, "retries": self.used.total()} if self.mas.version == TYPED_VERSION else {}
        record = dataclasses.replace(record, latency_s=time.perf_counter() - self.started, **stamps)
        self.meter.keep(record, self.mas)
        self.meter.emit("end", self.name, status=status, cost_usd=record.cost_usd, **self.here)
        return {**update, "records": [record]}

    def failed(self, error: Exception) -> dict[str, Any] | None:
        """Keep a failed visit's record and return its update; ``None`` when the error goes on.

        A contestant the win cut keeps a ``lost`` record. An error that ends
        the run, or any error in a plain system, keeps no record here.
        """
        if self.contest is not None and isinstance(error, RaceLost):
            return self.lost_race(error)
        kind = kind_of(error)
        stopped = kind is ErrorKind.STOPPED
        cut = stopped and bool(self.visit.metas or self.visit.inner)
        if self.mas.version != TYPED_VERSION or (kind in RUN_ENDS and not cut) or isinstance(error, Unanswered):
            self.meter.emit("end", self.name, status="stopped" if stopped else "failed", **self.here)
            return None
        target = None if self.role.decision is None or cut else self.role.decision.on_error(kind)
        record = self.failed_record(error, kind, target)
        if cut:  # the answer received before the cut
            record = dataclasses.replace(record, raw_response=error.text if isinstance(error, Stopped) else "")
        failed = self.end(record, "stopped" if stopped else "failed" if target is None else "routed")
        return self.onward(failed, kind, target)

    def failed_record(self, error: BaseException, kind: ErrorKind, target: str | None) -> AgentRecord:
        """Return the record of a typed visit that failed: no outputs, the route taken, and what it paid.

        The cost and tokens are those of every call the visit made; a script node's are
        ``0``, and a subsystem's those of its inner trace, which the record holds.
        """
        node, visit = self.mas.nodes[self.name], self.visit
        meta = visit.meta
        paid: dict[str, Any] = meta.record_fields() if meta is not None else {}
        if isinstance(node, ScriptNode):
            paid["cost_usd"] = 0.0
        elif visit.inner is not None:
            paid.update(paid_inside(visit.inner))
        paid["error_kind"] = kind
        return AgentRecord(
            agent=self.name,
            step=-1,
            prompt="",
            rendered_prompt="",
            inputs={},
            outputs={},
            kind=KINDS[type(node)],
            error=f"{type(error).__name__}: {error}",
            route=None if target is None else (target,),
            inner=visit.inner,
            **paid,
        )

    def lost_race(self, error: RaceLost) -> dict[str, Any]:
        """Keep the ``lost`` record of a contestant whose call the win cut: what it paid and the answer so far.

        A contestant that lost before it made any call paid nothing: its cost is ``0.0`` and its tokens are zero,
        not unknown, so the run's cost stays known.
        """
        record = self.failed_record(error, ErrorKind.STOPPED, None)
        if not self.visit.metas and self.visit.inner is None:
            record = dataclasses.replace(record, cost_usd=0.0, tokens=TokenUsage())
        record = dataclasses.replace(record, error=None, error_kind=None, raw_response=error.text, lost=True)
        return self.end(dataclasses.replace(record, route=()), "lost", routes={self.name: []})

    def others_race_on(self, kind: ErrorKind) -> bool:
        """Count a failed contestant out of its race; return whether other contestants still race on."""
        if self.contest is None or kind is ErrorKind.STOPPED:
            return False
        return self.meter.fail(self.contest) < self.entrants

    def onward(self, failed: dict[str, Any], kind: ErrorKind, target: str | None) -> dict[str, Any] | None:
        """Where a failed visit goes: the others race on, its error edge routes it, or (``None``) the error goes on."""
        if self.others_race_on(kind):
            return {**failed, "routes": {self.name: []}}
        if target is None:
            return None
        if self.role.writes_error:
            message = failed["records"][0].error
            failed["values"] = {"error": {"kind": kind.value, "message": message, "node": self.name}}
        return {**failed, "routes": {self.name: [target]}}


def attempts(
    body: NodeBody, state: MASState, visit: VisitMeter, retry: Mapping[str, int], used: Counter[str]
) -> tuple[AgentRecord, dict[str, Any]]:
    """Run a visit's body; run it again on an error whose kind ``retry`` names, while attempts are left (``used``)."""
    while True:
        try:
            return body(state, visit)
        except GraphBubbleUp:
            raise
        except Exception as error:
            kind = kind_of(error).value
            if used[kind] >= retry.get(kind, 0):
                raise
            used[kind] += 1


def paid_inside(trace: Trace) -> dict[str, Any]:
    """Return a subsystem record's cost and tokens: its inner records' summed, ``None`` when any of them is unknown."""
    tokens = [record.tokens for record in trace.records]
    known = cast("list[TokenUsage]", tokens)
    return {"cost_usd": trace.cost_usd, "tokens": None if not tokens or None in tokens else sum(known[1:], known[0])}


@dataclasses.dataclass(frozen=True)
class Decision:
    """Where a typed node with conditional or error edges goes after a visit.

    Attributes:
        plain: Targets taken after every visit that did not fail.
        choices: The ordered when-group: ``when``, ``while`` and ``switch``
            edges, each with its predicate (a switch compares its path with its
            case). The first that holds is taken.
        otherwise: The ``else`` target, taken when no choice is.
        errors: The error edges, in order.
    """

    plain: tuple[str, ...]
    choices: tuple[tuple[Edge, Predicate], ...]
    otherwise: str | None
    errors: tuple[Edge, ...]

    @classmethod
    def of(cls, edges: list[Edge], predicates: Mapping[Edge, Predicate]) -> Decision:
        """Build the decision of one node from its out-edges, in declared order, and the check's predicates."""
        choices = []
        for edge in edges:
            if edge.kind is EdgeKind.SWITCH:
                compare = ("cmp", "==", predicates[edge].tree, ("lit", edge.case))
                choices.append((edge, Predicate(f"{edge.switch} == {edge.case!r}", compare)))
            elif edge.kind in (EdgeKind.WHEN, EdgeKind.WHILE):
                choices.append((edge, predicates[edge]))
        return cls(
            plain=tuple(edge.target for edge in edges if edge.kind in (EdgeKind.PLAIN, EdgeKind.FIRST)),
            choices=tuple(choices),
            otherwise=next((edge.target for edge in edges if edge.kind is EdgeKind.ELSE), None),
            errors=tuple(edge for edge in edges if edge.kind is EdgeKind.ERROR),
        )

    def route(self, ctx: Context) -> tuple[list[str], bool]:
        """Return the targets after a visit that did not fail, and whether a ``while`` cap was hit.

        A ``while`` edge that holds while its target has run ``max_visits``
        times is skipped and marks the visit capped; the loop's exit is then
        the ``else`` target, since the other choices were written for the case
        where the loop's condition does not hold.
        """
        exit_ = [*self.plain, *([self.otherwise] if self.otherwise else [])]
        for edge, predicate in self.choices:
            if not predicate.evaluate(ctx):
                continue
            if edge.kind is EdgeKind.WHILE and ctx.visits.get(edge.target, 0) >= cast("int", edge.max_visits):
                return exit_, True
            return [*self.plain, edge.target], False
        return exit_, False

    def on_error(self, kind: ErrorKind) -> str | None:
        """Return the target of the first error edge routing ``kind``."""
        for edge in self.errors:
            if ANY_ERROR in edge.errors or kind.value in edge.errors:
                return edge.target
        return None


def context(mas: MAS, name: str, state: MASState, writes: dict[str, Any], meter: RunMeter) -> Context:
    """Return what a node's predicates see: its fresh writes, its visit counted, the spend so far.

    A chain's head has run as often as the chain has fanned out.
    """
    visits = Counter(record.agent for record in state["records"])
    visits[name] += 1
    passes = cast("ChainState", state).get("items", {})
    for head in system_chains(mas):
        visits[head] = passes.get(head, {}).get("pass", 0)

    def call(function: str, args: tuple[Any, ...]) -> bool:
        spec, source = mas.resolve_callable(ScriptNode(function, function))
        produced = run_script(spec, source, dict(zip(spec.reads, args, strict=True)))
        return cast("bool", next(iter(produced.values())))

    return Context(
        values={"run": run_value(meter, mas), **state["values"], **writes},
        visits=visits,
        node=name,
        cost_usd=meter.cost_usd,
        elapsed_s=meter.elapsed_s,
        call=call,
    )
