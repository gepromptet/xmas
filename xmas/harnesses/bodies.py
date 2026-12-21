"""What a script node and a subsystem do in one visit, and the choice of a node's body."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Any, cast

from langgraph.errors import GraphBubbleUp
from langgraph.types import interrupt

from xmas.errors import (
    BadFormat,
)
from xmas.harnesses.records.trace import AgentRecord
from xmas.harnesses.tools import run_script
from xmas.topologies.check import script_maps
from xmas.topologies.nodes.agent import Agent
from xmas.topologies.nodes.script import ScriptNode
from xmas.values import JSON, ValueType, plain, render_value

if TYPE_CHECKING:  # pragma: no cover
    from collections.abc import Callable, Mapping

    from xmas.harnesses.budget import VisitMeter
    from xmas.mas import MAS
    from xmas.topologies.nodes.subsystem import SubsystemNode
from xmas.harnesses.agent_calls import agent_body
from xmas.harnesses.asking import alone, open_questions
from xmas.harnesses.results import failed_trace, records_since, trace_from_state
from xmas.harnesses.state import (
    AskState,
    MASState,
    NodeBody,
    Paused,
    current_asking,
    current_item,
    initial_state,
    pauses,
    run_config,
    run_value,
)
from xmas.harnesses.visit import paid_inside

__all__ = [
    "node_body",
    "raw",
    "script_body",
    "subsystem_body",
    "subsystem_wait",
]


def node_body(mas: MAS, node: Agent | ScriptNode | SubsystemNode, types: Mapping[str, ValueType]) -> NodeBody:
    """Build what an agent, a script node or a subsystem does in one visit."""
    if isinstance(node, Agent):
        return agent_body(mas, node, types)
    return script_body(mas, node, types) if isinstance(node, ScriptNode) else subsystem_body(node, types)


def script_body(mas: MAS, step: ScriptNode, types: Mapping[str, ValueType]) -> NodeBody:
    """Build what a script node does in one visit: read its parameters, run its callable, write.

    The meter's wall and cost limits are checked first; a script node makes no model
    call, so it counts none. A parameter whose value is not in the state is
    left out and takes its default.
    """
    spec, source = mas.resolve_callable(step)
    read_map, write_map = script_maps(step, spec)
    reads_run = "run" in read_map.values()

    def body(state: MASState, meter: VisitMeter) -> tuple[AgentRecord, dict[str, Any]]:
        meter.run.check_boundary()
        values = {**state["values"], "run": run_value(meter.run, mas)} if reads_run else state["values"]
        arguments: dict[str, Any] = {}
        inputs: dict[str, str] = {}
        for parameter, name in read_map.items():
            inputs[name] = render_value(values.get(name), types[name], present=name in values)
            if name in values:
                arguments[parameter] = values[name]
        try:
            produced = run_script(spec, source, arguments)
        except BadFormat as error:
            raise BadFormat(step.name, error.problems, error.meta) from error
        writes = {write_map[write]: value for write, value in produced.items()}
        outputs = {name: render_value(value, types[name]) for name, value in writes.items()}
        record = AgentRecord(
            agent=step.name,
            step=-1,
            prompt="",
            rendered_prompt="",
            inputs=inputs,
            outputs=outputs,
            raw_response=raw(outputs, writes),
            cost_usd=0.0,  # a script node makes no model call
            kind="script",
        )
        return record, writes

    return body


def raw(outputs: dict[str, str], writes: dict[str, Any]) -> str:
    """Return a node's raw response: its one rendered write, or all its writes as one JSON object."""
    return next(iter(outputs.values())) if len(outputs) == 1 else render_value(plain(writes), JSON)


def subsystem_body(subsystem: SubsystemNode, types: Mapping[str, ValueType], *, resumes: bool = False) -> NodeBody:
    """Build what a subsystem does in one visit: run its inner system from the mapped values.

    The inner system runs on the outer run's meter, which adopts it, so its
    calls count against the outer budget, and on the chain item the subsystem works
    on, if any. Its failure raises out of the subsystem, so the subsystem's own error edges
    route by the inner error's kind; the visit keeps the inner trace so far for
    the subsystem's failed record.

    An inner system that can pause runs as a root run of its own thread,
    ``<thread>/<box>/<visit>``; a pause there raises :class:`Paused`, and the
    subsystem's wait node (``resumes``) resumes the thread once its questions are
    answered and finishes the visit.
    """
    inner: MAS = subsystem.system
    pausing = pauses(inner)

    def body(state: MASState, visit: VisitMeter) -> tuple[AgentRecord, dict[str, Any]]:
        run = visit.run
        run.check_boundary()
        run.adopt(inner)
        values = state["values"]
        given = {inside: values[outside] for inside, outside in subsystem.reads.items() if outside in values}
        marker = cast("AskState", state)["asks"][subsystem.name] if resumes else None
        query = marker["query"] if marker is not None else render_value(plain(given), JSON)
        kept = len(run.records_of(inner))
        item = current_item()
        try:
            if marker is not None:
                here = dataclasses.replace(current_asking(), thread=marker["thread"], scope=marker["scope"])
                result = alone(inner, run, here, item)
                while "__interrupt__" in result:
                    interrupt({"questions": open_questions(result)})
                    result = alone(inner, run, here, item)
            elif pausing:
                asking, number = (
                    current_asking(),
                    1 + sum(record.agent == subsystem.name for record in state["records"]),
                )
                thread, scope = (
                    f"{asking.thread}/{subsystem.name}/{number}",
                    f"{asking.scope}/{subsystem.name}/{number}",
                )
                here = dataclasses.replace(asking, thread=thread, scope=scope)
                result = alone(inner, run, here, item, initial_state(given, inner.prompts()))
                if "__interrupt__" in result:
                    raise Paused({"thread": thread, "scope": scope, "query": query, "visit": number})
            else:
                config = run_config(inner, run, item=item)
                result = inner.compiled.invoke(initial_state(given, inner.prompts()), config=config)
        except GraphBubbleUp:
            raise
        except Exception as error:  # a subsystem in a chain: its siblings' inner records sit on the same list
            visit.inner = failed_trace(inner, query, error, run, records_since(run, inner, kept, item))
            raise
        trace, produced = trace_from_state(inner, query, result, run), result["values"]
        writes = {outside: produced.get(inside) for inside, outside in subsystem.writes.items()}
        outputs = {
            outside: render_value(writes[outside], types[outside], present=inside in produced)
            for inside, outside in subsystem.writes.items()
        }
        record = AgentRecord(
            agent=subsystem.name,
            step=-1,
            prompt="",
            rendered_prompt="",
            inputs={
                outside: render_value(values.get(outside), types[outside], present=outside in values)
                for outside in subsystem.reads.values()
            },
            outputs=outputs,
            usage=trace.usage,
            raw_response=raw(outputs, writes),
            kind="subsystem",
            inner=trace,
            **paid_inside(trace),
        )
        return record, writes

    return body


def subsystem_wait(name: str, finish: Callable[[MASState], dict[str, Any]]) -> Callable[[MASState], dict[str, Any]]:
    """Build a pausing subsystem's wait node: it finishes a visit whose inner run paused, and passes any other by."""

    def wait(state: MASState) -> dict[str, Any]:
        marker = cast("AskState", state).get("asks", {}).get(name)
        finished = sum(record.agent == name for record in state["records"])
        return finish(state) if marker is not None and marker["visit"] > finished else {}

    return wait
