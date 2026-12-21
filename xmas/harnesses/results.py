"""From a finished or failed run to its trace."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Any

from xmas.bundles.spec import VERSION_2
from xmas.harnesses.records.health import summarize
from xmas.harnesses.records.trace import AgentRecord, Trace
from xmas.topologies.graph import END
from xmas.values import render_value

if TYPE_CHECKING:  # pragma: no cover
    from xmas.harnesses.budget import RunMeter
    from xmas.mas import MAS
from xmas.harnesses.state import kind_of
from xmas.topologies.check import system_chains

__all__ = [
    "build_trace",
    "failed_trace",
    "final_output",
    "records_since",
    "trace_from_state",
]


def final_output(mas: MAS, records: list[AgentRecord]) -> str:
    """Return the rendered write of the terminal node that ran last, or ``""`` if none ran.

    A terminal with several writes gives them as one JSON object.
    """
    terminals = set(mas.graph.predecessors(END))
    ran = [record for record in records if record.agent in terminals and record.error is None]
    if not ran:
        return ""
    outputs = ran[-1].outputs
    return next(iter(outputs.values())) if len(outputs) == 1 else ran[-1].raw_response


def build_trace(mas: MAS, query: str, records: list[AgentRecord], meter: RunMeter, **ending: Any) -> Trace:
    """Number a run's records and summarize its health; the budget entry is the meter owner's alone.

    The meter owner's typed trace carries the run's id and the system's ``describe()`` id.
    """
    numbered = tuple(dataclasses.replace(record, step=index) for index, record in enumerate(records))
    values = mas.info.types if mas.info is not None else {"query", *(a.output for a in mas.agents.values())}
    chains = {head: (chain.nodes, dict(chain.each.item_budget or {})) for head, chain in system_chains(mas).items()}
    health = summarize(
        numbered,
        meter=meter if mas is meter.owner else None,
        settings=mas.health,
        while_edges=mas.while_edges,
        values=values,
        chains=chains,
    )
    if mas.version == VERSION_2 and mas is meter.owner:
        ending.update(run_id=meter.run_id, graph_id=meter.graph_id)
    return Trace(query=query, records=numbered, health=health, **ending)


def trace_from_state(mas: MAS, query: str, result: Any, meter: RunMeter) -> Trace:
    """Assemble a trace from a finished run's state, or from the error that ended it.

    With declared ``outputs`` the trace holds each one's final value, ``None``
    when nothing wrote it, and its output renders the first.
    """
    if isinstance(result, BaseException):
        return failed_trace(mas, query, result, meter)
    outputs = mas.outputs
    if not outputs:
        return build_trace(mas, query, result["records"], meter, output=final_output(mas, result["records"]))
    values = result["values"]
    first, vtype = next(iter(outputs.items()))
    output = render_value(values.get(first), vtype, present=first in values)
    return build_trace(mas, query, result["records"], meter, output=output, outputs={n: values.get(n) for n in outputs})


def failed_trace(
    mas: MAS, query: str, error: BaseException, meter: RunMeter, records: list[AgentRecord] | None = None
) -> Trace:
    """Assemble a failed run's trace from ``records``, by default the records its meter kept for ``mas``."""
    return build_trace(
        mas,
        query,
        meter.records_of(mas) if records is None else records,
        meter,
        output="",
        error=f"{type(error).__name__}: {error}",
        error_kind=kind_of(error),
    )


def records_since(meter: RunMeter, mas: MAS, start: int, item: tuple[int, str | None] | None) -> list[AgentRecord]:
    """Return the records the meter kept for ``mas`` from ``start`` on, only ``item``'s when it names a chain item.

    ``start`` skips the records of earlier runs on the meter (an adopted subsystem
    system's earlier visits).
    """
    records = meter.records_of(mas)[start:]
    return records if item is None else [record for record in records if record.item == item[0]]
