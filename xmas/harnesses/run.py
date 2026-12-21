"""Compile a MAS and run it.

The topology compiles to a LangGraph state graph here and nowhere else. No type
from langgraph crosses back out: callers receive a :class:`~xmas.harnesses.records.trace.Trace`,
which is xmas's own data.

Each run gets its own :class:`~xmas.harnesses.budget.RunMeter`, handed to the nodes in the
run config under :data:`RUN_KEY`. Nodes check the budget on it before each call
and keep every finished visit's record there, so a failed run still returns
what it did. When the system's store is a file, the meter also writes each
record, event and model call to the run's :class:`~xmas.harnesses.records.store.RunLog` as it
happens, and the run's start and end are written beside them.

In a typed system values are typed and render by
:func:`~xmas.values.render_value`; script nodes run callables; a json agent answers in
its answer form, with one retry; an agent reading an image or audio sends it to
its model as a content part, and an agent writing an image keeps the model's
picture in :func:`~xmas.media.store`; a node with conditional or error edges
routes by a :class:`Decision` after each visit; a join is a barrier that runs
once per pass, after all its groups, where a plain system defers; and a subsystem runs a
whole inner system as one node, on the outer run's meter.

A ``for each`` chain compiles to three nodes around its head ``h``:
``__each__.h.in`` starts a pass and fans the list out with one ``Send`` per
item, ``__each__.h`` runs the chain's own system on one item, and
``__each__.h.out`` gathers each write into a list aligned to the items. Every
record a chain's item makes carries the item, and records keep the order of the
items, however the items finish; an item resumed after a pause adds its records
when it ends, after those of the items that ended before the pause.

A system with people in it (a :class:`~xmas.topologies.nodes.human.HumanNode` at any depth) can
pause. A human ``h`` compiles to two nodes: ``h`` asks (it fills the question,
keeps it in the run's :class:`~xmas.harnesses.records.store.Store` and calls the host's asker
once) and the deferred ``h.wait`` takes the answer, so every other branch ends
or reaches its own question first. A wait without an answer interrupts the
graph; the run returns a trace with status ``paused`` and the open questions in
``Trace.pause``, its checkpoints in the store under the run's id, and
:func:`resume` goes on from there, in this process or after a restart. A chain
or subsystem holding a human runs its inner system as a root run of its own thread,
so a pause inside it returns instead of holding the outer step; the
container's deferred ``wait`` node resumes only the paused threads.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, cast

from langchain_core.runnables.config import get_executor_for_config
from langgraph.graph import StateGraph
from langgraph.types import Command

from xmas.errors import (
    RunStatus,
    Stopped,
)
from xmas.harnesses.budget import RUNNING, RunMeter
from xmas.harnesses.records.store import RunLog, Store
from xmas.topologies.check import script_maps
from xmas.topologies.edges.edge import EdgeKind
from xmas.topologies.graph import END, START, TYPED_VERSION, join_nodes
from xmas.topologies.nodes.human import HumanNode, Pause, Question, answer_value
from xmas.values import JSON, check_value, coerce_asset, plain, render_value

if TYPE_CHECKING:  # pragma: no cover
    from collections.abc import Callable, Mapping, Sequence

    from xmas.harnesses.budget import Budget
    from xmas.harnesses.records.trace import Event, Trace
    from xmas.mas import MAS
    from xmas.topologies.nodes.agent import Agent
    from xmas.topologies.nodes.script import ScriptNode
    from xmas.topologies.nodes.subsystem import SubsystemNode
from xmas.harnesses.asking import answered, build_human_nodes, keep, open_questions, resume_map
from xmas.harnesses.bodies import node_body, raw, subsystem_body, subsystem_wait
from xmas.harnesses.results import build_trace, failed_trace, trace_from_state
from xmas.harnesses.state import (
    BATCH_QUERIES,
    Asking,
    AskState,
    ChainAskState,
    ChainState,
    MASState,
    initial_state,
    pauses,
    run_config,
)
from xmas.harnesses.visit import Decision, NodeRole, wrap
from xmas.harnesses.wiring import out_edges, wire_plain, wire_typed
from xmas.topologies.check import node_owner, node_types, system_chains

__all__ = [
    "advance",
    "answer",
    "check_inputs",
    "compile_mas",
    "invoke_batch",
    "log",
    "query_text",
    "reads",
    "resume",
    "run_all",
    "run_many",
    "run_node",
    "run_state",
    "stop",
    "withdraw",
]


def compile_mas(mas: MAS) -> Any:
    """Compile a MAS topology into an executable graph.

    In a plain system, agents identified by :func:`xmas.topologies.graph.join_nodes` are
    deferred, so a node fed by predecessors at unequal depth runs once per
    query rather than once per wave of arriving inputs. In a typed system a node
    with conditional or error edges gets a :class:`Decision`, a join is a
    barrier that runs its node once per pass, and a chain is its three nodes in
    place of its members, on :class:`ChainState`. A human is its asking node
    and its deferred wait node (:func:`build_human_nodes`), and so is a subsystem that can
    pause (its own node and :func:`subsystem_wait`); either adds the ``asks``
    channel.
    """
    chains = system_chains(mas)
    members = {name for chain in chains.values() for name in chain.nodes}
    human_nodes = {name: human for name, human in mas.human_nodes.items() if name not in members}
    holding = [name for name, node in mas.subsystem_nodes.items() if name not in members and pauses(node.system)]
    if human_nodes or holding:
        schema: type[MASState] = ChainAskState if chains else AskState
    else:
        schema = ChainState if chains else MASState
    builder: StateGraph[MASState, Any, MASState, MASState] = StateGraph(schema)
    types = mas.info.types if mas.info is not None else {}
    nodes: dict[str, Agent | ScriptNode | SubsystemNode] = {**mas.agents, **mas.script_nodes, **mas.subsystem_nodes}
    bodies = {name: node_body(mas, node, types) for name, node in nodes.items() if name not in members}

    out = out_edges(mas) if mas.version == TYPED_VERSION else {}
    races = mas.info.races if mas.info is not None else {}
    racing = {name: (source, len(names)) for source, names in races.items() for name in names}
    decisions = {  # a contestant decides too: only the winner goes on
        source: Decision.of(edges, mas.checked().predicates)
        for source, edges in out.items()
        if source in racing or any(e.kind not in (EdgeKind.PLAIN, EdgeKind.FIRST) for e in edges)
    }
    deferred = join_nodes(mas.graph) if mas.version != TYPED_VERSION else set()
    writes_error = mas.version == TYPED_VERSION and reads(mas, "error")
    for name, body in bodies.items():
        role = NodeRole(decisions.get(name), writes_error=writes_error, race=racing.get(name))
        node = wrap(mas, name, body, role)
        # mypy rejects a TypedDict schema here; langgraph documents it as the usage.
        builder.add_node(name, node, defer=name in deferred, input_schema=schema)  # type: ignore[arg-type]
    for name in holding:
        body = subsystem_body(mas.subsystem_nodes[name], types, resumes=True)
        role = NodeRole(decisions.get(name), writes_error=writes_error, starts=False, race=racing.get(name))
        finish = wrap(mas, name, body, role)
        builder.add_node(f"{name}.wait", subsystem_wait(name, finish), defer=True, input_schema=schema)  # type: ignore[arg-type]
    for name, human in human_nodes.items():
        ask, wait = build_human_nodes(mas, human, types)
        finish = wrap(mas, name, wait, NodeRole(decisions.get(name), writes_error=writes_error, starts=False))
        builder.add_node(name, ask, input_schema=schema)  # type: ignore[arg-type]
        builder.add_node(f"{name}.wait", finish, defer=True, input_schema=schema)  # type: ignore[arg-type]
    waits = {name: f"{name}.wait" for name in [*human_nodes, *holding]}
    for name, wait_node in waits.items():
        builder.add_edge(name, wait_node)
    if mas.version == TYPED_VERSION:
        wire_typed(builder, mas, out, set(decisions), waits)
    else:
        wire_plain(builder, mas)
    return builder.compile()


def reads(mas: MAS, value: str) -> bool:
    """Return whether any agent, script node or predicate of a typed system reads ``value``."""
    reads = {path[0] for predicate in mas.checked().predicates.values() for path in predicate.paths()}
    reads.update(*(agent.reads.values() for agent in mas.agents.values()))
    reads.update(*(script_maps(step, mas.resolve_callable(step)[0])[0].values() for step in mas.script_nodes.values()))
    return value in reads


def run_many(mas: MAS, queries: list[str], prompts: list[dict[str, str]]) -> list[Trace]:
    """Run a MAS over parallel lists of inputs and prompt sets.

    Every item runs once, with its own meter and budget. An item that fails
    becomes a failed trace that keeps its finished records; the others are
    unaffected. No one answers later: a question the asker does not answer at
    once takes its default, else fails the item.
    """
    return run_all(mas, list(queries), prompts)


def run_state(
    mas: MAS,
    values: Mapping[str, Any],
    prompts: dict[str, str],
    on_event: Callable[[Event], None] | None = None,
    run_id: str | None = None,
) -> Trace:
    """Run a MAS on its declared inputs with a given prompt set; a failure is recorded in the trace, not raised.

    A typed system takes exactly its inputs, each fitting its type; a
    :class:`~pathlib.Path` given for a media input is referenced where it is
    (:func:`~xmas.values.coerce_asset`), its sha256 checked whenever it is
    read. A plain system takes text values, ``query`` among them as
    ``run`` gives it. ``on_event`` is called with each event of the run, on the
    run's threads. The trace's query is the ``query`` value, else the values as
    one line of JSON. ``run_id`` names the run, a new random id when ``None``.

    A system that can pause (:func:`pauses`) runs on its store under the run's
    id: a question not answered by the time every other branch has ended
    returns a ``paused`` trace, which :func:`resume` continues.

    Raises:
        ValueError: Before any call, listing every input missing, extra or of
            the wrong type; or, for a system that can pause, when ``run_id``
            holds a ``/`` (the threads of a run's items and subsystems) or the
            store holds a run with it.
    """
    if mas.version == TYPED_VERSION:
        values = {
            name: coerce_asset(value, mas.inputs[name]) if name in mas.inputs else value
            for name, value in values.items()
        }
    check_inputs(mas, values)
    query = query_text(values)
    if not pauses(mas):
        return run_all(mas, [dict(values)], [prompts], on_event, run_id)[0]
    store = mas.runs()
    run_id = run_id or uuid.uuid4().hex
    if "/" in run_id:
        raise ValueError(f"Run id {run_id!r} holds a '/', which names the threads of a run's items and subsystems.")
    graph_id = mas.describe()["id"]
    meter = RunMeter(mas.budget, owner=mas, listener=on_event, graph_id=graph_id, run_id=run_id)
    try:
        store.begin(run_id, graph_id, query)
    except BaseException:
        meter.close()
        raise
    log(meter, store)
    asking = Asking(store, mas.asker, run_id, run_id, run_id)
    return advance(mas, query, initial_state(dict(values), prompts), meter, asking)


def resume(
    mas: MAS,
    run_id: str,
    answers: Mapping[str, Mapping[str, Any]] | None = None,
    on_event: Callable[[Event], None] | None = None,
) -> Trace:
    """Continue a paused run, after keeping ``answers`` (``{question id: answer}``) as :func:`answer` does.

    The run goes on from its checkpoints in the system's store, in this
    process or a new one, with the prompts it paused with. Its budget counts
    on from what it had used (:meth:`~xmas.harnesses.budget.RunMeter.seed`), the wait
    left out of its wall time. A question past its deadline takes its default;
    a question neither answered nor due stays open, and the run pauses again
    if it reaches nothing else.

    Raises:
        ValueError: If the store has no such run, the run is not paused, the
            system is not the one that paused (its ``describe()`` id), an
            answer does not fit, or no open question is answered or due.
    """
    store = mas.runs()
    row = store.run(run_id)
    if row is None:
        raise ValueError(f"{store!r} has no run {run_id!r}.")
    if row.status != "paused":
        raise ValueError(f"Run {run_id!r} is {row.status}, not paused.")
    graph_id = mas.describe()["id"]
    if row.system_id != graph_id:
        raise ValueError(f"Run {run_id!r} paused in system {row.system_id}, not {graph_id}: resume with that system.")
    if answers:
        answer(mas, run_id, answers)
    if not answered(store, list(row.paused)):
        open_ = ", ".join(repr(question) for question in row.paused)
        raise ValueError(f"Run {run_id!r} waits on {open_}: none is answered or past its deadline.")
    meter = RunMeter(mas.budget, owner=mas, listener=on_event, graph_id=graph_id, run_id=run_id)
    if row.totals is not None:
        meter.seed(row.totals)
    asking = Asking(store, mas.asker, run_id, run_id, run_id, resumed=frozenset(row.paused))
    try:
        snapshot = mas.compiled.copy(update={"checkpointer": store}).get_state(run_config(mas, meter, asking=asking))
        if not snapshot.values:
            raise ValueError(f"{store!r} holds no checkpoint of run {run_id!r}.")
        meter.records.extend(snapshot.values["records"])
        store.save_run(run_id, graph_id, "running", row.paused)
    except BaseException:
        meter.close()
        raise
    log(meter, store)
    query = query_text({name: snapshot.values["values"][name] for name in mas.inputs})
    return advance(mas, query, Command(resume=resume_map(store, snapshot.interrupts)), meter, asking)


def answer(mas: MAS, run_id: str, answers: Mapping[str, Mapping[str, Any]]) -> None:
    """Keep answers to a run's questions, ``{question id: answer}``, whether the run is paused or still running.

    Each answer is checked against its question (:func:`~xmas.topologies.nodes.human.answer_value`);
    a running run takes it when it reaches the question's wait.

    Raises:
        ValueError: If the run is stopped; else listing every problem, keeping
            none of the answers: an id that is no open question of the run, an
            answer that does not fit.
    """
    store = mas.runs()
    run = store.run(run_id)
    if run is not None and run.status == "stopped":
        raise ValueError(f"Run {run_id!r} is stopped: it takes no answers.")
    checked: list[tuple[Question, Mapping[str, Any]]] = []
    problems: list[str] = []
    for question_id_, given in answers.items():
        row = store.question(question_id_)
        if row is None or row.run_id != run_id or row.payload is None:
            problems.append(f"{question_id_!r} is no question of run {run_id!r}")
        elif row.answer is not None:
            problems.append(f"{question_id_!r} is answered already")
        else:
            question = Question.from_dict(row.payload)
            try:
                answer_value(question, given, now=datetime.now(UTC))
            except ValueError as error:
                problems.append(str(error))
            checked.append((question, given))
    if problems:
        raise ValueError("The answers were not kept:\n" + "\n".join(f"- {problem}" for problem in problems))
    for question, given in checked:
        keep(store, question, given)


def stop(mas: MAS, run_id: str, reason: str = "stopped") -> bool:
    """Stop a run: a running one through its meter, a paused one in the store; ``False`` for neither.

    A paused run's row becomes ``stopped`` and each of its open questions is
    withdrawn through the asker's ``withdraw``, when it has one; a running
    run's open questions are withdrawn once it ends (:func:`advance`).
    """
    meter = RUNNING.get(run_id)
    if meter is not None:
        meter.stop(reason)
        return True
    store = mas.runs()
    row = store.run(run_id)
    if row is None or row.status != "paused":
        return False
    store.save_run(run_id, row.system_id, "stopped")
    withdraw(mas, store, run_id, reason)
    return True


def withdraw(mas: MAS, store: Store, run_id: str, reason: str) -> None:
    """Withdraw each unanswered question of a stopped run through the asker's ``withdraw``, when it has one."""
    withdraw = getattr(mas.asker, "withdraw", None)
    for row in store.questions(run_id):
        if withdraw is not None and row.answer is None and row.payload is not None:
            withdraw(Question.from_dict(row.payload), reason)


def advance(mas: MAS, query: str, start: MASState | Command[Any], meter: RunMeter, asking: Asking) -> Trace:
    """Run or resume a run that can pause on its thread, until it ends or waits on questions nobody answered yet.

    Answers that arrive before the run returns (from the asker, or through
    :func:`answer`) resume it here. The run's row keeps its status, the
    questions it waits on and the meter's totals. A run stopped while it ran
    ends ``stopped`` even when it reached a pause, and its open questions are
    withdrawn.
    """
    store = asking.store
    graph = mas.compiled.copy(update={"checkpointer": store})
    config = run_config(mas, meter, asking=asking)
    waiting: list[str] = []
    try:
        result = graph.invoke(start, config=config, durability="exit")
        while "__interrupt__" in result and (ready := resume_map(store, result["__interrupt__"])):
            result = graph.invoke(Command(resume=ready), config=config, durability="exit")
    except Exception as error:  # noqa: BLE001  any failure of the run is its failed trace, never raised
        trace = failed_trace(mas, query, error, meter)
    else:
        if "__interrupt__" in result:
            waiting = open_questions(result)
            questions = tuple(
                Question.from_dict(cast("dict[str, Any]", row.payload))
                for row in store.questions(asking.run_id)
                if row.question_id in waiting
            )
            for question in questions:
                if question.id not in asking.resumed and meter.stopped is None:
                    where = {"item": question.item, "item_key": question.item_key, "visit": question.visit}
                    meter.emit("pause", question.node, question=question.id, **where)
            trace = build_trace(mas, query, result["records"], meter, output="", pause=Pause(asking.run_id, questions))
        else:
            trace = trace_from_state(mas, query, result, meter)
        store.save_run(asking.run_id, cast("str", meter.graph_id), trace.status.value, waiting, meter.totals())
    finally:
        meter.close()
    reason = meter.stopped
    if reason is not None and trace.status in (RunStatus.PAUSED, RunStatus.STOPPED):  # a stop while it ran or paused
        if trace.pause is not None:
            trace = failed_trace(mas, query, Stopped(reason), meter)
        store.save_run(asking.run_id, cast("str", meter.graph_id), "stopped", (), meter.totals())
        withdraw(mas, store, asking.run_id, reason)
    if meter.log is not None:
        meter.log.end(trace, meter.totals())
    return trace


def log(meter: RunMeter, store: Store) -> None:
    """Give the meter its run's log, when the store is a file: one in memory logs nothing."""
    if store.path is not None:
        meter.log = RunLog(store, meter.run_id)


def query_text(values: Mapping[str, Any]) -> str:
    """Return a run's query: the ``query`` text, else the values as one line of JSON."""
    return values["query"] if isinstance(values.get("query"), str) else render_value(plain(dict(values)), JSON)


def check_inputs(mas: MAS, values: Mapping[str, Any]) -> None:
    """Refuse values that are not the system's inputs, listing every problem."""
    if mas.version != TYPED_VERSION:
        problems = [] if "query" in values else ["input 'query' is missing"]
        problems += [f"{name!r} is not text" for name, value in values.items() if not isinstance(value, str)]
    else:
        problems = [f"input {name!r} is missing" for name in mas.inputs if name not in values]
        problems += [f"{name!r} is no input of {sorted(mas.inputs)}" for name in values if name not in mas.inputs]
        problems += [
            f"input {name!r} is not {vtype}: {problem}"
            for name, vtype in mas.inputs.items()
            if name in values and (problem := check_value(values[name], vtype)) is not None
        ]
    if problems:
        lines = "\n".join(f"- {problem}" for problem in problems)
        raise ValueError(f"The values do not fit the system's inputs:\n{lines}")


def run_all(
    mas: MAS,
    starts: list[str | Mapping[str, Any]],
    prompts: list[dict[str, str]],
    on_event: Callable[[Event], None] | None = None,
    run_id: str | None = None,
) -> list[Trace]:
    """Run each start (a query or the input values) with its prompt set, on a meter of its own.

    A trace's query is the start's query (:func:`query_text`).

    Each run is logged to the system's store when it is a file (:class:`~xmas.harnesses.records.store.RunLog`).
    A system that can pause runs unattended here: its questions go to its
    asker, and its chains and subsystems keep their threads in that file, else
    in a store of the batch's own, in memory.

    Raises:
        ValueError: When ``run_id`` names a run the file holds already.
    """
    if not starts:
        return []
    queries = [start if isinstance(start, str) else query_text(start) for start in starts]
    store = mas.runs()
    system_id = mas.describe()["id"] if mas.version == TYPED_VERSION or store.path is not None else None
    graph_id = system_id if mas.version == TYPED_VERSION else None
    meters = [RunMeter(mas.budget, owner=mas, listener=on_event, graph_id=graph_id, run_id=run_id) for _ in starts]
    states = [initial_state(start, prompt_set) for start, prompt_set in zip(starts, prompts, strict=True)]
    graph, configs, durable = mas.compiled, [run_config(mas, meter) for meter in meters], {}
    if pauses(mas):
        threads, asker = store if store.path is not None else Store(), mas.asker
        askings = [Asking(threads, asker, m.run_id, m.run_id, m.run_id, unattended=True) for m in meters]
        configs = [run_config(mas, meter, asking=asking) for meter, asking in zip(meters, askings, strict=True)]
        graph, durable = graph.copy(update={"checkpointer": threads}), {"durability": "exit"}
    try:
        if store.path is not None:
            for meter, query in zip(meters, queries, strict=True):
                store.begin(meter.run_id, cast("str", system_id), query)
                log(meter, store)
        results = invoke_batch(graph, states, configs, durable)
    finally:
        for meter in meters:
            meter.close()
    traces = [
        trace_from_state(mas, query, result, meter)
        for query, result, meter in zip(queries, results, meters, strict=True)
    ]
    for meter, trace in zip(meters, traces, strict=True):
        if meter.log is not None:
            meter.log.end(trace, meter.totals())
    return traces


def invoke_batch(
    graph: Any, states: Sequence[MASState], configs: Sequence[dict[str, Any]], durable: Mapping[str, Any]
) -> list[Any]:
    """Invoke the graph on each state with its config, :data:`BATCH_QUERIES` at a time, as ``graph.batch`` would.

    ``graph.batch`` takes its width from the first run's ``max_concurrency``,
    which here sizes each run's own branch pool, so the batch runs on a pool of
    its own. A query that fails returns its error, which becomes its failed trace.
    """

    def invoke(state: MASState, config: dict[str, Any]) -> Any:
        try:
            return graph.invoke(state, config, **durable)
        except Exception as error:  # noqa: BLE001  a failed query is its failed trace, as in batch(return_exceptions=True)
            return error

    if len(states) == 1:
        return [invoke(states[0], configs[0])]
    with get_executor_for_config({"max_concurrency": BATCH_QUERIES}) as executor:
        return list(executor.map(invoke, states, configs))


def run_node(mas: MAS, node: str, values: Mapping[str, Any], *, budget: Budget | None = None) -> Trace:
    """Run one node on given values, as one visit of a run would, and return the trace of that visit.

    ``values`` are the node's reads by value name, each checked against its
    type. A read left out renders as absent, as at a visit before anything
    wrote it; ``run`` comes from the visit's own meter, and ``error`` is given
    like any read. A member of a ``for each`` chain runs in the system an item
    runs. No edge out of the node is followed, so no predicate runs, and an
    error fails the trace with its kind. The visit runs on a meter of its own
    under ``budget``. The trace's ``outputs`` hold the node's writes, typed.

    Raises:
        ValueError: Before any call, for a node inside a subsystem, a human node, a
            name that is no node, or values that are not its reads or do not
            fit their types.
    """
    system = node_owner(mas, node)
    target = system.nodes[node]
    if isinstance(target, HumanNode):
        raise ValueError(f"node {node!r} is a human node: it asks a person and takes no example")
    reads, writes = node_types(system, target)
    problems = [f"{name!r} is no read of {node!r}, which reads {sorted(reads)}" for name in values if name not in reads]
    problems += [
        f"{name!r} is not {reads[name]}: {problem}"
        for name, value in values.items()
        if name in reads and (problem := check_value(value, reads[name])) is not None
    ]
    if problems:
        raise ValueError(f"The values do not fit node {node!r}:\n" + "\n".join(f"- {line}" for line in problems))
    types = system.info.types if system.info is not None else {}
    builder: StateGraph[MASState, Any, MASState, MASState] = StateGraph(MASState)
    builder.add_node(node, wrap(system, node, node_body(system, target, types)), input_schema=MASState)  # type: ignore[arg-type]
    builder.add_edge(START, node)
    builder.add_edge(node, END)
    meter = RunMeter(budget, owner=system)
    query = query_text(values)
    try:
        state = initial_state(dict(values), system.prompts())
        graph: Any = builder.compile()
        result = graph.invoke(state, config=run_config(system, meter))
    except Exception as error:  # noqa: BLE001  any failure of the visit is its failed trace, never raised
        return failed_trace(system, query, error, meter)
    finally:
        meter.close()
    produced, records = result["values"], result["records"]
    outputs = {name: produced[name] for name in writes if name in produced}
    output = raw(records[-1].outputs, plain(outputs)) if records else ""
    return build_trace(system, query, records, meter, output=output, outputs=outputs)
