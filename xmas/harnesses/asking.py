"""Human nodes in the engine: asking, waiting, keeping answers and resuming."""

from __future__ import annotations

import contextvars
import dataclasses
import json
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, cast

from langchain_core.runnables.config import var_child_runnable_config
from langgraph.types import Command, Interrupt, interrupt

from xmas.errors import (
    Stopped,
    Unanswered,
)
from xmas.harnesses.records.trace import AgentRecord, Trace
from xmas.topologies.nodes.human import ANSWER_FIELDS, EDITED, HumanNode, Question, answer_value, question_id
from xmas.values import JSON, ValueType, render_value

if TYPE_CHECKING:  # pragma: no cover
    from collections.abc import Callable, Iterable, Mapping, Sequence

    from xmas.harnesses.budget import RunMeter, VisitMeter
    from xmas.harnesses.records.store import Store
    from xmas.mas import MAS
from xmas.harnesses.state import (
    Asking,
    AskState,
    MASState,
    NodeBody,
    current_asking,
    current_item,
    current_meter,
    run_config,
)

__all__ = [
    "ReplayAsker",
    "alone",
    "answered",
    "build_human_nodes",
    "keep",
    "open_questions",
    "parse_time",
    "question_answer",
    "resume_map",
]


def build_human_nodes(
    mas: MAS, human: HumanNode, types: Mapping[str, ValueType]
) -> tuple[Callable[[MASState], dict[str, Any]], NodeBody]:
    """Build a human node's asking node, and the body of its deferred wait node, which :func:`wrap` finishes.

    The asking node fills the question from the state, keeps it in the store,
    calls the host's asker once, and keeps an answer given at once. The wait
    only reads before it interrupts, since LangGraph runs it again on resume:
    the answer kept, else the default once the deadline passed, else it
    pauses. Its record costs nothing and holds ``wait_s``, from asking to
    answering.
    """
    name = human.name
    edited = human.reads.get(human.edits or "")

    def ask(state: MASState) -> dict[str, Any]:
        meter, asking = current_meter(mas), current_asking()
        if meter.stopped is not None:  # a stopped run puts no more questions
            raise Stopped(meter.stopped)
        meter.start()
        index, key = current_item() or (None, None)
        visit = 1 + sum(record.agent == name for record in state["records"])
        meter.emit("start", name, item=index, item_key=key, visit=visit)
        now = datetime.now(UTC)
        question = human.ask(
            state["values"], types, run_id=asking.run_id, visit=visit, now=now, item=index, item_key=key
        )
        question = dataclasses.replace(question, id=question_id(asking.scope, name, visit, index, key))
        asking.store.save_question(
            question.id,
            asking.run_id,
            name,
            question.form,
            question.shown,
            question.asked_at,
            deadline=question.deadline,
            payload=question.to_dict(),
        )
        given = None if asking.asker is None else asking.asker.ask(question)
        if given is not None:
            keep(asking.store, question, given)
        return {"asks": {name: question.to_dict()}}

    def wait(state: MASState, visit: VisitMeter) -> tuple[AgentRecord, dict[str, Any]]:
        asking = current_asking()
        question = Question.from_dict(cast("AskState", state)["asks"][name])
        while (answer := question_answer(asking, question)) is None:
            interrupt({"questions": [question.id]})
        wait_s = (parse_time(answer["answered_at"]) - parse_time(question.asked_at)).total_seconds()
        if question.id in asking.resumed:
            here = {"visit": question.visit, "item": question.item, "item_key": question.item_key}
            visit.run.emit("resume", name, question=question.id, wait_s=wait_s, **here)
        writes = human.state_writes(answer, state["values"].get(edited) if edited is not None else None)
        record = AgentRecord(
            agent=name,
            step=-1,
            prompt=human.question,
            rendered_prompt=question.text,
            inputs=dict(question.shown),
            outputs={written: render_value(value, types.get(written, JSON)) for written, value in writes.items()},
            raw_response=json.dumps(answer, ensure_ascii=False),
            cost_usd=0.0,
            kind="human",
            wait_s=wait_s,
        )
        return record, writes

    return ask, wait


def parse_time(stamp: str) -> datetime:
    """Read an ISO time."""
    return datetime.fromisoformat(stamp)


def keep(store: Store, question: Question, given: Mapping[str, Any], *, timed_out: bool = False) -> dict[str, Any]:
    """Check an answer (:func:`~xmas.topologies.nodes.human.answer_value`), keep it in the store and return it."""
    answer = answer_value(question, given, now=datetime.now(UTC), timed_out=timed_out)
    store.answer(question.id, answer, who=answer["who"], answered_at=answer["answered_at"])
    return answer


def question_answer(asking: Asking, question: Question) -> dict[str, Any] | None:
    """Return a question's answer: the one kept, else its default once due, else ``None``.

    An unattended run takes the default at once, and fails without one.
    """
    row = asking.store.question(question.id)
    if row is not None and row.answer is not None:
        return row.answer
    if question.due(datetime.now(UTC)) or (asking.unattended and question.default is not None):
        return keep(asking.store, question, question.default or {}, timed_out=True)
    if asking.unattended:
        raise Unanswered(f"human node {question.node!r} got no answer in an unattended run")
    return None


def answered(store: Store, questions: list[str]) -> bool:
    """Return whether any of the questions has an answer or a deadline that has passed."""
    now = datetime.now(UTC)
    for question in questions:
        row = store.question(question)
        if row is not None and (
            row.answer is not None or (row.deadline is not None and parse_time(row.deadline) <= now)
        ):
            return True
    return False


def open_questions(result: Mapping[str, Any]) -> list[str]:
    """Return the ids of the questions a paused run waits on, from its interrupts."""
    return [question for pending in result["__interrupt__"] for question in pending.value["questions"]]


def resume_map(store: Store, pending: Sequence[Interrupt]) -> dict[str, None]:
    """Return the resume map of the interrupts with an answered or due question; their nodes read the store."""
    return {each.id: None for each in pending if answered(store, each.value["questions"])}


def alone(
    system: MAS,
    run: RunMeter,
    asking: Asking,
    item: tuple[int, str | None] | None,
    start: MASState | None = None,
) -> dict[str, Any]:
    """Run ``system`` from ``start`` as a root run of ``asking.thread``, with checkpoints of its own.

    A pause inside returns the state with ``__interrupt__`` instead of
    interrupting the node that runs it. Without ``start`` the thread resumes
    the interrupts whose questions are answered or due; when there is none,
    its state and interrupts come back as they are.
    """
    graph = system.compiled.copy(update={"checkpointer": asking.store})
    config = run_config(system, run, item=item, asking=asking)

    def go() -> dict[str, Any]:
        var_child_runnable_config.set(None)  # no parent: LangGraph would nest the run in the node that calls it
        if start is not None:
            return cast("dict[str, Any]", graph.invoke(start, config=config, durability="exit"))
        snapshot = graph.get_state(config)
        ready = resume_map(asking.store, snapshot.interrupts)
        if not ready:
            return {**snapshot.values, "__interrupt__": list(snapshot.interrupts)} if snapshot.next else snapshot.values
        return cast("dict[str, Any]", graph.invoke(Command(resume=ready), config=config, durability="exit"))

    return contextvars.copy_context().run(go)


class ReplayAsker:
    """Answers questions from recorded traces, asking nobody: what an optimizer uses.

    A question is answered by the human record of its node, item (key, else
    index) and visit, from the first trace that holds one; a question with no
    record, or whose recorded answer was a default taken on timeout, gets
    ``None``. A human record's ``raw_response`` is its answer's JSON. A
    replayed answer is given when it is asked, so its recorded ``answered_at``
    is left out.
    """

    def __init__(self, traces: Trace | Iterable[Trace]) -> None:
        """Index the human records of ``traces``, subsystems' inner records included."""
        self.answers: dict[tuple[str, str | int | None, int | None], dict[str, Any]] = {}
        for trace in [traces] if isinstance(traces, Trace) else traces:
            for _, record in trace.walk():
                if record.kind != "human" or record.error is not None:
                    continue
                where = record.item_key if record.item_key is not None else record.item
                self.answers.setdefault((record.agent, where, record.visit), json.loads(record.raw_response))

    def ask(self, question: Question) -> dict[str, Any] | None:
        """Return the recorded answer to a question, or ``None``."""
        where = question.item_key if question.item_key is not None else question.item
        recorded = self.answers.get((question.node, where, question.visit))
        if recorded is None or recorded.get("timed_out"):
            return None
        given = (*ANSWER_FIELDS[question.form], "who", "comment", EDITED)
        return {key: value for key, value in recorded.items() if key in given}
