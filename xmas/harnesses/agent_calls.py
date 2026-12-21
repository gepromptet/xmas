"""What an agent does in one visit: render its prompt, call its model, and parse or paint the answer."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

from promptolution.utils.token_counter import get_token_counter

from xmas.errors import (
    BadFormat,
)
from xmas.harnesses.records.trace import AgentRecord, Rejected, TokenUsage, ToolCall
from xmas.harnesses.tools import run_tool_loop
from xmas.llms.meta import (
    SupportsImages,
    system_prompt_of,
)
from xmas.llms.parts import render_parts
from xmas.media import store
from xmas.topologies.check import SENT
from xmas.topologies.graph import TYPED_VERSION
from xmas.topologies.nodes.forms import RETRY_NOTE, AnswerForm, FormError, compile_form
from xmas.topologies.nodes.prompts import safe_format
from xmas.values import JSON, TEXT, ValueType, asset_kind, parse_type, render_value

if TYPE_CHECKING:  # pragma: no cover
    from collections.abc import Callable, Mapping

    from promptolution.llms.base_llm import BaseLLM

    from xmas.harnesses.budget import VisitMeter
    from xmas.llms.meta import CallMeta
    from xmas.mas import MAS
    from xmas.topologies.nodes.agent import Agent
from xmas.harnesses.state import MASState, NodeBody, Prompt, run_value
from xmas.harnesses.visit import call, joined, prompt_text

__all__ = [
    "agent_body",
    "answer_plain",
    "combine",
    "estimate_usage",
    "generate_images",
    "model_on_first_use",
    "paint",
    "render_prompt",
]


def estimate_usage(count_tokens: Callable[[str], float], sent: str, received: str) -> TokenUsage:
    """Estimate one call's usage."""
    return TokenUsage(input_tokens=int(count_tokens(sent)), output_tokens=int(count_tokens(received)))


def combine(first: CallMeta | None, second: CallMeta | None) -> CallMeta | None:
    """Combine two calls' metadata; a model that gives none gives none for either."""
    return second if first is None else first if second is None else first.combine(second)


def answer_plain(
    llm: BaseLLM,
    rendered: Prompt,
    form: AnswerForm,
    count_tokens: Callable[[str], float],
    meter: VisitMeter,
) -> tuple[str, Any, tuple[Rejected, ...], TokenUsage, CallMeta | None]:
    """Ask for an answer in its form, once more with :data:`~xmas.topologies.nodes.forms.RETRY_NOTE` if it does not fit.

    Returns the accepted text, its value, the rejected answer (if any), and
    usage and metadata summed over both calls. A retry that does not fit
    either raises :class:`~xmas.errors.BadFormat` with both problems.
    """
    response, meta = call(llm, rendered, meter)
    usage = estimate_usage(count_tokens, prompt_text(rendered), response)
    try:
        return response, form.parse(response), (), usage, meta
    except FormError as first:
        retry = joined(rendered, f"\n\n{RETRY_NOTE.format(problem=first.problem)}")
        again, again_meta = call(llm, retry, meter)
        usage, meta = usage + estimate_usage(count_tokens, prompt_text(retry), again), combine(meta, again_meta)
        try:
            value = form.parse(again)
        except FormError as second:
            node = cast("str", meter.node)  # a visit's meter names its node
            raise BadFormat(node, (first.problem, second.problem), meta) from second
        return again, value, (Rejected(response, first.problem),), usage, meta


def paint(
    node: str, llm: BaseLLM, prompt: Prompt, vtype: ValueType, meter: VisitMeter
) -> tuple[str, Any, CallMeta | None]:
    """Ask for an image answer and keep each picture in the store; return the text, the ref (or refs) and the meta.

    An ``image`` takes exactly one picture, a ``list of image`` at least one;
    anything else raises :class:`~xmas.errors.BadFormat` with the count.
    """
    (text, images), meta = meter.metered(lambda: generate_images(llm, prompt), llm=llm)
    wanted = "at least one image" if vtype.item is not None else "one image"
    if not images or (vtype.item is None and len(images) > 1):
        raise BadFormat(node, (f"expected {wanted}, got {len(images)}",), meta)
    refs = [store().put(data, media_type) for data, media_type in images]
    return text, refs if vtype.item is not None else refs[0], meta


def generate_images(llm: BaseLLM, prompt: Prompt) -> tuple[tuple[str, list[tuple[bytes, str]]], CallMeta]:
    """Make one image call through ``generate_image_with_meta``, which the check made sure the model has."""
    text, images, meta = cast("SupportsImages", llm).generate_image_with_meta(prompt)
    return (text, list(images)), meta


def render_prompt(
    agent: Agent, template: str, values: Mapping[str, Any], types: Mapping[str, ValueType]
) -> tuple[Prompt, str, dict[str, str]]:
    """Render an agent's prompt from the values it reads, as a visit sends it.

    Each read renders by its type, text when ``types`` does not name it, and a
    read absent from ``values`` renders as ``""``. An image or audio read goes
    to the model as a content part (``render_parts``), and the record text
    shows a marker in its place. Returns what is sent, the record text, and
    the rendered inputs by placeholder.
    """
    inputs = {
        placeholder: render_value(values.get(name), types.get(name, TEXT), present=name in values)
        for placeholder, name in agent.reads.items()
    }
    shown = {placeholder for placeholder, name in agent.reads.items() if asset_kind(types.get(name, TEXT)) in SENT}
    if not shown:
        prompt = safe_format(template, inputs)
        return prompt, prompt, inputs
    text = {placeholder: line for placeholder, line in inputs.items() if placeholder not in shown}
    parts, rendered = render_parts(template, text, {p: values.get(agent.reads[p]) for p in shown})
    return parts, rendered, inputs


def agent_body(mas: MAS, agent: Agent, types: Mapping[str, ValueType]) -> NodeBody:
    """Build what an agent does in one visit.

    The agent's model is resolved on its first visit, not when the graph is
    built, so a system runs without a model for an agent that never runs, and
    one that does run without its model fails with :meth:`MAS.resolve_llm`'s
    message.

    The prompt renders by :func:`render_prompt`. A json agent's prompt ends
    with its form's format block, and its answer is parsed into the value it
    writes: a plain agent retries in a second call (:func:`answer_plain`), an
    agent with tools in one more turn of its conversation, tools withheld. An
    agent writing an image keeps the model's picture (:func:`paint`).
    """
    written = parse_type(agent.output_type)
    form = compile_form(agent.schema) if written == JSON else None
    paints = asset_kind(written) == "image"
    tools = mas.resolve_tools(agent) if agent.tools else None
    batch_error = mas.version != TYPED_VERSION
    reads_run = mas.version == TYPED_VERSION and "run" in agent.reads.values()
    model = model_on_first_use(mas, agent)

    def body(state: MASState, meter: VisitMeter) -> tuple[AgentRecord, dict[str, Any]]:
        llm, count_tokens = model()
        template = state["prompts"].get(agent.name, agent.prompt)
        values = {**state["values"], "run": run_value(meter.run, mas)} if reads_run else state["values"]
        prompt, rendered, inputs = render_prompt(agent, template, values, types)
        if form is not None:
            block = f"\n\n{form.format_block()}"
            prompt, rendered = joined(prompt, block), rendered + block

        calls: tuple[ToolCall, ...] = ()
        rejected: tuple[Rejected, ...] = ()
        if tools is not None:
            refused: list[Rejected] = []

            def check(text: str) -> str | None:
                try:
                    cast("AnswerForm", form).parse(text)
                except FormError as error:
                    refused.append(Rejected(text, error.problem))
                    return error.problem
                return None

            response, calls, usage, meta = run_tool_loop(
                llm,
                prompt,
                tools,
                mas.max_tool_rounds,
                system_prompt_of(llm),
                count_tokens,
                meter=meter,
                check=None if form is None else check,
            )
            value: Any = response
            rejected = tuple(refused)
            if form is not None:
                try:
                    value = form.parse(response)
                except FormError as error:
                    raise BadFormat(agent.name, (*(r.error for r in refused), error.problem), meta) from error
        elif form is not None:
            response, value, rejected, usage, meta = answer_plain(llm, prompt, form, count_tokens, meter)
        elif paints:
            response, value, meta = paint(agent.name, llm, prompt, written, meter)
            usage = estimate_usage(count_tokens, prompt_text(prompt), response)
        else:
            response, meta = call(llm, prompt, meter, batch_error=batch_error)
            value, usage = response, estimate_usage(count_tokens, prompt_text(prompt), response)

        record = AgentRecord(
            agent=agent.name,
            step=-1,  # renumbered once the run finishes and the order is known
            prompt=template,
            rendered_prompt=rendered,
            inputs=inputs,
            outputs={agent.output: render_value(value, written if paints else TEXT if form is None else JSON)},
            tool_calls=calls,
            usage=usage,
            model=agent.model if agent.model is not None else mas.default_model,
            raw_response=response,
            rejected=rejected,
            **(meta.record_fields() if meta is not None else {}),
        )
        return record, {agent.output: value}

    return body


def model_on_first_use(mas: MAS, agent: Agent) -> Callable[[], tuple[BaseLLM, Callable[[str], float]]]:
    """Return a function that resolves the agent's model and its token counter once, when first called."""
    resolved: list[tuple[BaseLLM, Callable[[str], float]]] = []

    def model() -> tuple[BaseLLM, Callable[[str], float]]:
        if not resolved:
            llm = mas.resolve_llm(agent)
            resolved.append((llm, get_token_counter(llm)))
        return resolved[0]

    return model
