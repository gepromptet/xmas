"""The MAS: a multi-agent system that is also a promptolution predictor."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import TYPE_CHECKING, Any

from promptolution.predictors.base_predictor import BasePredictor

from xmas.bundles import bundle, examples, loading, serialize
from xmas.bundles import verify as verification
from xmas.config import Config, ModelEntry
from xmas.errors import MissingModel
from xmas.harnesses import run as runtime
from xmas.harnesses.records.store import Store, open_store
from xmas.harnesses.tools import Tool, ToolIndex, ToolSource, index_tools, select_tools
from xmas.media import TEXT_ONLY, Capabilities
from xmas.topologies import describe as describing
from xmas.topologies.check import MERGE_LAST, SystemInfo, check_system
from xmas.topologies.edges.chains import ChainShape, ForEach
from xmas.topologies.edges.edge import Edge, EdgeKind
from xmas.topologies.graph import (
    END,
    SENTINELS,
    TYPED_VERSION,
    agent_names,
    build_graph,
    forward_graph,
    terminal_agent,
    validate_graph,
)
from xmas.topologies.nodes.prompts import decode_prompts, encode_prompts
from xmas.values import QUERY_ONLY, ValueType, typed

if TYPE_CHECKING:  # pragma: no cover
    import os
    from collections.abc import Callable, Iterable, Mapping, Sequence

    import networkx as nx
    from promptolution.llms.base_llm import BaseLLM

    from xmas.harnesses.budget import Budget
    from xmas.harnesses.records.health import HealthSettings
    from xmas.harnesses.records.trace import Event, Trace
    from xmas.topologies.nodes.agent import Agent
    from xmas.topologies.nodes.human import Asker, HumanNode
    from xmas.topologies.nodes.script import ScriptNode
    from xmas.topologies.nodes.subsystem import SubsystemNode

__all__ = [
    "MAS",
]


class MAS(BasePredictor):
    """A graph of agents that maps an input to an output.

    ``MAS`` subclasses promptolution's ``BasePredictor``, so a one-agent MAS is
    not merely analogous to a promptolution predictor, it is one: hand it to a
    promptolution task and its optimizers work on it unchanged. Everything that
    makes it a multi-agent system, the extra nodes and the edges between them, is
    additional structure on top of that contract.

    The parameters an optimizer may change, per-agent prompts, the topology and
    the per-node model bindings, are all reachable as ordinary attributes, and
    :meth:`copy` is how candidates are derived from them.

    A system is plain or typed. A typed system adds script nodes (nodes that run a
    callable without a model), subsystems (nodes that run a whole system), human
    nodes (which ask a person), typed values, answer forms, declared inputs and
    conditional edges, and is checked by :func:`xmas.topologies.check.check_system` when
    it is built.

    Attributes:
        agents: Agents keyed by name. Mutable, so ``mas.agents["solver"].prompt``
            is a supported edit.
        script_nodes: Script nodes keyed by name; empty in a plain system.
        subsystem_nodes: Subsystems keyed by name; empty in a plain system.
        human_nodes: Human nodes keyed by name; empty in a plain system.
        frozen: Names of the frozen nodes (each node's ``frozen``),
            which no optimizer may change.
        health: The thresholds of the run's health signals, or ``None`` for
            the defaults.
        edges: The declared edges, in order, without the implicit wiring from
            :data:`~xmas.topologies.graph.START` and to :data:`~xmas.topologies.graph.END`.
        inputs: The values a run starts with, with their types; ``{query: text}``
            unless a typed system declares others.
        merges: ``{value: "last"}`` for values several nodes may write.
        each: ``{node: ForEach}`` for the nodes of ``for each`` chains.
        outputs: The declared outputs with their types; a run's
            ``Trace.outputs`` holds their final values.
        retry: ``{node: {error kind: attempts}}``: how often a failed visit
            runs again on each kind of :data:`~xmas.topologies.check.RETRYABLE`.
        prompt_names: ``{agent: prompt name}`` for agents that share one prompt.
        models: ``{model name: Capabilities}``: what each bound model takes and
            gives besides text, as declared, a :class:`~xmas.config.ModelEntry`
            where the name stands for another catalogue id or sets parameters;
            empty when none is (and in a plain system).
        version: 1 or 2.
        info: What the typed check learned (types, writers, joins); ``None``
            in a plain system.
        graph: The topology as a ``networkx.DiGraph`` over node names plus the
            :data:`~xmas.topologies.graph.START` and :data:`~xmas.topologies.graph.END` sentinels.
        llm: The default model, used by any agent without its own binding.
        llms: Additional models by name, which agents bind to via ``Agent.model``. A name no model is given
            for fails only the run that reaches an agent bound to it (:class:`~xmas.errors.MissingModel`).
        default_model: Name recorded for the default model in a serialized spec.
        budget: Limits for each run, or ``None`` for none; never part of the spec.
        asker: How a run asks a person, or ``None``; never part of the spec.
        store: Where runs are logged and paused runs kept: a store, or
            ``None`` for the one :func:`xmas.harnesses.records.store.open_store` opens on first
            use; never part of the spec.
        max_visits: How often one agent of a plain cycle may run in a single
            query before its back edges close.
        last_trace: Trace of the most recent :meth:`__call__`, or ``None`` before any.
        last_traces: Traces of the most recent :meth:`predict` or :meth:`run_batch`
            call, assigned once at the end of the batch; this is the seam an
            attributor reads after a task evaluation. One MAS instance serves one
            batch at a time; :meth:`run` shares no state at all.
        bundle: The ``.mas`` bundle this system was loaded from or last saved
            to, or ``None``; never part of the spec, never copied.
        unresolved: The model ids :meth:`load` found missing from the
            catalogue, each with the closest ids; while any is, every run
            refuses. Never part of the spec, never copied.
    """

    agents: dict[str, Agent]
    script_nodes: dict[str, ScriptNode]
    subsystem_nodes: dict[str, SubsystemNode]
    human_nodes: dict[str, HumanNode]
    health: HealthSettings | None
    edges: tuple[Edge, ...]
    inputs: dict[str, ValueType]
    merges: dict[str, str]
    each: dict[str, ForEach]
    outputs: dict[str, ValueType]
    retry: dict[str, dict[str, int]]
    prompt_names: dict[str, str]
    models: dict[str, Capabilities]
    version: int
    info: SystemInfo | None
    graph: nx.DiGraph[str]
    budget: Budget | None
    asker: Asker | None
    store: Store | str | Path | None
    bundle: Path | None
    unresolved: dict[str, tuple[str, ...]]

    def __init__(  # noqa: PLR0913, PLR0917  the public signature of versions 1 and 2, kept for their callers
        self,
        agents: list[Agent],
        edges: Sequence[tuple[str, str] | Edge] | None = None,
        llm: BaseLLM | None = None,
        llms: dict[str, BaseLLM] | None = None,
        max_steps: int = 50,
        default_model: str | None = None,
        tools: Sequence[ToolSource | Tool] = (),
        max_tool_rounds: int = 5,
        max_visits: int = 3,
        budget: Budget | None = None,
        *,
        script_nodes: Sequence[ScriptNode] = (),
        inputs: Mapping[str, str | ValueType] | None = None,
        state: Mapping[str, Mapping[str, str]] | None = None,
        version: int | None = None,
        subsystem_nodes: Sequence[SubsystemNode] = (),
        health: HealthSettings | None = None,
        each: Mapping[str, str | Mapping[str, Any] | ForEach] | None = None,
        outputs: Mapping[str, str | ValueType] | None = None,
        retry: Mapping[str, Mapping[str, int]] | None = None,
        prompt_names: Mapping[str, str] | None = None,
        models: Mapping[str, Mapping[str, Any] | Capabilities] | None = None,
        human_nodes: Sequence[HumanNode] = (),
        asker: Asker | None = None,
        store: Store | str | Path | None = None,
    ) -> None:
        """Initialize a MAS.

        Args:
            agents: The agents, in any order.
            edges: ``(source, target)`` pairs between node names, or
                :class:`~xmas.topologies.edges.edge.Edge` objects. Nodes left unconnected are
                wired from the source sentinel and to the terminal sentinel.
            llm: Default model for agents without their own binding.
            llms: Models by name, for per-agent bindings via ``Agent.model``.
            max_steps: Cap on executed steps per call, so a cyclic topology
                cannot run forever.
            default_model: Name to record for the default model when serializing;
                defaults to the model id ``llm`` reports.
            tools: Tools and tool sources (e.g. ``MCPTools``), mixed: the
                callables registry ``Agent.tools`` and ``ScriptNode.uses`` resolve in.
                Runtime state like ``llm``; never part of the spec.
            max_tool_rounds: Model turns per agent visit that may request tools,
                before one last turn with the tools withheld.
            max_visits: How often one agent may run in a single query before its
                plain back edges close; a ``while`` edge carries its own.
            budget: Limits for each run, and for each item of a batch; a run
                that reaches one ends with status ``over_budget``.
            script_nodes: Nodes that run a registered callable.
            inputs: The values a run starts with, ``{name: type}``; defaults to
                ``{"query": "text"}``.
            state: ``{value: {"merge": "last"}}`` for each value several nodes
                may write.
            version: 1 or 2. Defaults to 2 when script nodes, subsystems, human nodes,
                conditional edges, a non-text agent, an agent reading a value under
                another name, ``inputs``, ``state``, a frozen node, ``each``,
                ``outputs``, ``retry``, ``prompt_names`` or ``models`` are
                used, else 1.
            subsystem_nodes: Nodes that run a whole typed system.
            health: Thresholds of the health signals; ``None`` keeps the
                defaults.
            each: ``{node: form}`` for every node of a ``for each`` chain, the
                form a :class:`~xmas.topologies.edges.chains.ForEach`, its text such as
                ``"page in plan.slides"``, or its spec mapping.
            outputs: ``{name: type}`` of the values a run returns; several
                nodes may then feed the end.
            retry: ``{node: {error kind: attempts}}`` for agents and script nodes.
            prompt_names: ``{agent: prompt name}``: the agents that share one
                prompt, which must hold the same text.
            models: ``{model name: {"accepts": [...], "produces": [...]}}``
                or :class:`~xmas.media.Capabilities`, keyed by ``llms`` names
                or ``default_model``: the kinds beyond text a model reads,
                such as ``image``, and answers with. A model not named here
                states its own through ``accepts`` and ``produces``
                attributes, else reads and writes text only.
            human_nodes: Nodes that ask a person (:class:`~xmas.topologies.nodes.human.HumanNode`).
            asker: How a run asks a person (:class:`~xmas.topologies.nodes.human.Asker`);
                runtime state like ``llm``, never part of the spec.
            store: Where runs are logged and paused runs kept: a
                :class:`~xmas.harnesses.records.store.Store`, a file path, or ``":memory:"``
                for a store in memory that logs nothing. ``None`` opens the
                configured file (:func:`~xmas.harnesses.records.store.open_store`) when a run
                first needs it. Never part of the spec.

        Raises:
            ValueError: If the system is not runnable. A typed system
                raises once, listing every problem
                :func:`~xmas.topologies.check.check_system` finds.
        """
        self.edges = tuple(edge if isinstance(edge, Edge) else Edge(*edge) for edge in edges or ())
        self.health = health
        self.each = plain_each(each)
        self.outputs = typed(outputs or {})
        self.retry = {name: dict(rules) for name, rules in (retry or {}).items()}
        self.prompt_names = dict(prompt_names or {})
        self.models = plain_models(models)
        others: list[ScriptNode | SubsystemNode | HumanNode] = [*script_nodes, *subsystem_nodes, *human_nodes]
        self.version = self.infer_version(version, agents, others, inputs, state)
        refuse_unrunnable(self.version, agents, others, max_tool_rounds)
        super().__init__(llm=llm)  # type: ignore[arg-type]

        self.index_nodes(agents, script_nodes, subsystem_nodes, human_nodes)
        self.llms = dict(llms or {})
        self.max_steps = max_steps
        self.max_visits = max_visits
        self.budget = budget
        self.asker = asker
        self.store = open_store(store) if isinstance(store, str | Path) else store
        self.default_model = default_model if default_model is not None else getattr(llm, "model_id", None)
        self.tools = tuple(tools)
        self.tool_index: ToolIndex | None = None  # built on first use, so tool-free systems never touch their sources
        self.max_tool_rounds = max_tool_rounds
        self.compilation: tuple[str, Any] | None = None
        self.last_trace: Trace | None = None
        self.last_traces: tuple[Trace, ...] = ()
        self.bundle = None
        self.unresolved = {}
        if self.version == 1:
            self._build_plain()
        else:
            self._build_typed(inputs, state)

    def index_nodes(
        self,
        agents: list[Agent],
        script_nodes: Sequence[ScriptNode],
        subsystem_nodes: Sequence[SubsystemNode],
        human_nodes: Sequence[HumanNode],
    ) -> None:
        """Key the nodes of each kind by name; one name for two nodes is refused."""
        nodes: list[Agent | ScriptNode | SubsystemNode | HumanNode] = [
            *agents,
            *script_nodes,
            *subsystem_nodes,
            *human_nodes,
        ]
        names = [node.name for node in nodes]
        if len(set(names)) != len(names):
            raise ValueError(f"Node names must be unique: {sorted({n for n in names if names.count(n) > 1})}.")
        self.agents = {agent.name: agent for agent in agents}
        self.script_nodes = {step.name: step for step in script_nodes}
        self.subsystem_nodes = {subsystem.name: subsystem for subsystem in subsystem_nodes}
        self.human_nodes = {human.name: human for human in human_nodes}

    def infer_version(
        self,
        version: int | None,
        agents: list[Agent],
        nodes: Sequence[ScriptNode | SubsystemNode | HumanNode],
        inputs: Mapping[str, str | ValueType] | None,
        state: Mapping[str, Mapping[str, str]] | None,
    ) -> int:
        """Return the version asked for, else 2 when a typed feature (``nodes`` among them) is used, else 1."""
        uses_typed = (
            bool(nodes or self.each or self.outputs or self.retry or self.prompt_names)
            or any(node.frozen for node in [*agents, *nodes])
            or bool(self.models)
            or inputs is not None
            or state is not None
            or any(edge.kind is not EdgeKind.PLAIN for edge in self.edges)
            or any(agent.output_type != "text" or agent.renamed for agent in agents)
        )
        inferred = version if version is not None else 2 if uses_typed else 1
        if inferred not in (1, 2):
            raise ValueError(f"version must be 1 or 2, not {inferred!r}.")
        if inferred == 1 and uses_typed:
            raise ValueError(
                "Script nodes, subsystems, human nodes, inputs, outputs, state, frozen nodes, models, for each, retry, "
                "shared prompts, read maps, conditional edges and typed writes need a typed system."
            )
        return inferred

    def _build_plain(self) -> None:
        """Build and check a plain topology, and resolve every agent's tools, so it fails now, not mid-run."""
        self.inputs, self.merges, self.info = dict(QUERY_ONLY), {}, None
        self.graph = build_graph(list(self.agents), [(edge.source, edge.target) for edge in self.edges])
        validate_graph(self.graph)
        # Two terminal agents only break the run once it produces an output, after a batch of model calls.
        terminal_agent(self.graph)
        for agent in self.agents.values():
            if agent.tools:
                self.resolve_tools(agent)

    def _build_typed(
        self, inputs: Mapping[str, str | ValueType] | None, state: Mapping[str, Mapping[str, str]] | None
    ) -> None:
        """Keep a typed system's inputs and merges, then check it whole, so it fails now, not mid-run."""
        self.inputs = typed(inputs if inputs is not None else QUERY_ONLY)
        for value, entry in (state or {}).items():
            if entry != {"merge": MERGE_LAST}:
                raise ValueError(f"state[{value!r}] must be {{'merge': 'last'}}, got {entry!r}.")
        self.merges = dict.fromkeys(state or {}, MERGE_LAST)
        self.info = check_system(self)  # it checks the topology itself, so a bad edge is one problem of the list
        self.graph = self.info.graph

    def chain_system(self, shape: ChainShape, inputs: Mapping[str, ValueType], written: Mapping[str, ValueType]) -> MAS:
        """Build the system one item of a chain runs; :func:`~xmas.topologies.check.check_system` asks for it."""
        return ChainSystem(self, shape, inputs, written)

    def checked(self, refusal: str = "A plain system is not checked.") -> SystemInfo:
        """Return what the check learned, which only a typed system has; ``refusal`` is the ValueError's text."""
        if self.info is None:
            raise ValueError(refusal)
        return self.info

    def runs(self) -> Store:
        """Return the run store, opening the configured one (:func:`~xmas.harnesses.records.store.open_store`) first.

        A path set as ``store`` after construction opens there.
        """
        if self.store is None or isinstance(self.store, str | Path):
            self.store = open_store(None if self.store is None else str(self.store))
        return self.store

    def callables(self) -> ToolIndex:
        """Return the callables registry: every tool and tool source, indexed on first use."""
        if self.tool_index is None:
            self.tool_index = index_tools(self.tools)
        return self.tool_index

    def resolve_tools(self, agent: Agent) -> ToolIndex:
        """Return the tools an agent may call, each with the source that runs it.

        Raises:
            ValueError: If a name is unknown, or the agent's model cannot call tools.
        """
        llm = self.llms.get(agent.model) if agent.model is not None else self.llm
        return select_tools(self.callables(), agent, llm)

    def resolve_callable(self, step: ScriptNode) -> tuple[Tool, ToolSource]:
        """Return a script node's callable and the source that runs it, from the registry ``Agent.tools`` use."""
        index = self.callables()
        if step.uses not in index:
            raise ValueError(
                f"ScriptNode {step.name!r} uses unknown callable {step.uses!r}; available: {sorted(index)}."
            )
        return index[step.uses]

    @property
    def nodes(self) -> dict[str, Agent | ScriptNode | SubsystemNode | HumanNode]:
        """Every node (agents, script, subsystem and human nodes), keyed by name in the topological order of a pass."""
        everything: dict[str, Agent | ScriptNode | SubsystemNode | HumanNode] = {
            **self.agents,
            **self.script_nodes,
            **self.subsystem_nodes,
            **self.human_nodes,
        }
        return {name: everything[name] for name in agent_names(forward_graph(self.graph, self.while_edges))}

    @property
    def frozen(self) -> frozenset[str]:
        """Names of the frozen nodes, which no optimizer may change."""
        everything: dict[str, Agent | ScriptNode | SubsystemNode | HumanNode] = {
            **self.agents,
            **self.script_nodes,
            **self.subsystem_nodes,
            **self.human_nodes,
        }
        return frozenset(name for name, node in everything.items() if node.frozen)

    @property
    def while_edges(self) -> tuple[tuple[str, str], ...]:
        """The ``(source, target)`` of every ``while`` edge, in declared order: the loops of a typed run."""
        return tuple((edge.source, edge.target) for edge in self.edges if edge.kind is EdgeKind.WHILE)

    def capabilities(self, agent: Agent) -> Capabilities:
        """Return what an agent's model takes and gives besides text.

        The first found wins: the ``models`` entry of the model's name (the
        agent's binding, else ``default_model``), the model object's own
        ``accepts`` and ``produces``, else text only.
        """
        name = agent.model if agent.model is not None else self.default_model
        if name is not None and name in self.models:
            return self.models[name]
        llm = self.llms.get(agent.model) if agent.model is not None else self.llm
        stated = [getattr(llm, key, ()) for key in ("accepts", "produces")]
        if all(isinstance(words, list | tuple) and all(isinstance(w, str) for w in words) for words in stated):
            return Capabilities(*(tuple(words) for words in stated))
        return TEXT_ONLY

    def resolve_llm(self, agent: Agent) -> BaseLLM:
        """Return the agent's bound model, or the MAS default.

        A system is built without checking that its agents have models; an
        agent asks for its model when it first runs.

        Raises:
            MissingModel: If the agent is bound to a name ``llms`` does not
                hold, or has no binding and the system has no default ``llm``.
        """
        if agent.model is not None:
            if agent.model not in self.llms:
                raise MissingModel(
                    f"Agent {agent.name!r} runs on model {agent.model!r}, which is not in llms={sorted(self.llms)}: "
                    f"pass a model for {agent.model!r} in llms= or bind the agent to another name."
                )
            return self.llms[agent.model]
        if self.llm is None:
            raise MissingModel(
                f"Agent {agent.name!r} has no model binding and the MAS has no default llm: "
                "pass llm= or bind the agent to a model in llms=."
            )
        return self.llm

    def __call__(self, query: str) -> str:
        """Run the MAS on one input and return its output; a failed run raises ``RuntimeError``."""
        trace = self.run(query)
        self.last_trace = trace
        if trace.error is not None:
            raise RuntimeError(f"MAS run failed: {trace.error}")
        return trace.output

    def check_resolved(self) -> None:
        """Refuse to run while a bound model name is not in the catalogue, before any call."""
        if self.unresolved:
            named = "; ".join(
                f"{name!r} (closest: {', '.join(near) or 'none'})" for name, near in self.unresolved.items()
            )
            raise ValueError(
                f"Model names not in the catalogue: {named}. Set the name in models: or fix the catalogue; "
                "verify(1) rechecks."
            )

    def check_runs_on_query(self) -> None:
        """Refuse to run a system whose inputs are not the one ``query`` text."""
        if self.inputs != QUERY_ONLY:
            declared = {name: str(vtype) for name, vtype in self.inputs.items()}
            raise ValueError(
                f"This system's inputs are {declared}, not {{'query': 'text'}}, and run(query) only runs on one "
                "text query; use it as a subsystem. run_state(values) runs it on its inputs."
            )

    def run(self, query: str) -> Trace:
        """Run the MAS on one input and return the trace of the run.

        This is :meth:`__call__` without the shared state: the trace is returned
        rather than stashed, which is what concurrent callers want. A system
        whose inputs are not ``{query: text}`` raises ``ValueError``, and so
        does a system with :attr:`unresolved` model names.
        """
        self.check_resolved()
        self.check_runs_on_query()
        return runtime.run_many(self, [query], [self.prompts()])[0]

    def run_state(
        self,
        values: Mapping[str, Any],
        *,
        on_event: Callable[[Event], None] | None = None,
        run_id: str | None = None,
    ) -> Trace:
        """Run the system on its inputs, given by name, and return the trace of the run.

        A typed system takes exactly its inputs, each a value of its type,
        and its trace's ``outputs`` hold the declared outputs. A plain
        system takes text values, ``query`` among them, and runs as :meth:`run`
        runs. ``on_event`` hears every visit's and item's start and end; it is
        called on the run's threads, so it must be quick and thread-safe. A
        failure inside the run is a failed trace. ``run_id`` names the run, for
        :meth:`stop`, :meth:`answer` and :meth:`resume`; a new random id when
        ``None``. A system with people in it returns a ``paused`` trace when a
        question is still open once every other branch has ended.

        Raises:
            ValueError: Listing every missing, extra or mistyped input, before
                any call; when ``run_id`` names a run running or kept; or for
                :attr:`unresolved` model names.
        """
        self.check_resolved()
        return runtime.run_state(self, values, self.prompts(), on_event, run_id)

    def resume(
        self,
        run_id: str,
        answers: Mapping[str, Mapping[str, Any]] | None = None,
        *,
        on_event: Callable[[Event], None] | None = None,
    ) -> Trace:
        """Continue a paused run from its store, after keeping ``answers`` (``{question id: answer}``).

        It runs on in this process or a new one, with the prompts it paused
        with and its budget counting on; a question past its deadline takes
        its default, and the run pauses again on a question still open.

        Raises:
            ValueError: If the store has no such run, the run is not paused,
                this system is not the one that paused, an answer does not fit,
                no open question is answered or due, or a model name is
                :attr:`unresolved`.
        """
        self.check_resolved()
        return runtime.resume(self, run_id, answers, on_event)

    def answer(self, run_id: str, answers: Mapping[str, Mapping[str, Any]]) -> None:
        """Keep answers to a run's questions, ``{question id: answer}``, while it runs or waits.

        Raises:
            ValueError: If the run is stopped, or listing every answer that is
                not for an open question of the run or does not fit; none is kept then.
        """
        runtime.answer(self, run_id, answers)

    def stop(self, run_id: str, reason: str = "stopped") -> bool:
        """Stop a run by its id; ``False`` when no such run is running or paused.

        A running run starts no call, script node or item after this, and its calls in
        flight are cut; it returns a ``stopped`` trace. A paused run is marked
        stopped in the store, its open questions withdrawn through the asker.
        """
        return runtime.stop(self, run_id, reason)

    def run_batch(self, queries: list[str]) -> list[Trace]:
        """Run the MAS over several inputs, concurrently where the LLM allows; one trace per query, in order."""
        self.check_resolved()
        self.check_runs_on_query()
        prompts = self.prompts()
        traces = runtime.run_many(self, queries, [prompts] * len(queries))
        self.last_traces = tuple(traces)
        return traces

    def prompts(self) -> dict[str, str]:
        """Return the current prompt of every agent, keyed by name."""
        return {name: agent.prompt for name, agent in self.agents.items()}

    def spread(self, prompts: Mapping[str, str]) -> dict[str, str]:
        """Return ``prompts``, keyed by agent, with each text also set on the agents sharing its prompt.

        An agent named in ``prompts`` keeps its own text, so a whole prompt set
        passes unchanged.
        """
        spread = dict(prompts)
        for name, text in prompts.items():
            shared = self.prompt_names.get(name)
            spread.update(
                {other: text for other, key in self.prompt_names.items() if key == shared and other not in prompts}
            )
        return spread

    def predict(
        self,
        prompts: str | list[str],
        xs: list[str],
        system_prompts: str | list[str] | None = None,  # noqa: ARG002
    ) -> tuple[list[str], list[str]]:
        """Evaluate prompt sets against inputs, as promptolution's tasks expect.

        ``prompts`` and ``xs`` are parallel: element ``i`` is the prompt set to
        run against input ``i``. Each prompt set is an encoding produced by
        :func:`xmas.topologies.nodes.prompts.encode_prompts`, which for a single-agent MAS is the
        bare prompt string, so promptolution's optimizers need no adapter.

        The MAS itself is not mutated; each element runs against its own prompts.

        ``system_prompts`` is accepted for the interface and not applied: agent
        prompts carry their instructions. Returns ``(predictions, sequences)``,
        matching ``BasePredictor``; a failed rollout's sequence is empty.
        """
        self.check_resolved()
        if not xs:
            return [], []
        self.check_runs_on_query()

        encoded = [prompts] * len(xs) if isinstance(prompts, str) else list(prompts)
        if len(encoded) != len(xs):
            raise ValueError(f"Got {len(encoded)} prompt sets for {len(xs)} inputs; they must be parallel.")

        names = list(self.agents)
        decoded = [decode_prompts(item, names) for item in encoded]
        traces = runtime.run_many(self, list(xs), decoded)
        self.last_traces = tuple(traces)

        preds = [trace.output for trace in traces]
        # A failed rollout keeps its finished records, but promptolution gets an empty sequence for it.
        seqs = [
            "" if trace.failed else "\n".join(f"{r.rendered_prompt}\n{r.raw_response}" for r in trace.records)
            for trace in traces
        ]
        return preds, seqs

    def _extract_preds(self, preds: list[str]) -> list[str]:
        """Return predictions unchanged; promptolution declares this abstract and forces the name."""
        return list(preds)

    def encode(self) -> str:
        """Return this MAS's prompts as a single promptolution prompt string."""
        return encode_prompts(self.prompts())

    def copy(
        self,
        prompts: dict[str, str] | None = None,
        edges: Sequence[tuple[str, str] | Edge] | None = None,
        models: dict[str, str | None] | None = None,
    ) -> MAS:
        """Derive a new MAS with some components replaced.

        This is how an optimizer proposes a candidate. Models, the asker and
        the store are shared with the original by reference, and the budget is
        carried over; everything else is copied, so the original is never
        touched.

        ``prompts`` and ``models`` are keyed by agent name; a prompt given to
        one agent of a shared prompt reaches every agent sharing it. A
        ``None`` model unbinds an agent back to the MAS default. ``edges``
        replaces the edge set entirely. A key naming an unknown agent, or a
        result that is not runnable, raises ``ValueError``.
        """
        prompts = dict(prompts or {})
        models = models or {}
        unknown = (set(prompts) | set(models)) - set(self.agents)
        if unknown:
            raise ValueError(f"copy() names unknown agents: {sorted(unknown)}.")
        prompts = self.spread(prompts)
        new_agents = [
            agent.copy(prompt=prompts.get(name, agent.prompt), model=models.get(name, agent.model))
            for name, agent in self.agents.items()
        ]

        if edges is None:
            edges = list(self.graph.edges) if self.version == 1 else list(self.edges)
        return MAS(
            agents=new_agents,
            edges=edges,
            llm=self.llm,
            llms=self.llms,
            max_steps=self.max_steps,
            default_model=self.default_model,
            tools=self.tools,
            max_tool_rounds=self.max_tool_rounds,
            max_visits=self.max_visits,
            budget=self.budget,
            asker=self.asker,
            store=self.store,
            **self._typed_kwargs(),
        )

    def _typed_kwargs(self) -> dict[str, Any]:
        """Return the keyword arguments that rebuild this system's typed fields.

        :meth:`copy` and every optimizer that constructs a ``MAS(...)`` from an
        existing one pass ``**mas._typed_kwargs()``, so a field added here reaches
        all of them.
        """
        is_typed = self.version == TYPED_VERSION
        return {
            "script_nodes": tuple(self.script_nodes.values()),
            "inputs": dict(self.inputs) if is_typed else None,
            "state": {value: {"merge": rule} for value, rule in self.merges.items()} if is_typed else None,
            "version": self.version,
            "subsystem_nodes": tuple(self.subsystem_nodes.values()),
            "health": self.health,
            "each": dict(self.each),
            "outputs": dict(self.outputs),
            "retry": {name: dict(rules) for name, rules in self.retry.items()},
            "prompt_names": dict(self.prompt_names),
            "models": dict(self.models),
            "human_nodes": tuple(self.human_nodes.values()),
        }

    def to_dict(self) -> dict[str, Any]:
        """Return the plain-data spec for this MAS: prompts, topology and model bindings by name.

        The LLM objects, tools and budget are runtime state, not spec. A
        typed spec is canonical: sections in :data:`~xmas.bundles.spec.TYPED_KEYS`
        order, empty or default sections left out, edges as
        :func:`~xmas.topologies.edges.edge.dump_edges` writes them, prompts in a top-level
        ``prompts`` section, and a ``callables`` entry for every callable a node
        uses.
        """
        return serialize.to_dict(self)

    def spec_entry(self, name: str, data: dict[str, Any]) -> dict[str, Any]:
        """Return a node's spec entry with its ``for each`` after the keys that name it and its ``retry`` last."""
        return serialize.spec_entry(self, name, data)

    def prompt_section(self) -> dict[str, str]:
        """Return the ``prompts`` section: one text per agent, or per shared prompt name.

        Raises:
            ValueError: If agents that share a prompt hold different texts.
        """
        return serialize.prompt_section(self)

    def callable_specs(self) -> dict[str, dict[str, Any]]:
        """Return the ``callables`` section: every callable a node or an edge condition uses, script nodes' first."""
        return serialize.callable_specs(self)

    @classmethod
    def from_dict(
        cls,
        data: dict[str, Any],
        llm: BaseLLM | None = None,
        llms: dict[str, BaseLLM] | None = None,
        tools: Sequence[ToolSource | Tool] = (),
    ) -> MAS:
        """Rebuild a MAS from a spec.

        A spec with ``version: 2`` is read as a typed spec; any other goes through
        :func:`~xmas.bundles.spec.validate_spec` as a plain spec.

        ``llm``, ``llms`` and ``tools`` resolve the spec's model bindings, the
        agents' tool names and the script nodes' callables.

        Raises:
            ValueError: If the spec is malformed, binds to an unsupplied model,
                or its ``callables`` do not match those supplied.
        """
        return serialize.from_dict(cls, data, llm=llm, llms=llms, tools=tools)

    @classmethod
    def _from_typed(
        cls,
        data: dict[str, Any],
        llm: BaseLLM | None,
        llms: dict[str, BaseLLM] | None,
        tools: Sequence[ToolSource | Tool],
    ) -> MAS:
        """Rebuild a typed MAS and check its ``callables`` against those supplied."""
        return serialize.from_typed(cls, data, llm, llms, tools)

    def check_callables(self, declared: Mapping[str, Mapping[str, Any]]) -> None:
        """Check a spec's ``callables`` section against the callables this system resolved.

        Raises:
            ValueError: Listing each callable the spec names that no node uses,
                or whose reads or writes differ from the supplied callable's.
        """
        serialize.check_callables(self, declared)

    def to_yaml(self, path: str | Path) -> None:
        """Write the spec to a YAML file.

        Raises:
            ValueError: For a typed system, which :meth:`save` writes as a
                ``.mas`` bundle; :meth:`to_dict` gives its spec.
        """
        serialize.to_yaml(self, path)

    @classmethod
    def from_yaml(
        cls,
        path: str | Path,
        llm: BaseLLM | None = None,
        llms: dict[str, BaseLLM] | None = None,
        tools: Sequence[ToolSource | Tool] = (),
    ) -> MAS:
        """Read a MAS spec from a YAML file, as :meth:`from_dict` reads it."""
        return serialize.from_yaml(cls, path, llm=llm, llms=llms, tools=tools)

    def save(self, path: str | os.PathLike[str], *, zipped: bool = False) -> Path:
        """Save the system as a ``.mas`` bundle, a folder or (``zipped``) one zip file, and return its path.

        A plain system is saved as a bundle too; :meth:`to_yaml` keeps its
        one file. Into an existing folder only the files whose parsed content
        changed are written, files the system no longer has are deleted, and
        ``examples/`` and ``optimize.yaml`` are never touched; the lock is
        written last. Sets :attr:`bundle`. See :mod:`xmas.bundles.bundle`.

        Raises:
            ValueError: If the name does not end in ``.mas``, the folder is not
                a bundle, or a prompt or subsystem name cannot be a file name.
        """
        self.bundle = bundle.write(path, bundle.files_of(self), bundle.code_hashes(self), zipped=zipped)
        return self.bundle

    def verify(  # noqa: PLR0913  the public signature: one keyword per option of xmas.bundles.verify.verify
        self,
        level: int = 1,
        *,
        budget: Budget | float | None = None,
        strict: bool = False,
        only: Iterable[str] = (),
        examples: str | os.PathLike[str] | None = None,
        config: Config | None = None,
    ) -> verification.VerifyReport:
        """Verify the system up to ``level`` and return the report; see :func:`xmas.bundles.verify.verify`.

        Level 0 compares the bundle with its lock, level 1 checks every part
        without a model call, level 2 runs the warm-up examples under a small
        budget. A report that is not ok warns once, or raises
        :class:`~xmas.bundles.verify.VerifyFailed` when ``strict``.
        """
        where = None if examples is None else Path(examples)
        return verification.verify(self, level, budget=budget, strict=strict, only=only, examples=where, config=config)

    def save_examples(
        self,
        trace: Trace,
        *,
        nodes: Sequence[str] | None = None,
        file: str = "warmup",
        path: str | os.PathLike[str] | None = None,
    ) -> list[str]:
        """Record one warm-up case per node from a trace, as :func:`~xmas.bundles.examples.save_examples` does.

        Returns:
            The names of the cases written to ``examples/<file>.yaml``.
        """
        return examples.save_examples(self, trace, nodes=nodes, file=file, path=None if path is None else Path(path))

    @classmethod
    def load(  # noqa: PLR0913  the public signature: one keyword per loading option
        cls,
        path: str | os.PathLike[str],
        *,
        llm: BaseLLM | None = None,
        llms: Mapping[str, BaseLLM] | None = None,
        tools: Sequence[ToolSource | Tool] = (),
        config: Config | None = None,
        overlay: Mapping[str, str] | None = None,
        resolve: bool = True,
        verify: int | None = None,
        trust: bool = False,
    ) -> MAS:
        """Load a ``.mas`` bundle, a folder or a zip, and build the system it holds.

        A callable offered by ``tools`` is used as given; otherwise a python
        callable is found by its ``import`` path and bound to its ``params``,
        and a remote one reaches the tool server its ``server`` names in the
        configuration. A bundle may name any code, so without ``trust`` load
        imports nothing: a python callable must be a :class:`~xmas.harnesses.tools.Tool`
        in a module already imported. ``overlay`` (``{agent: model name}``) rebinds agents
        before anything is built. With ``resolve``, every bound model id is
        checked against the configured catalogue: a miss is a
        :class:`~xmas.config.ModelNameWarning` naming the closest ids, and the
        system keeps it in :attr:`unresolved` and refuses to run. A bound
        name no ``llm`` or ``llms`` argument gives gets a model on the
        configured endpoint (:func:`~xmas.config.build_llms`).

        Args:
            path: The bundle.
            llm: The default model.
            llms: Models by the names agents bind.
            tools: Tools and tool sources, which win over the bundle's callables of their names.
            config: Where tool servers and the catalogue come from; :meth:`Config.load` when ``None``.
            overlay: Model names by agent, replacing the bundle's.
            resolve: Whether model names are checked against the catalogue.
            verify: A level to :meth:`verify` the loaded system at before it is returned.
            trust: Import the modules the callables name and wrap plain functions, for a bundle you trust.

        Raises:
            ValueError: If the bundle is malformed or names what cannot be found,
                or the system it holds is not runnable.
        """
        return loading.load(
            cls,
            path,
            llm=llm,
            llms=llms,
            tools=tools,
            config=config,
            overlay=overlay,
            resolve=resolve,
            verify=verify,
            trust=trust,
        )

    def resolve(self, config: Config) -> None:
        """Check every bound model id against the catalogue, warn per miss, and keep the misses in ``unresolved``."""
        loading.resolve_models(self, config)

    def describe(self) -> dict[str, Any]:
        """Return the system as plain data, for drawing it and naming it.

        Every node with its kind, model, callable or inner system (a subsystem's own
        description), typed reads and writes, and whether it is frozen; every
        edge with its condition, the implicit wiring marked ``"implicit":
        True``; ``"merge"`` or ``"join"`` for each node with several incoming
        edges; and an ``id``, the SHA-256 of the canonical JSON of the rest.
        Prompts are not part of it, so editing one keeps the id. A plain
        system's ``<continue>`` back edges are ``"loop"`` edges.

        A chain node gains its ``"for each"``, an agent reading a value under
        another name its ``"placeholders"`` map, a node that retries its
        ``"retry"``. A human node has its ``"form"``, and its ``"timeout_s"``
        when it times out. Declared ``"outputs"`` and the chains, as ``"groups"``,
        appear only when there are any; a chain node's reads and writes have
        their types for one item. Declared ``"models"`` appear when there
        are any, outside the ``id``: they change no compiled graph.
        """
        return describing.describe(self)

    def describe_node(self, name: str, node: Agent | ScriptNode | SubsystemNode | HumanNode) -> dict[str, Any]:
        """Return one node of :meth:`describe`."""
        return describing.describe_node(self, name, node)

    def node_settings(self, name: str, node: Agent | ScriptNode | SubsystemNode | HumanNode) -> dict[str, Any]:
        """Return what :meth:`describe_node` adds for any kind: frozen, its chain form, read renames, retries."""
        return describing.node_settings(self, name, node)

    def describe_edge(self, pair: tuple[str, str], edge: Edge | None, *, loop: bool) -> dict[str, Any]:
        """Return one edge of :meth:`describe`: ``edge`` when declared, ``loop`` for a plain back edge."""
        return describing.describe_edge(self, pair, edge, loop=loop)

    @property
    def structure(self) -> str:
        """What the compiled graph depends on, and what makes two MASs swappable.

        Two systems with the same structure differ only in prompts, so one can
        evaluate the other's prompt sets; an optimizer batches a population of
        prompt candidates through one predictor this way. Prompts travel in the
        run state, so they are absent. A typed system adds lines for its
        script nodes, edges, answer types and forms, inputs, merges, outputs, read
        maps, chain forms with ``at once`` and ``key``, retries, human nodes
        (every setting but the question text) and subsystems (each with its inner
        structure, indented); frozen nodes, health settings, prompt names,
        item budgets, models and questions change no compiled graph and stay
        out.
        """
        return describing.structure(self)

    @property
    def compiled(self) -> Any:
        """The compiled executable graph, rebuilt whenever the structure changes; its type is not API."""
        if self.compilation is None or self.compilation[0] != self.structure:
            self.compilation = (self.structure, runtime.compile_mas(self))
        return self.compilation[1]

    @property
    def terminal(self) -> str:
        """Name of the node whose output is the MAS output."""
        return terminal_agent(self.graph)

    def __repr__(self) -> str:
        """Return an unambiguous representation naming agents and edge count."""
        edges = sum(1 for source, target in self.graph.edges if source not in SENTINELS and target not in SENTINELS)
        terminals = sorted(self.graph.predecessors(END))
        ending = f"terminal={terminals[0]!r}" if len(terminals) == 1 else f"terminals={terminals!r}"
        return f"MAS(agents={agent_names(self.graph)!r}, edges={edges}, {ending})"


def plain_each(each: Mapping[str, str | Mapping[str, Any] | ForEach] | None) -> dict[str, ForEach]:
    """Return the ``for each`` forms by node, each parsed from its text or spec mapping."""
    return {name: form if isinstance(form, ForEach) else ForEach.parse(form) for name, form in (each or {}).items()}


def plain_models(models: Mapping[str, Mapping[str, Any] | Capabilities] | None) -> dict[str, Capabilities]:
    """Return the declared models by name, each spec mapping parsed as a :class:`~xmas.config.ModelEntry`."""
    return {
        name: entry if isinstance(entry, Capabilities) else ModelEntry.parse(entry, f"models entry {name!r}")
        for name, entry in (models or {}).items()
    }


def refuse_unrunnable(
    version: int,
    agents: Sequence[Agent],
    others: Sequence[ScriptNode | SubsystemNode | HumanNode],
    max_tool_rounds: int,
) -> None:
    """Refuse a system without a node (an agent, in a plain system), or a negative ``max_tool_rounds``."""
    if not agents and (version == 1 or not others):
        raise ValueError(
            "A MAS needs at least one node." if version == TYPED_VERSION else "A MAS needs at least one agent."
        )
    if max_tool_rounds < 0:
        raise ValueError("max_tool_rounds must be >= 0.")


class ChainSystem(MAS):
    """The nodes of one ``for each`` chain as a system of their own, which one item runs.

    Its exits end it: ``checker -> assemble: else`` outside is ``checker ->
    END: else`` inside. It declares the chain's writes as its outputs, so
    several of its nodes may end it. Models, tools and callables resolve
    through the outer system, so a subclass's ``resolve_llm`` serves the
    chain's agents too, and the outer ``models`` entries hold for them.
    """

    def __init__(
        self, outer: MAS, shape: ChainShape, inputs: Mapping[str, ValueType], written: Mapping[str, ValueType]
    ) -> None:
        """Build and check the chain's system from the outer one."""
        self.outer = outer
        super().__init__(
            [outer.agents[name] for name in shape.nodes if name in outer.agents],
            [*shape.internal, *(dataclasses.replace(edge, target=END) for edge in shape.exits)],
            llm=outer.llm,
            llms=outer.llms,
            max_steps=outer.max_steps,
            default_model=outer.default_model,
            tools=outer.tools,
            max_tool_rounds=outer.max_tool_rounds,
            max_visits=outer.max_visits,
            script_nodes=[outer.script_nodes[name] for name in shape.nodes if name in outer.script_nodes],
            inputs=inputs,
            state={value: {"merge": rule} for value, rule in outer.merges.items() if value in written},
            version=2,
            subsystem_nodes=[outer.subsystem_nodes[name] for name in shape.nodes if name in outer.subsystem_nodes],
            human_nodes=[outer.human_nodes[name] for name in shape.nodes if name in outer.human_nodes],
            health=outer.health,
            outputs=written,
            retry={name: rules for name, rules in outer.retry.items() if name in shape.nodes},
            models={name: entry for name, entry in outer.models.items() if name in {*outer.llms, outer.default_model}},
        )

    def runs(self) -> Store:
        """Return the outer system's run store."""
        return self.outer.runs()

    def callables(self) -> ToolIndex:
        """Return the outer system's callables registry."""
        return self.outer.callables()

    def resolve_tools(self, agent: Agent) -> ToolIndex:
        """Resolve an agent's tools through the outer system."""
        return self.outer.resolve_tools(agent)

    def resolve_callable(self, step: ScriptNode) -> tuple[Tool, ToolSource]:
        """Resolve a script node's callable through the outer system."""
        return self.outer.resolve_callable(step)

    def resolve_llm(self, agent: Agent) -> BaseLLM:
        """Resolve an agent's model through the outer system."""
        return self.outer.resolve_llm(agent)
