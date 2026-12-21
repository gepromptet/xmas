"""Loading a ``.mas`` bundle: its callables found, its models built and checked against the catalogue."""

from __future__ import annotations

import importlib
import sys
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Any

from xmas.bundles import bundle
from xmas.bundles.spec import validate_spec, validate_typed_spec
from xmas.config import Config, ModelEntry, build_llms, resolve_names, tool_sources
from xmas.harnesses.tools import Tool, index_tools, tool
from xmas.topologies.graph import TYPED_VERSION

if TYPE_CHECKING:  # pragma: no cover
    import os
    from collections.abc import Callable, Iterator, Mapping, Sequence

    from promptolution.llms.base_llm import BaseLLM

    from xmas.harnesses.tools import ToolSource
    from xmas.mas import MAS
    from xmas.media import Capabilities

__all__ = [
    "apply_overlay",
    "bound_models",
    "built_systems",
    "callable_sources",
    "declared_models",
    "imported",
    "load",
    "resolve_models",
    "spec_systems",
]


def load(  # noqa: PLR0913  the public signature: one keyword per loading option
    cls: type[MAS],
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
    """Load a ``.mas`` bundle, a folder or a zip, and build the system it holds; see :meth:`xmas.mas.MAS.load`."""
    files = bundle.read(path)
    spec = bundle.spec_of(files)
    bundle.read_optimize(files)
    settings = config

    def configured() -> Config:
        nonlocal settings
        if settings is None:
            settings = Config.load()
        return settings

    systems = list(spec_systems(spec))
    for system in systems:  # the shape first, so a malformed entry is named before any import
        (validate_typed_spec if system.get("version") == TYPED_VERSION else validate_spec)(dict(system))
    if overlay:
        apply_overlay(spec, overlay)
    sources = [*tools, *callable_sources(systems, tools, configured, trust=trust)]
    given = dict(llms or {})
    default_model = spec.get("default_model")
    # each system's default, a subsystem's too, is built unless llm= stands for them all
    missing = sorted(bound_models(systems, with_defaults=llm is None) - set(given))
    if missing:
        given.update(build_llms(missing, declared_models(systems), configured()))
    default = given.get(default_model) if llm is None and default_model is not None else llm
    mas = cls.from_dict(spec, llm=default, llms=given, tools=sources)
    mas.bundle = Path(path)
    if resolve:
        resolve_models(mas, configured())
    if verify is not None:
        mas.verify(verify, config=settings)
    return mas


def resolve_models(mas: MAS, config: Config) -> None:
    """Check every bound model id against the catalogue, warn per miss, and keep the misses in ``unresolved``."""
    bound: dict[str, list[str]] = {}
    for system in built_systems(mas):
        for agent in system.agents.values():
            name = agent.model if agent.model is not None else system.default_model
            if name is None:
                continue
            entry = system.models.get(name)
            ident = entry.model if isinstance(entry, ModelEntry) and entry.model else name
            bound.setdefault(ident, []).append(agent.name)
    labels = {ident: ("agent " if len(who) == 1 else "agents ") + ", ".join(who) for ident, who in bound.items()}
    resolution = resolve_names(labels, config)
    for warning in resolution.warnings:
        warnings.warn(warning, stacklevel=4)
    mas.unresolved = dict(resolution.suggestions)


def spec_systems(spec: Mapping[str, Any]) -> Iterator[Mapping[str, Any]]:
    """Yield a spec and each subsystem's inner spec, at every depth."""
    yield spec
    for subsystem in spec.get("subsystem_nodes") or []:
        if isinstance(subsystem, dict) and isinstance(subsystem.get("system"), dict):
            yield from spec_systems(subsystem["system"])


def apply_overlay(spec: Mapping[str, Any], overlay: Mapping[str, str]) -> None:
    """Rebind the agents of ``spec`` that ``overlay`` names to its model names; an unknown agent is refused."""
    agents = {item["name"]: item for item in spec["agents"]}
    unknown = sorted(set(overlay) - set(agents))
    if unknown:
        raise ValueError(f"The overlay names unknown agents {unknown}; the agents are {sorted(agents)}.")
    for name, model in overlay.items():
        agents[name]["model"] = model


def bound_models(systems: Sequence[Mapping[str, Any]], *, with_defaults: bool) -> set[str]:
    """Return the model names the agents of ``systems`` bind, and each system's default ``with_defaults``."""
    bound = {agent["model"] for system in systems for agent in system.get("agents", []) if agent.get("model")}
    if with_defaults:
        bound |= {system["default_model"] for system in systems if system.get("default_model")}
    return bound


def declared_models(systems: Sequence[Mapping[str, Any]]) -> dict[str, Capabilities]:
    """Return the ``models:`` entries of ``systems``; an outer entry wins over a subsystem's."""
    models: dict[str, Capabilities] = {}
    for system in reversed(systems):
        entries = system.get("models") or {}
        models.update({name: ModelEntry.parse(entry, f"models entry {name!r}") for name, entry in entries.items()})
    return models


def built_systems(mas: MAS) -> Iterator[MAS]:
    """Yield a system and each subsystem's system, at every depth."""
    yield mas
    for subsystem in mas.subsystem_nodes.values():
        yield from built_systems(subsystem.system)


def callable_sources(
    systems: Sequence[Mapping[str, Any]],
    supplied: Sequence[ToolSource | Tool],
    configured: Callable[[], Config],
    *,
    trust: bool,
) -> list[ToolSource | Tool]:
    """Return the tools and tool sources a bundle's callables need, besides those ``supplied``.

    A python callable is found (a :class:`Tool` as it is, a function made one
    when trusted) and bound to its ``params``; the remote ones of each named server
    share one :class:`~xmas.harnesses.tools.mcp.MCPTools` on the configured address.
    """
    offered = set(index_tools(supplied)) if supplied else set()
    built: dict[str, Tool] = {}
    servers: dict[str, dict[str, Mapping[str, str]]] = {}
    for system in systems:
        for name, entry in system.get("callables", {}).items():
            if name in offered or name in built:
                continue
            if entry.get("kind") == "python":
                built[name] = imported(name, entry, trust=trust)
            elif entry.get("kind") == "mcp":
                server = entry.get("server")
                if not isinstance(server, str):
                    raise ValueError(
                        f"Callable {name!r} is a remote tool with no server: pass tools=[...] offering it, or name "
                        "its server and configure [tools.<name>] url."
                    )
                servers.setdefault(server, {})[name] = entry.get("writes") or {name: "text"}
    return [*built.values(), *(tool_sources(servers, configured()) if servers else ())]


def imported(name: str, entry: Mapping[str, Any], *, trust: bool) -> Tool:
    """Find a python callable by its ``import`` path, as a tool named ``name`` bound to its ``params``.

    Untrusted, only a :class:`Tool` of a module already imported is taken: nothing is imported or wrapped.
    """
    target = entry.get("import")
    if not isinstance(target, str) or ":" not in target:
        raise ValueError(f"Callable {name!r} needs import: 'package.module:function', not {target!r}.")
    module, _, attribute = target.partition(":")
    refusal = (
        f"Callable {name!r}: {target!r} {{}}; a bundle may name any code, so pass tools=[...] offering it, "
        "or load(..., trust=True) (xmas --trust) for a bundle you trust."
    )
    if not trust and module not in sys.modules:
        raise ValueError(refusal.format("is in a module not imported yet"))
    try:
        found: Any = importlib.import_module(module)
        for part in attribute.split("."):
            found = getattr(found, part)
    except (ImportError, AttributeError) as error:
        raise ValueError(f"Callable {name!r}: {target!r} cannot be imported ({error}); pass tools=[...].") from None
    if isinstance(found, Tool):
        item = found if found.name == name else found.renamed(name)
    elif not trust:
        raise ValueError(refusal.format("is not a tool made with @tool"))
    elif callable(found):
        item = tool(found, name=name, writes=entry.get("writes"))
    else:
        raise ValueError(f"Callable {name!r}: {target!r} is a {type(found).__name__}, not a function.")
    params = entry.get("params")
    return item.bind(**params) if params else item
