"""A node that is not an agent: a :class:`ScriptNode` runs a callable.

Script nodes live in ``MAS.script_nodes``, never in ``MAS.agents``,
so prompts, encodings and prompt optimizers see agents only. Their maps rename
between the inside and the graph: every map is ``{name inside: name in the
graph}``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "ScriptNode",
    "names_map",
]


@dataclass(frozen=True)
class ScriptNode:
    """A node that runs a registered callable (a tool or a script node function) without a model.

    Attributes:
        name: Unique node name in the MAS.
        uses: Name of the callable in the MAS's callables registry (its ``tools=``).
        reads: ``{parameter: value in the graph}`` for parameters whose value has
            another name; a parameter not listed reads the value of its own name.
        writes: ``{callable write: value in the graph}`` for writes stored under
            another name; a write not listed keeps its own name.
        frozen: Whether the node is frozen: no optimizer changes its prompt, model, wiring or edges.
    """

    name: str
    uses: str
    reads: Mapping[str, str] = field(default_factory=dict)
    writes: Mapping[str, str] = field(default_factory=dict)
    frozen: bool = False

    def __post_init__(self) -> None:
        """Check the names and keep plain copies of the maps."""
        if not self.name:
            raise ValueError("A script node needs a name.")
        if not self.uses:
            raise ValueError(f"ScriptNode {self.name!r} needs the name of the callable it uses.")
        for label in ("reads", "writes"):
            object.__setattr__(self, label, names_map(f"ScriptNode {self.name!r}", label, getattr(self, label)))

    def to_dict(self) -> dict[str, Any]:
        """Return the plain-data form; ``reads``, ``writes`` and ``frozen`` only when set."""
        data: dict[str, Any] = {"name": self.name, "uses": self.uses}
        if self.reads:
            data["reads"] = dict(self.reads)
        if self.writes:
            data["writes"] = dict(self.writes)
        if self.frozen:
            data["frozen"] = True
        return data


def names_map(owner: str, label: str, mapping: Any) -> dict[str, str]:
    """Return a plain copy of a ``{name: name}`` map, refusing anything else."""
    if not isinstance(mapping, Mapping) or not all(
        isinstance(k, str) and k and isinstance(v, str) and v for k, v in mapping.items()
    ):
        raise ValueError(f"{owner}: {label} must map names to names, got {mapping!r}.")
    return dict(mapping)
