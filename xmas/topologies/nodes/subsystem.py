"""A node that is not an agent: a :class:`SubsystemNode` runs a whole system.

Subsystems live in ``MAS.subsystem_nodes``, never in ``MAS.agents``,
so prompts, encodings and prompt optimizers see agents only. Their maps rename
between the inside and the graph: every map is ``{name inside: name in the
graph}``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from xmas.topologies.nodes.script import names_map

if TYPE_CHECKING:  # pragma: no cover
    from collections.abc import Mapping

    from xmas.mas import MAS
    from xmas.values import ValueType

__all__ = [
    "SubsystemNode",
]


@dataclass(frozen=True)
class SubsystemNode:
    """A node that runs a whole typed system on values of the outer one.

    The inner system starts from the mapped values, runs on the outer run's
    meter, and its writes come back under their outer names. Types carry over:
    an outer value has the type of the inner value it maps to.

    Attributes:
        name: Unique node name in the outer MAS.
        system: The inner typed system; it may hold subsystems itself.
        reads: ``{inner input: outer value}``, one entry for every input the
            inner system declares.
        writes: ``{inner value: outer value}`` for the inner writes the outer
            system keeps; at least one.
        frozen: Whether the node is frozen: no optimizer changes its prompt, model, wiring or edges.
    """

    name: str
    system: MAS
    reads: Mapping[str, str]
    writes: Mapping[str, str]
    frozen: bool = False

    def __post_init__(self) -> None:
        """Check the maps against the inner system and keep plain copies of them."""
        if not self.name:
            raise ValueError("A subsystem needs a name.")
        where = f"SubsystemNode {self.name!r}"
        info = self.system.checked(f"{where}: the system in a subsystem must be typed.")
        reads = names_map(where, "reads", self.reads)
        writes = names_map(where, "writes", self.writes)
        inputs = sorted(self.system.inputs)
        if sorted(reads) != inputs:
            raise ValueError(f"{where}: reads must map exactly the inner inputs {inputs}, got {sorted(reads)}.")
        written = sorted(info.writers)
        if not writes or not set(writes) <= set(written):
            raise ValueError(f"{where}: writes must map inner writes, some of {written}, got {sorted(writes)}.")
        object.__setattr__(self, "reads", reads)
        object.__setattr__(self, "writes", writes)

    def types(self) -> tuple[dict[str, ValueType], dict[str, ValueType]]:
        """Return the outer reads and writes, each with the type of its inner value: ``{outer: type}``."""
        inner = self.system.checked().types
        reads = {outer: self.system.inputs[name] for name, outer in self.reads.items()}
        return reads, {outer: inner[name] for name, outer in self.writes.items()}

    def to_dict(self) -> dict[str, Any]:
        """Return the plain-data form, the inner system as its own typed spec."""
        data: dict[str, Any] = {
            "name": self.name,
            "reads": dict(self.reads),
            "writes": dict(self.writes),
            "system": dict(self.system.to_dict()),
        }
        if self.frozen:
            data["frozen"] = True
        return data
