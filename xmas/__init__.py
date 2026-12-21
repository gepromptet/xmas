"""xmas: a lightweight framework for building and optimizing multi-agent systems.

xmas is promptolution's abstractions lifted one level. The multi-agent system is
the predictor, and its per-agent prompts, its topology and its per-node model
bindings are components an optimizer can improve. A one-agent system is not an
analogy to a promptolution predictor; it is one.

Note:
    The build reads ``__version__`` from this file (see ``[tool.hatch.version]``
    in ``pyproject.toml``), so keep the assignment a plain string literal.
"""

import importlib
import importlib.util
import typing

from xmas.bundles.examples import Check, Example
from xmas.bundles.verify import VerifyFailed, VerifyReport, VerifyWarning
from xmas.config import Config, ModelEntry, ModelNameWarning
from xmas.errors import (
    BadFormat,
    BudgetExceeded,
    ErrorKind,
    MissingModel,
    RaceLost,
    RunStatus,
    Stopped,
    XmasError,
)
from xmas.harnesses.asking import ReplayAsker
from xmas.harnesses.budget import Budget, CancelFlag, cancel_flag
from xmas.harnesses.records.health import Health, HealthSettings
from xmas.harnesses.records.store import Store as RunStore
from xmas.harnesses.records.trace import AgentRecord, Event, TokenUsage, ToolCall, Trace
from xmas.harnesses.tools import tool
from xmas.llms import APILLM, CallLog, ScoredSequence, TokenPrice
from xmas.mas import MAS
from xmas.media import Audio, Capabilities, Document, File, Image, Ref, Table
from xmas.tasks import GSM8KTask, MASTask
from xmas.topologies.edges.chains import ForEach
from xmas.topologies.edges.edge import Edge, EdgeKind
from xmas.topologies.graph import END, START
from xmas.topologies.nodes.agent import Agent
from xmas.topologies.nodes.human import Asker, HumanNode, Pause, Question, answer_value
from xmas.topologies.nodes.script import ScriptNode
from xmas.topologies.nodes.subsystem import SubsystemNode
from xmas.values import JSON, TEXT, ValueType

if typing.TYPE_CHECKING:  # pragma: no cover
    from xmas.harnesses.tools.mcp import MCPTools

__version__ = "0.1.0"

__all__ = [
    "APILLM",
    "END",
    "JSON",
    "MAS",
    "START",
    "TEXT",
    "Agent",
    "AgentRecord",
    "Asker",
    "Audio",
    "BadFormat",
    "Budget",
    "BudgetExceeded",
    "CallLog",
    "CancelFlag",
    "Capabilities",
    "Check",
    "Config",
    "Document",
    "Edge",
    "EdgeKind",
    "ErrorKind",
    "Event",
    "Example",
    "File",
    "ForEach",
    "GSM8KTask",
    "Health",
    "HealthSettings",
    "HumanNode",
    "Image",
    "MASTask",
    "MissingModel",
    "ModelEntry",
    "ModelNameWarning",
    "Pause",
    "Question",
    "RaceLost",
    "Ref",
    "ReplayAsker",
    "RunStatus",
    "RunStore",
    "ScoredSequence",
    "ScriptNode",
    "Stopped",
    "SubsystemNode",
    "Table",
    "TokenPrice",
    "TokenUsage",
    "ToolCall",
    "Trace",
    "ValueType",
    "VerifyFailed",
    "VerifyReport",
    "VerifyWarning",
    "XmasError",
    "__version__",
    "answer_value",
    "cancel_flag",
    "tool",
]

if importlib.util.find_spec("mcp") is not None:  # listed only when the extra is there, so `import *` works without it
    __all__ += ["MCPTools"]


def __getattr__(name: str) -> type:
    """Import ``MCPTools`` on first use, so ``import xmas`` works without the ``mcp`` extra (PEP 562)."""
    if name == "MCPTools":
        try:
            module = importlib.import_module("xmas.harnesses.tools.mcp")
        except ImportError as error:
            raise ImportError("MCPTools needs the mcp extra: pip install 'extreme-mas[mcp]'") from error
        found: type = module.MCPTools
        return found
    raise AttributeError(f"module 'xmas' has no attribute {name!r}")
