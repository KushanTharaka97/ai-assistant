"""Recursive Language Model (RLM) research agent package.

Task: T09  (see docs/todo/T09-*.md)
"""

from cb_assistant.agents.rlm.aggregator import (
    BatchFinding,
    ResearchFindings,
    RootCauseGroup,
    aggregate_findings,
    normalize_category,
)
from cb_assistant.agents.rlm.budget import RLMBudget, RLMBudgetExceeded
from cb_assistant.agents.rlm.helpers import (
    AggregateRequest,
    DocMeta,
    DocumentCatalog,
    SubAgentTask,
    batch_items,
    build_sandbox_helpers,
    matches_doc,
    resolve_date_expr,
)
from cb_assistant.agents.rlm.planner import generate_search_plan
from cb_assistant.agents.rlm.research_agent import make_research_node
from cb_assistant.agents.rlm.sandbox import (
    SandboxResult,
    SandboxViolation,
    execute_sandboxed_plan,
    validate_plan_ast,
)

__all__ = [
    "AggregateRequest",
    "BatchFinding",
    "DocMeta",
    "DocumentCatalog",
    "RLMBudget",
    "RLMBudgetExceeded",
    "ResearchFindings",
    "RootCauseGroup",
    "SandboxResult",
    "SandboxViolation",
    "SubAgentTask",
    "aggregate_findings",
    "batch_items",
    "build_sandbox_helpers",
    "execute_sandboxed_plan",
    "generate_search_plan",
    "make_research_node",
    "matches_doc",
    "normalize_category",
    "resolve_date_expr",
    "validate_plan_ast",
]
