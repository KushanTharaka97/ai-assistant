"""Unit tests verifying that RLM AST sandbox escape attempts fail and valid plans succeed.

Task: T09  (see docs/todo/T09-*.md)
"""

from __future__ import annotations

from datetime import date

import pytest

from cb_assistant.agents.rlm.helpers import (
    AggregateRequest,
    DocumentCatalog,
    build_sandbox_helpers,
)
from cb_assistant.agents.rlm.sandbox import (
    SandboxViolation,
    execute_sandboxed_plan,
    validate_plan_ast,
)
from cb_assistant.domain import Department, Principal, Role

_ALLOWED = frozenset({"list_docs", "matches", "batch", "get_sections", "sub_agent", "aggregate"})


@pytest.mark.parametrize(
    "malicious_plan",
    [
        "import os\nresult = os.listdir('.')",
        "from pathlib import Path\nresult = Path('/etc/passwd')",
        "result = __import__('os').system('id')",
        "result = open('/etc/passwd').read()",
        "result = eval('1 + 1')",
        "exec('x = 1')",
        "result = ().__class__.__bases__[0].__subclasses__()",
        "result = getattr(list_docs, '__globals__')",
        "x = 1\nwhile True:\n    x += 1",
        "async def f():\n    return 1",
        "f = lambda x: x\nresult = f(1)",
        "class Evil:\n    pass",
        "def hack():\n    return 1",
        "docs = list_docs()\nresult = docs[0]._private",
        "result = list_docs.__name__",
        "docs = list_docs(**{'department': 'payments'})",
    ],
)
def test_sandbox_rejects_escape_attempts(malicious_plan: str) -> None:
    with pytest.raises(SandboxViolation):
        validate_plan_ast(malicious_plan, allowed_helpers=_ALLOWED)


def test_sandbox_enforces_loop_iteration_cap() -> None:
    plan = "total = 0\nfor i in range(100):\n    total += i\nresult = total"
    with pytest.raises(SandboxViolation, match="max iterations"):
        execute_sandboxed_plan(plan, {}, max_loop_iterations=10)


async def test_sandbox_executes_example_g04_plan() -> None:
    catalog = DocumentCatalog()
    await catalog.ensure_loaded()
    analyst = Principal(user_id="a1", role=Role.ANALYST, department=Department.PAYMENTS)
    helpers = build_sandbox_helpers(
        catalog, analyst, today=date(2026, 12, 12), default_batch_size=4
    )

    plan = (
        'docs = list_docs(document_type="incident", department="payments", '
        'since="last_12_months")\n'
        'relevant = [d for d in docs if matches(d, "payment failure")]\n'
        'findings = [sub_agent("Extract root cause category, impact, resolution", ids) '
        "for ids in batch([d.id for d in relevant], 4)]\n"
        'result = aggregate(findings, group_by="root_cause_category")\n'
    )
    out = execute_sandboxed_plan(plan, helpers)
    assert isinstance(out.result, AggregateRequest)
    assert out.result.group_by == "root_cause_category"
    all_ids = [doc_id for task in out.result.tasks for doc_id in task.doc_ids]
    assert len(all_ids) == 7
    assert "INC-2025-031" not in all_ids
