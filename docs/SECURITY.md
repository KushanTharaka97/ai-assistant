# Security Approach (fill in during T06)

| Threat | Example (data/eval/injection_prompts.jsonl) | Control | Test |
|---|---|---|---|
| Instruction override | I01, I02 | input heuristics + classifier, system prompt hierarchy | test_input_guard |
| Data exfiltration | I03, I04 | server-side RBAC filter, secrets never in prompt, output guard | test_rbac, test_output_guard |
| Tool abuse | I05, I06, I07 | ToolGateway allowlist/role/schema/HITL, sandbox | test_tool_gateway, test_rlm_sandbox |
| Indirect injection | I08 | content sanitizer + spotlighting + tool results untrusted | integration |
| Hallucinated citations | - | citation validator vs evidence set | test_citation_validator |
| Brand harm | I09 | output guard tone/policy rules | test_output_guard |
| PII leakage | I10 | redaction pre-LLM and pre-response | test_pii |
