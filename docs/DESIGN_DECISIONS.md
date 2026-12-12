# Design Decisions (fill in as you build)

## 1. Model selection rationale (required by assignment)
- Gemini 2.5 Flash: supervisor routing, validator, reranker, RLM batch sub-agents -> low latency/cost, good structured output.
- Gemini 2.5 Pro: final synthesis and RLM aggregation -> higher reasoning quality where wrong answers are costly.
- gemini-embedding-001 @ 768d: same vendor; truncated dims reduce storage/latency with small recall loss.
- TODO: record measured latency/cost per scenario from LangSmith.

## 2. Memory design (required by assignment)
- TODO: explain the 4 layers from T07, token budget, summarisation trigger, partitioning by user, what is NOT stored (PII, content above clearance).

## 3. Retrieval design
- TODO: why dotproduct single index, alpha value and how chosen, namespace per document_type, chunk-by-heading, rerank trade-off.

## 4. Why a ToolGateway
- TODO: single choke point for authz/validation/timeouts/audit; agents never hold tool functions.

## 5. Multi-agent state management and failure containment
- TODO: state ownership table (see ARCHITECTURE.md section 6), errors-as-data, bounded loops.
