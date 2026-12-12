# T15 - Tests, evaluation and feedback loop
**Goal:** Prove quality with automated checks; close the feedback loop (bonus).  **Rubric:** Code Quality 5%  **Depends on:** T08+  **Est:** 3h

## Checklist
- [x] Unit tests already listed in stubs under `tests/unit`.
- [x] `scripts/run_eval.py`: run `golden_questions.jsonl` as each role -> check expected route, expected doc_ids in citations, forbidden leakage (G08/G09), multi-turn (G11). Output a table + save JSON.
- [x] Injection suite `injection_prompts.jsonl` -> pass rate.
- [x] Optional LLM-as-judge (Gemini pro) for faithfulness; log to LangSmith dataset (`client.create_dataset`, `evaluate`). *(Implemented as opt-in helpers verified offline with fakes; live execution available via `--mode live --langsmith-dataset`.)*
- [x] Feedback endpoint stores thumbs + comment, attaches to LangSmith run; weekly "low-rated answers" report script (document how it would tune prompts/alpha).

## Commit
`test(eval): golden set, injection suite, feedback loop`
