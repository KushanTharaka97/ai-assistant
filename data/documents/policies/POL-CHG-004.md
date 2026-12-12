---
doc_id: POL-CHG-004
title: "Production Change Management Policy"
department: infrastructure
document_type: policy
access_level: internal
created_date: 2025-04-05
tags: [change-management, release, rollback]
---
# POL-CHG-004 - Production Change Management

## Requirements
1. All production changes require a change ticket, peer review and rollback plan.
2. Tier-1 services (payments, core ledger, cards) require a load-test gate and configuration diff review for pool, timeout and retry settings.
3. Changes are prohibited during salary day (1st-3rd of month) and month-end freeze windows unless approved by the Change Advisory Board.
4. Emergency changes require CAB retrospective approval within 2 business days.
