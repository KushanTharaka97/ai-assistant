---
doc_id: POL-INC-002
title: "Incident Severity, Escalation and Post-Incident Review Policy"
department: infrastructure
document_type: policy
access_level: internal
created_date: 2025-02-01
tags: [incident-management, severity, escalation, pir]
---
# POL-INC-002 - Incident Severity, Escalation and Post-Incident Review

## Severity Levels
- SEV1: critical customer-facing service down or financial loss risk. Bridge within 10 minutes; executive notification within 30 minutes.
- SEV2: major degradation affecting a customer segment. Bridge within 30 minutes.
- SEV3: minor degradation with workaround.

## Escalation
On-call engineer -> Service owner -> Head of Engineering -> CTO. SEV1 incidents affecting payments must be reported to the regulator within 4 hours where thresholds in POL-DATA-003 apply.

## Post-Incident Review
A blameless post-incident review (PIR) is mandatory for SEV1/SEV2 within 5 business days. Every PIR must record root cause category, action items with owners and due dates.
