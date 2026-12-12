---
doc_id: POL-DATA-003
title: "Data Classification and Handling Policy"
department: compliance
document_type: policy
access_level: internal
created_date: 2025-03-10
tags: [data-classification, pii, handling]
---
# POL-DATA-003 - Data Classification and Handling

## Classification Levels
- Public: approved for external release.
- Internal: for all employees.
- Confidential: restricted to named teams (e.g. customer-impact figures, financial loss details).
- Restricted: highest sensitivity (fraud rules, security testing results, board material).

## Handling
Customer PII (NIC, full card number, account numbers) must never be pasted into AI tools, chats or tickets. Use masked values (first 6 / last 4 for cards). AI assistants must respect the classification of the source document and must not disclose Confidential or Restricted content to users without the matching clearance.
