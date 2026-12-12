---
doc_id: ARCH-001
title: "Payment Orchestrator Architecture"
department: payments
document_type: architecture
access_level: internal
created_date: 2025-05-12
tags: [payment-orchestrator, kafka, gateway, database, resilience]
---
# ARCH-001 - Payment Orchestrator Architecture

## Overview
The payment-orchestrator routes customer payment instructions (fund transfer, QR, bill payment, card online) from channels to rails: CEFT/SLIPS (interbank), LankaQR, biller aggregator and card scheme.

## Components
- API layer (stateless pods behind the API gateway).
- Orchestrator core with PostgreSQL (pooled via HikariCP-style pool) for instruction state.
- Event bus (Kafka) for debit/credit events and notifications.
- Rail gateways with mutual TLS to each external partner.
- Core ledger posting API (synchronous) for debit and credit.

## Resilience
Timeouts: 3s to ledger, 8s to partners. Retries with exponential backoff only for idempotent calls. Circuit breaker per rail (planned). Idempotency key per customer instruction (see INC-2026-118).

## Known Risks
Database connection pool sizing, certificate lifecycle for each rail gateway, and partner latency.
