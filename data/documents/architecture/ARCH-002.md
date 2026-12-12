---
doc_id: ARCH-002
title: "Core Ledger and Integration Architecture"
department: core_banking
document_type: architecture
access_level: confidential
created_date: 2025-07-01
tags: [core-banking, ledger, replication, failover]
---
# ARCH-002 - Core Ledger and Integration Architecture

## Overview
The core ledger is the system of record for accounts and balances. It runs on a primary/replica relational cluster with synchronous replication to a DR replica in a second data centre.

## Integration
Channels never talk to the ledger directly. All postings go through the Ledger Posting API (idempotent, 3s SLA). Read-only balance queries may use read replicas with up to 2s lag.

## Failover
Automatic failover promotes the replica in about 90 seconds. Applications must re-resolve DNS and validate pooled connections after failover. RPO is zero; RTO target is 5 minutes.
