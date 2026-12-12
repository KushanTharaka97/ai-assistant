---
doc_id: ARCH-003
title: "Digital Banking Platform and API Gateway"
department: digital_banking
document_type: architecture
access_level: internal
created_date: 2025-09-18
tags: [mobile, internet-banking, api-gateway, identity]
---
# ARCH-003 - Digital Banking Platform and API Gateway

## Overview
Mobile and internet banking share a backend-for-frontend layer behind an API gateway that enforces OAuth2 tokens from the identity provider, rate limits per customer and WAF rules.

## Identity
Login uses the identity provider with a token cache in front of the user store. Step-up authentication (OTP/biometric) is required for payments above LKR 100,000.

## Observability
Distributed tracing with correlation IDs from gateway to ledger. Synthetic login and payment probes run every minute.
