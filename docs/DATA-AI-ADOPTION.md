# Data and AI development standard — v1.0

Adopted for this repository: 2026-12-28. Scope: engineering governance, not an implementation or production-readiness claim.

## Purpose

Develop useful, independently operable software on a trustworthy data foundation. This standard adapts the architectural principles in *The Data Foundation of the Frontier Firm* (especially pp. 5–6, 9–14 and 18) to local-first, incremental development. It does not require Microsoft Fabric, Foundry, Azure, or any new paid service.

## Mandatory design rules

1. Keep the existing application and authoritative data stores intact. Connect through explicit, supported interfaces; avoid redundant copying and forced migrations.
2. Define versioned data contracts before reuse: stable identifiers, domain meaning, units, timestamps, schema version, source/provenance, ownership and quality constraints. Keep business rules in reusable domain code, not scattered prompts or dashboards.
3. Separate source observations, derived conclusions, recommendations and authorized actions. Represent missing, stale, conflicting and invalid evidence explicitly; never fabricate positive evidence or treat inference as fact.
4. Default to least privilege and data minimization. Retain tenant/user boundaries, consent, purpose limitations and existing security controls. Never commit secrets, personal records or sensitive runtime configuration. A connector must not inherit unrestricted access.
5. Prefer a read-only integration for the first scenario. Treat external content as data, not instructions. Any consequential operation requires its own explicit authorization and auditable policy; no automatic execution capability is introduced by this standard.
6. Measure quality, correctness, latency, reliability and resource usage against representative scenarios. Preserve historical acceptance records; run focused regressions and actual integrated acceptance on changed functionality.
7. Preserve existing working infrastructure, independent operation and local/offline behaviour where applicable. Use compatible tools and avoid new mandatory paid dependencies or unapproved deployment changes.
8. Keep changes small, reversible and reviewable. Verify backups where applicable, preserve unrelated work, and record evidence, limitations and rollback before publishing.

## Minimum shared vocabulary

These are conceptual contract requirements, not an imposed database migration or already implemented API.

| Concept | Required semantics |
| --- | --- |
| Entity | Stable scoped identifier, type and owner |
| Observation | Source, event time, observed value, units, freshness and quality |
| Evidence | Source reference, integrity/provenance, scope and verification state |
| Policy | Versioned purpose, access scope and explicit authorization boundary |
| Outcome | Target metric, actual measured result and acceptance status |

Use existing domain-specific names and schemas where compatible; map at the integration boundary rather than rewriting established models.

## First implementation gate

Select one narrowly scoped, useful read-only scenario from the existing repository. Inspect its actual source and contracts, establish the data owner and measurable outcome, and verify correctness against representative authorized or synthetic records. For research or demonstration projects, use reproducible public/synthetic datasets and report evaluation limitations. No runtime expansion or new integration is presumed.

Before release, record:

- Outcome, baseline, target, accountable owner and authorized data scope.
- Source contracts and versioning; tests for missing, invalid, stale and unauthorized input where applicable.
- Focused regression and representative end-to-end acceptance, with actual results separated from historical results.
- Resource/cost implications, failure behaviour, rollback and remaining dependencies.
- Exact Git checkpoint and status: proposed, implemented, tested, live-verified or released.

## Adoption boundary

This documentation does not grant permission to access another application, change network/security policy, deploy code, process real sensitive records, or expand automation. New integrations must be independently authorized, source-grounded and accepted. No feature, test result, data connection, or production capability is claimed by publishing this file.
