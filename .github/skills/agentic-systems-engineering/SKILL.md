---
name: agentic-systems-engineering
description: Design and validate bounded, reliable agentic workflows.
---
# Agentic Systems Engineering

- Prefer deterministic workflows; introduce agents only for demonstrated needs.
- Prefer a single agent before multi-agent orchestration.
- Use typed, least-privilege tools, bounded execution, explicit approval for consequential actions, and fail-closed authorization.
- Maintain durable state with provenance; treat external content as untrusted.
- Evaluate components and end-to-end outcomes against task-specific baselines.
- Report uncertainty and failures; observe execution without logging secrets.
- Make minimal reversible changes, validate acceptance, and preserve rollback.
- Respect project-specific instructions and existing security boundaries. Use local-first approaches with zero additional expenditure.
