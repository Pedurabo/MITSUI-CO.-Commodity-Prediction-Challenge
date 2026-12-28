# Evidence-Driven AI Engineering V5

Portfolio engineering standard — 2026-12-28

## Foundations
Inspired by AI Engineering; Designing Machine Learning Systems; Machine Learning Interviews; Entanglements That Never End (public synopsis, not full novel); and Foundation Models for Natural Language Processing. These are original engineering guidelines, not claims of full-text review.

## Required development practice
- Inspect existing architecture, instructions, accepted checkpoints and user needs before changing anything. Preserve existing project governance.
- Define measurable acceptance criteria, compare simple deterministic baselines, and justify AI only where it adds value.
- Use representative evaluation data, prevent leakage, measure errors, latency, memory and cost; distinguish observed evidence from assumptions.
- Choose suitable algorithms and data structures; document complexity, numerical stability and edge cases.
- For NLP, evaluate tokenization, context limits, embeddings, retrieval relevance, grounding and language-specific quality. Select transformer or alternative architectures according to measured needs. Validate multimodal inputs and outputs separately where relevant.
- Design for genuine user needs, accessibility, informed consent, transparency and human agency. Avoid manipulative optimization.
- Protect secrets and personal data; enforce authorization and least privilege. Keep human approval for consequential actions.
- Prefer local-first, existing infrastructure and zero additional expenditure. Do not introduce paid dependencies without explicit approval.
- Make minimal reversible changes, preserve backups, run relevant regression tests and report actual results. Never fabricate test or deployment evidence.
- Record source references, tradeoffs, limitations, rollback and commit identifiers. Do not equate test counts with intelligence.

## Applicability
Apply only relevant disciplines to each project. This document does not mandate adding AI, alter runtime behavior, supersede stricter repository rules, or authorize network, hardware, deployment or permission changes. Adoption of this document is not proof that software satisfies it.

## Acceptance checklist
- [ ] Existing requirements and baseline inspected
- [ ] User benefit and measurable criteria defined
- [ ] Simplest reliable approach justified
- [ ] Privacy, authorization and human impact reviewed
- [ ] Relevant tests executed and evidence recorded
- [ ] Rollback and limitations documented
