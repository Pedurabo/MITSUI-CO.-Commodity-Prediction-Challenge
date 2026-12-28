# Numerical ML Engineering — V9 extension

Status: publication candidate; application runtime acceptance and production promotion remain separate gates.

## Authority
Extend V5–V8, preserve all existing project-specific governance, evidence, authorization, architecture, and zero additional expenditure. Apply relevant requirements only.


Original engineering guidance informed by standard mathematics and the authors' public companion page and selected indexed sections of *Mathematics for Machine Learning* (Deisenroth, Faisal, Ong, Cambridge University Press, 2020; https://mml-book.com). The complete PDF was not retrieved and no exhaustive chapter review or solved exercise claim is made.

## Acceptance gates
- M01: Record tensor dimensions, axis meanings, units, dtype, finite domain, valid ranges and shape mismatch behavior; reject undefined distances and zero-norm normalization unless an explicit contract specifies otherwise.
- M02: For linear solves verify residuals with a scale-aware tolerance; inspect rank and conditioning. Prefer solve, QR or SVD over explicitly forming an inverse; avoid normal equations when conditioning is problematic. Explain nonunique solutions and rank cutoffs.
- M03: Match geometry to the task. Check feature scaling, metric assumptions, inner products, coordinate frames, projection orthogonality and reconstruction residuals. Do not confuse cosine similarity with correctness.
- M04: Choose factorization by matrix structure: use Cholesky only for appropriate positive-definite matrices; orthogonal decompositions or SVD for least squares and rank-sensitive tasks. Check reconstruction and orthogonality, and compare subspaces rather than arbitrary signs or bases in degenerate eigenspaces.
- M05: Verify analytic gradients on small smooth fixtures using central differences or independent automatic differentiation. Compare absolute and relative errors with a justified step size; nonsmooth or constrained domains need suitable directional checks.
- M06: Define objective, constraints, units, feasible set, iteration budget, termination reasons, scaling and fallback. Test objective change, residuals, constraint violation and appropriate stationarity conditions. Do not claim global optimality without assumptions and supporting evidence; test multiple starts when justified.
- M07: Check probability support, normalization, covariance symmetry and PSD conditions, and log-domain stability. Distinguish sample and population quantities; reject nonfinite values and avoid silent clipping of invalid covariance or probabilities.
- M08: For regression compare naive baseline, residuals, rank and held-out errors. Fit preprocessing and regularization choices without test leakage. Interpret coefficients only under stated assumptions, not as causal effects.
- M09: For dimensionality reduction fit training-only centering/scaling and decomposition; validate held-out reconstruction and downstream utility. Report retained variance and resource tradeoffs, not just number of components.
- M10: For density models require normalized likelihood, stable log-domain evaluation, valid covariances, degenerate-component handling and held-out likelihood. For mixtures, evaluate sensitivity to initialization and avoid treating latent components as established real-world categories.
- M11: For margin classifiers select features, scaling, regularization and any kernel on training/validation data; test class-specific errors and margin feasibility. Scores are not probabilities; calibrate separately when justified.
- M12: Verify against independent known cases and representative failures. Use scale-appropriate absolute and relative tolerances, deterministic seeds where needed, recorded library versions and bounded resources. Separate synthetic reference evidence from actual product acceptance.

## Apply proportionately
Use mathematical gates only when relevant; deterministic applications need no new model. Prefer installed, supported numerical libraries and avoid new dependencies or hardware changes absent authorization. Preserve V5–V8 evaluation, privacy, security, approval, rollback and deployment controls. In human-impact contexts, never infer authority from a statistical score.

Sources for scope and further study: https://mml-book.github.io/ and https://mml-book.github.io/book/mml-book.pdf (official personal-use PDF; not redistributed).

## Mapping and first evidence
M01–M05 refine V6 E13–E15,E23 and V8 Q03,Q05,Q11; M06 refines V6 E24 and V8 Q07,Q11; M07 refines V8 Q01–Q05; M08–M11 refine V7 P01–P05 and V8 Q09–Q15; M12 retains V6 E32–E36, V7 P10 and V8 Q16–Q18. These mappings do not replace earlier gates.

B9-BATCH01: 12/12 synthetic reference checks passed after correcting a scale-inappropriate absolute tolerance in the initial test run (11/12). These results validate the fixtures, not production systems. Record actual project evidence before claiming compliance.

## Reference validation and project profiles

Batches 01–06: 203 accepted synthetic mathematical reference tests. Batch 07: 16 additional profile/fixture checks, including 11 project-shaped synthetic scenarios. None of these constitutes a live application, physical-device, dataset, model or production acceptance result. All 18 protected historical artifacts verified; no historical tests repeated. V5–V8 governance is retained.

For projects without a specific profile below, inspect the current authoritative repository, apply only relevant gates, record justified exclusions and keep deterministic business rules. No project must add ML, new dependencies, infrastructure or automatic actions merely to meet V9.

### Project-Nexus

- Scope: Native Windows local-first platform; existing read-only data-first design requires controlled recommendations.
- Applicable gates: M01, M05, M06, M07, M12.
- Candidate task: Offline evaluation of advisory resource allocation, only if trustworthy telemetry and owner-approved performance objective exist.
- Required acceptance: Known feasible synthetic allocation; bounded iterations, feasible budget, baseline heuristic and explicit no-actuation policy; actual telemetry validation and user authorization before any promotion.
- Non-goals: No CPU/GPU actuation, autonomy expansion, service restart, network change or hardware tuning.
- Source anchor: `docs/DATA-AI-ADOPTION.md` (Git blob `bd47f33c12f588a02d0e73613a9e5dd558fa60ee`, inspected excerpt); branch `main`.
- README blob: `b6b485c6ef8233b8440f1a21cc8bde947cd4fbc8`.

### Project-AgriSmart

- Scope: Read-only feed analytics has bounded reporting and stock forecasts, explicit grams and UGX totals, farm-scoped queries.
- Applicable gates: M01, M07, M08, M12.
- Candidate task: Evaluate existing stock forecast against simple chronological baseline using authorized historical farm records.
- Required acceptance: Compare held-out dates, grams/day units, sparse history and missing observations; check per-farm isolation and reconcile costs using existing exact arithmetic.
- Non-goals: No ledger rewrite, cross-farm data, automatic purchases, veterinary treatment or paid service.
- Source anchor: `agri_core/feed_analytics.py` (Git blob `8a87bb988ea86e1bb942b58b7bfa4baa5b276472`, inspected excerpt); branch `main`.
- README blob: `c00cce67077365d3e9bb51dee06129a2fecb7cc6`.

### ContractLens

- Scope: Contract Q&A independently verifies quotations; chunk interface records source indices and character offsets.
- Applicable gates: M01, M03, M12.
- Candidate task: Evaluate existing retrieval and exact citation match using authorized document fixtures and deterministic source spans.
- Required acceptance: Report relevant-document recall separately from exact citation integrity and missing evidence; use correct UTF-16 offset conventions for TypeScript and preserve original text.
- Non-goals: No reconstruction of unprovided documents, embedding replacement, authorization change or production deployment; remote chunking snapshot differs from previously reported local correction.
- Source anchor: `lib/chunking.ts` (Git blob `86c9f34dc1056f30b62621625a9478c20966ecea`, inspected excerpt); branch `main`.
- README blob: `d9147d60f2029376305f954b00ee4d4498567725`.

### Finsight

- Scope: Frozen conservative financial reasoning backend; workbench verifies extracted documents and abstains on inconsistent evidence; existing Vitest/typecheck scripts.
- Applicable gates: M01, M07, M12.
- Candidate task: Measure extraction/field accuracy, units and provenance on authorized annotated documents; report abstention separately.
- Required acceptance: Field-level errors and missingness, validated scale compatibility and exact deterministic arithmetic; rerun affected extraction tests only.
- Non-goals: No forecasting, financial reasoning changes, trading recommendations or unapproved external document processing.
- Source anchor: `server/package.json` (Git blob `3447ed7851c756daf8d6147b921de4a43f0dc5b3`, inspected excerpt); branch `main`.
- README blob: `8fa4d7c2f6b3e134c91103624ce2a7fcc9e69a6f`.

### Signaldesk

- Scope: Offline incident lifecycle with Room, durable outbox and synchronization diagnostics; data governance separates observation from action.
- Applicable gates: M01, M11, M12.
- Candidate task: Only if actual labeled examples and an approved use case exist, compare advisory categorization with simple rules.
- Required acceptance: Holdout by group/time where appropriate; report class counts, slice recall, coverage and abstention; preserve offline state, idempotency and manual incident control.
- Non-goals: No automatic escalation, classification-driven action, data exports or synchronization change.
- Source anchor: `docs/DATA-AI-ADOPTION.md` (Git blob `61fb108a1158be86002fe5305a2cbb5d2876c125`, inspected excerpt); branch `main`.
- README blob: `1332d872ac3960946f3b5b981fd345c4eb20f3dc`.

### TeleRehab

- Scope: Android camera pose and knee-angle range tracking with therapist-managed programs and offline evidence.
- Applicable gates: M01, M03, M07, M12.
- Candidate task: Validate existing geometric angle calculation using synthetic geometry and authorized representative motion fixtures.
- Required acceptance: Known angle, degenerate vector, coordinate and unit convention; person-disjoint evaluation and clinician-reviewed criteria before any clinical use.
- Non-goals: No clinical decision substitution, prescribing exercises, automatic treatment changes or collection of patient records.
- Source anchor: `docs/DATA-AI-ADOPTION.md` (Git blob `eb43992f06430cef497bfacceffdc73aa14f1226`, inspected excerpt); branch `main`.
- README blob: `57f06edaf312dda58c65f3674ef10b595949d262`.

### Jarvis-Android

- Scope: User-controlled geographic discovery with source-aware place results and separate device/navigation acceptance.
- Applicable gates: M01, M03, M11, M12.
- Candidate task: Evaluate existing ranking and result completeness for representative public place queries.
- Required acceptance: Relevant public listing coverage, stable ties, explicit no-result behavior; verify Android handoff on device separately from backend scores.
- Non-goals: No location tracking expansion, unsupported destination claim, automated navigation or user-location disclosure.
- Source anchor: `docs/JARVIS-DEVELOPMENT-ROADMAP.md` (Git blob `aebafd104bb72de03a8a78c804725e577eaae17f`, inspected excerpt); branch `main`.
- README blob: `1ace85b6e17516950ee403bbdffde00e7c2577c3`.

### jarvis-uganda-geo-service

- Scope: Separate geographic API; municipality tests distinguish candidate boundaries from verified administrative membership.
- Applicable gates: M01, M03, M12.
- Candidate task: Validate existing locality and category matching with labeled public geographic fixtures.
- Required acceptance: Reference distance/coordinate tests and range checks, explicit uncertain membership and provenance; preserve existing client/API contract.
- Non-goals: No collection or monitoring of private individuals, no expanded tracking, no deployment.
- Source anchor: `geo/uganda-municipality-search.test.js` (Git blob `eed636efa4cb8085402a4cf061e59f33c219b1ff`, inspected excerpt); branch `main`.
- README blob: `069f35a1b77e56c8f762294842e7ec92cd98faa4`.

### my-s20-to-s26-galaxy-tuneup

- Scope: Observation-store validates schema/provenance and integrity; README explicitly limits permanent performance claims.
- Applicable gates: M01, M07, M09, M12.
- Candidate task: Read-only descriptive analysis of integrity-checked observations; PCA only if multiple comparable measured features and useful held-out reconstruction.
- Required acceptance: Separate physical observations from simulation; unit consistency, sample size, missingness and independent baseline comparison; preserve observation immutability.
- Non-goals: No automatic device/OS tuning, background sampling, hardware capability claim or permanent performance assertion.
- Source anchor: `tools/Galaxy.ObservationStore.psm1` (Git blob `7fa8dcb2798e579c382df27ddee2c6b9b434d5de`, inspected excerpt); branch `main`.
- README blob: `376a027388c0de1f69ce6f52a2d9a5b0383eea74`.

### TradeShift

- Scope: Approved unified tenant-aware platform, reports and procurement workflow; architecture and commercial assumptions are controlled.
- Applicable gates: M01, M08, M12.
- Candidate task: Only if approved representative records exist, evaluate read-only demand or workload estimates against chronological simple baseline.
- Required acceptance: Explicit target units, date availability, group/time split, residual errors and cost of misses; human review and tenant isolation.
- Non-goals: No change to locked decisions, automatic supplier approvals, procurement or paid services.
- Source anchor: `docs/DECISIONS.md` (Git blob `84d3ddfac3f09e57307c91f3750fc9207650f40d`, inspected excerpt); branch `main`.
- README blob: `d03aa734e78a053d367e1b27c510e946512b8c88`.

### Neural-Network-AI

- Scope: Default branch root only contains AGENTS.md and docs; no actual model implementation or dataset has been established.
- Applicable gates: M01, M02, M03, M04, M05, M06, M07, M08, M09, M10, M11, M12.
- Candidate task: Use V9 reference baselines for future explicitly scoped learning experiments only.
- Required acceptance: Identify actual dataset rights, task, train/validation/test splits, baseline and reproducibility before code or model promotion; test relevant numerical invariants.
- Non-goals: No invented model, training pipeline, dataset or deployment claim.
- Source anchor: `docs/DATA-AI-ADOPTION.md` (Git blob `8a0ef2cb09f0a227b81af2647215eb9846b00541`, inspected excerpt); branch `main`.
- README unavailable; repository root listing inspected.

## Publication and continuity

Publish this exact standard only through approved repository branch and review rules; preserve all pre-existing AGENTS.md content and V5–V8 artifacts. Independently read back every publication. A published governing document does not activate runtime behavior. Book 9 source limitations remain as documented above.
