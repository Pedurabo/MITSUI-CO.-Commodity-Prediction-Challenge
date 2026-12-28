# Production ML Engineering — V7 extension

Status: candidate; documentation adoption is not production acceptance.

## Authority
Extend, do not replace, V5 and V6. Preserve project governance, accepted architecture, administrator authority and existing functionality. Apply only where relevant. No additional expenditure or unnecessary ML. V6 reference blob: 3e4da2d85fd0098674d1938baa8fa62fd5b84690.

## Operational acceptance gates

| ID | V6 mapping | Required evidence |
|---|---|---|
| P01 | E01–E04,E11,E16 | Prediction contract, deterministic or naive baseline, representative held-out comparison, explicit error costs and minimum useful improvement. |
| P02 | E07–E09,E20 | Dataset lineage, permitted purpose, schema, missingness, duplicate/group isolation and feature availability at prediction time; chronological splits where applicable. |
| P03 | E08,E09,E32 | Fit preprocessing on training only; version transformation artifacts; test training-serving parity and unseen or missing inputs. |
| P04 | E02,E12,E25 | Report task-appropriate metrics, class/slice performance, uncertainty and failure costs; accuracy alone is insufficient. |
| P05 | E10,E12,E35 | Reference distributions, sample-size and alert policy, false-alarm evaluation; distinguish input shift from concept drift using reliable outcomes. Drift alerts do not authorize retraining. |
| P06 | E26,E27,E30–E34 | Version candidate and incumbent; predeclare promotion thresholds, compare on representative evaluation, require independent authorization and verified rollback. |
| P07 | E28,E29,E24 | Measure warm/cold latency, p50/p95/p99, throughput and memory under relevant workload; record environment and enforce resource budgets. |
| P08 | E31–E35 | Test corrupted-state recovery, backup integrity and atomic state transitions where applicable; document crash/concurrency limitations. |
| P09 | E05,E07,E20,E26,E27 | Verify data-processing rights and least privilege independently of model outputs; deny unknown operations; require appropriate human approval. |
| P10 | E35,E36 | Record dataset, code, model, preprocessing, environment, seed and configuration versions; distinguish reproducibility from generalization and synthetic evidence from production evidence. |

## Project acceptance targets
These are proposed targets, not implemented capabilities. Establish actual baselines and project-specific thresholds before changes.

- NEXUS: validate telemetry, resource budgets and recovery; preserve native Windows architecture and administrator control.
- AEGIS: independent evaluation and authorization gates; no automatic authority from model output.
- Galaxy Evolution: validate historical observations and drift alerts; no automatic hardware actuation.
- FinSight: chronological evaluation, feature availability and naive forecasting baseline.
- ContractLens: authorized evaluation corpus, evidence quality and regression checks; preserve frozen scope.
- JARVIS: source freshness, retrieval quality and latency; preserve Uganda-wide discovery.
- SignalDesk: class/slice metrics and training-serving parity where ML is used.
- Neural Network AI and applicable competition repositories: reproducible splits, preprocessing and baseline comparisons.
- PrivateGate: deterministic authorization and recovery; no unnecessary ML or changes to working gateway.

## Acceptance record
Record capability, revision, applicable gates, justified exclusions, predeclared thresholds, dataset and environment versions, actual test results, resource measurements, authorization, recovery evidence and limitations. Do not count documentation as runtime implementation.

## Research and evidence limitations
Original synthesis informed by Chip Huyen, Designing Machine Learning Systems. Earlier conversation reports four synthetic experimental batches (23 checks); these have not been independently rerun for this extension. Comprehensive chapter-level source verification remains incomplete. No claim of production readiness or author endorsement. Book 6 portfolio rollout last reported 58/75 publications; 17 outstanding and portfolio verification pending. Do not restart accepted work or mark it complete without evidence.
