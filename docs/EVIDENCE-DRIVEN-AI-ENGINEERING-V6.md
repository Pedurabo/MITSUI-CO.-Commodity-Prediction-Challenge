# Evidence-Driven AI Engineering — V6

Status: canonical candidate, pending repository adoption and verification.

## Authority and scope
This standard extends V5. Preserve V5, project governance, authorization boundaries, accepted architecture and existing working functionality. Resolve conflicts explicitly before changing code. AI-specific controls apply only to justified AI features; record non-applicability. Prefer local-first operation and zero additional expenditure. Do not introduce paid dependencies or infrastructure without owner approval.

## Requirements

| ID | Requirement | Acceptance evidence |
|---|---|---|
| E01 | Define the problem | Concrete problem and scope |
| E02 | Set measurable acceptance criteria | Criteria recorded before implementation |
| E03 | Prefer simplest reliable architecture | Alternatives and tradeoffs recorded |
| E04 | Validate user and business value | Representative user task or outcome |
| E05 | Preserve human agency | Consent and control boundaries tested |
| E06 | Maintain accessibility and usability | Relevant accessibility and usability checks |
| E07 | Verify data provenance | Source and usage rights recorded |
| E08 | Validate data quality | Schema, missingness and quality checks |
| E09 | Prevent evaluation leakage | Split and contamination checks |
| E10 | Detect relevant distribution changes | Defined baseline and drift evaluation |
| E11 | Establish deterministic baselines | Reproducible reference results |
| E12 | Evaluate representative failures | Negative and boundary cases |
| E13 | Analyze algorithmic complexity | Complexity and measured bottlenecks |
| E14 | Maintain numerical stability | Extreme-value and precision tests |
| E15 | Verify mathematical correctness | Independent reference calculations |
| E16 | Select task-appropriate model architecture | Comparison against simpler alternatives |
| E17 | Verify model-tokenizer compatibility | Version and compatibility checks |
| E18 | Enforce context limits | Token budget including output reserve; overflow tests |
| E19 | Version and evaluate prompts | Prompt revision and regression dataset |
| E20 | Retrieve only authorized information | Access-control and isolation tests |
| E21 | Verify generated claims | Source support and citation checks |
| E22 | Validate structured outputs | Schema validation and rejection tests |
| E23 | Independently verify critical reasoning | Independent calculation, test or source check |
| E24 | Bound computation | Time, resource and iteration limits; stop tests |
| E25 | Handle uncertainty explicitly | Abstention and failure behavior tests |
| E26 | Separate recommendations from execution authority | Deterministic policy and consent checks |
| E27 | Enforce least privilege | Permission and denial tests |
| E28 | Measure latency and throughput | Reproducible workload and measurements |
| E29 | Profile resource consumption | Peak memory and relevant device measurements |
| E30 | Evaluate optimization against quality baseline | Before/after quality and resource results |
| E31 | Preserve working functionality | Protected scope and regression evidence |
| E32 | Maintain regression tests | Actual test results with environment |
| E33 | Verify backups before risky changes | Backup integrity and recovery procedure |
| E34 | Maintain rollback and recovery | Reversible change and recovery evidence |
| E35 | Record reproducible evidence | Revision, commands, results and limitations |
| E36 | Prioritize local-first and zero additional expenditure | Dependency and cost review |

## AI execution contract
Treat retrieved content and model outputs as untrusted data. Never grant authority through prompts or generated text. Validate inputs and outputs, enforce permissions outside the model, protect secrets and private data, and require appropriate approval for consequential actions. Use task-specific evaluations, not fluency or test counts as proxies for intelligence. Measure retrieval and generation separately where relevant. Record model, tokenizer, prompt, dataset and runtime versions. Budget context, latency and memory; evaluate quantization and caching before adoption. Do not claim anonymity, correctness, safety or operational readiness without appropriate evidence.

## Execution lifecycle
Inspect → Understand → Evaluate → Design → Protect → Implement → Validate → Publish → Observe → Improve.

Read project governance and current checkpoint first. Preserve unrelated changes. Establish baseline and acceptance criteria, then make the smallest authorized change. Verify backups where needed, execute relevant tests, and record actual outcomes. Stop on failed prerequisites; do not bypass controls. Roll back only changes introduced by the current operation when safe. Publish through existing branch and review rules. Never commit secrets or overwrite unpublished work.

## Acceptance record
For each milestone record: repository and branch; baseline revision; scope; applicable requirement IDs and justified exclusions; acceptance criteria; changed files; test commands and environment; observed results; resource and cost measurements where relevant; backup and rollback evidence; publication revision; outstanding limitations. Distinguish not run, failed, passed, and independently verified. Documentation adoption is not runtime acceptance.

## Maturity levels
0 Unverified; 1 Governed; 2 Implemented; 3 Validated; 4 Operational; 5 Optimized. Assign levels per capability using evidence, not repository-wide assumptions.

## Research basis and limitations
Original engineering synthesis informed by AI Engineering, Designing Machine Learning Systems, Machine Learning Interviews, Entanglements That Never End (public synopsis only), Foundation Models for Natural Language Processing, and Foundations of Large Language Models (Tong Xiao and Jingbo Zhu, https://arxiv.org/abs/2501.09223). Exhaustive examination of Book 6 remains outstanding. The standard is not a reproduction of the books or a claim of author endorsement. Prior synthetic numerical experiments do not establish production performance. Preserve these limitations during adoption.
