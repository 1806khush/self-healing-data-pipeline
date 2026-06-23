# Self-Healing Data Pipeline Agent

> A 5-agent LangGraph system that autonomously detects, diagnoses, and repairs data quality issues in a live streaming pipeline — with a real-time quality dashboard, full audit trail, and zero human babysitting.

---

## Project Stats

| Metric | Value |
|--------|-------|
| Source modules | 31 |
| Lines of code | ~9,400 |
| Test functions | 1,048 |
| Test files | 25 |
| Jupyter notebooks | 28 (Days 1–28) |
| Fault scenarios | 8 |
| Stress-test batches | 50 |

---

## The Problem

Data pipelines break silently. Columns go missing, numbers arrive as strings, values drift out of range, and upstream schemas change without warning. The standard fix is a paged engineer patching things by hand at 3 a.m. This is slow, expensive, and doesn't scale.

## What "Self-Healing" Means Here

The system watches each incoming data batch, spots problems, reasons about root cause, applies the appropriate repair, and writes a plain-English audit entry — all automatically. A human-approval gate holds back low-confidence fixes before they're applied.

**What it does NOT do:** hallucinate repairs. The LLM reasons and explains; deterministic, rule-based code does the actual fixing. Safety-first by design.

---

## Architecture — 5 Agents, LangGraph StateGraph

```
Incoming batch
      │
      ▼
 ┌──────────────┐
 │ Orchestrator │  ← coordinates the team; loops until convergence
 └──────┬───────┘
        │  routes to ↓
        ▼
 ┌──────────────┐   structured issue report
 │   Monitor    │ ──────────────────────────────────────┐
 └──────────────┘                                       │
   5 detectors:                                         ▼
   null · type · outlier · schema · duplicate   ┌───────────────┐
                                                │   Diagnoser   │  root cause + repair plan
                                                └───────┬───────┘
                                          ┌─────────────▼────────────┐
                                          │          Fixer           │  deterministic repair
                                          │  (< 0.85 conf → queue)  │
                                          └─────────────┬────────────┘
                                                        │
                                                ┌───────▼───────┐
                                                │   Reporter    │  plain-English audit entry
                                                └───────────────┘
```

The orchestrator loops the `monitor → diagnoser → fixer → reporter` chain until either:
- all applied fixes = 0 (fully converged), or
- MAX_PASSES = 10 reached

| Agent | File | Responsibility |
|-------|------|----------------|
| Monitor | `src/agents/monitor_agent.py` | Runs 5 detectors; returns a unified issue report |
| Diagnoser | `src/agents/diagnoser_agent.py` | Maps issues → repair strategies with confidence scores |
| Fixer | `src/agents/fixer_agent.py` | Applies deterministic repairs; holds low-confidence fixes |
| Reporter | `src/agents/reporter_agent.py` | Writes plain-English audit entries |
| Orchestrator | `src/agents/orchestrator_agent.py` | Routes work; handles convergence logic |

---

## Key Features

- **5-detector monitor** — null, type, outlier, schema drift, duplicate detection
- **Confidence-gated fixer** — multi-factor scoring (reversibility, severity, affected %, detector reliability); fixes below 0.85 go to a human-approval queue
- **Iterative healing** — multiple passes per batch until all issues resolved or cap reached
- **8 fault scenarios** — clean, nulls, outliers, mixed, heavy_nulls, type_errors, schema_drift, worst_case
- **Scripted stream simulation** — `ControlledStreamSimulator` replays a custom fault schedule
- **Stress testing** — 50-batch runs with memory tracking, crash capture, and JSONL audit verification
- **Live quality dashboard** — 4-panel matplotlib figure refreshing after every batch

---

## Benchmark Results (Day 26 Stress Test)

50-batch run across all 8 fault scenarios, varied batch sizes (50–500 rows):

| Metric | Result |
|--------|--------|
| Batches completed | 50 / 50 |
| Pipeline errors | 0 |
| Audit records written | 94 (50 runs + 22 diagnoses + 22 repairs) |
| Audit schema valid | ✅ |
| All tests passing | 62 / 62 |

---

## Fault Scenarios

| Scenario | What's injected |
|----------|----------------|
| `clean` | No faults — baseline |
| `nulls` | 10% nulls in `fare_amount` |
| `outliers` | 8% of `trip_distance` set to 999.0 |
| `mixed` | Nulls + outliers together |
| `heavy_nulls` | 20% nulls in `fare_amount`, 15% in `tip_amount` |
| `type_errors` | 12% of `trip_distance` corrupted to currency strings |
| `schema_drift` | `fare_amount` renamed to `fare_amt` |
| `worst_case` | Nulls + outliers + schema drift combined |

---

## Project Structure

```
Data-project/
├── notebooks/              # 28 day-by-day Jupyter notebooks (Days 1–28)
├── src/
│   ├── agents/             # 5-agent LangGraph pipeline
│   │   ├── monitor_agent.py
│   │   ├── diagnoser_agent.py
│   │   ├── fixer_agent.py
│   │   ├── reporter_agent.py
│   │   ├── orchestrator_agent.py
│   │   ├── confidence_scorer.py
│   │   ├── graph_state.py
│   │   └── reporter_llm.py   # Ollama-backed LLM reporter
│   ├── detection/          # 5 detectors + monitor coordinator
│   │   ├── null_detector.py
│   │   ├── type_detector.py
│   │   ├── outlier_detector.py
│   │   ├── schema_detector.py
│   │   ├── duplicate_detector.py
│   │   ├── monitor.py
│   │   └── rules.py
│   ├── repair/
│   │   └── fixer.py        # 10 repair strategies
│   ├── simulation/
│   │   ├── batch_simulator.py       # Named fault profiles
│   │   ├── stream_simulator.py      # Random-fault stream
│   │   └── controlled_stream.py     # Scripted fault schedule (Day 25)
│   ├── stress/
│   │   ├── stress_tester.py         # 50-batch stress runner (Day 26)
│   │   └── audit_verifier.py        # JSONL audit verification (Day 26)
│   ├── dashboard/
│   │   ├── health_dashboard.py      # Post-hoc 4-panel dashboard (Day 14)
│   │   └── stream_dashboard.py      # Live-updating dashboard (Day 27)
│   ├── evaluation/
│   │   ├── evaluator.py
│   │   └── agent_evaluator.py
│   ├── utils/
│   │   ├── audit_logger.py
│   │   └── injector.py
│   └── pipeline.py                  # Rule-based pipeline (Week 1/2)
├── tests/                  # 25 test files, 1,048 tests
├── data/
│   ├── raw/                # NYC Yellow Taxi 2024 dataset
│   ├── broken/             # Corrupted test batches
│   └── outputs/            # Dashboard PNGs, healed batches
├── logs/                   # JSONL audit trail
├── config/
│   ├── baseline_profile.json
│   ├── ge_suite.json
│   └── injection_manifests.json
└── requirements.txt
```

---

## Notebook Index

| Day | Notebook | Theme |
|-----|----------|-------|
| 1 | `day01_setup_and_problem_statement` | Project setup, problem framing |
| 2 | `day02_dataset_eda_and_baseline` | EDA on NYC taxi data, baseline profile |
| 3 | `day03_validation_rules` | Great Expectations rules |
| 4 | `day04_bug_injection` | `BugInjector` — scripted fault injection |
| 5 | `day05_detection_logic_part1` | Null & type detectors |
| 6 | `day06_detection_logic_part2` | Outlier, schema, duplicate detectors |
| 7 | `day07_diagnoser_agent` | Rule-based diagnoser |
| 8 | `day08_week1_integration` | Week 1 end-to-end integration |
| 9 | `day09_strengthen_detection` | Edge-case hardening |
| 10 | `day10_confidence_safety` | Confidence scorer + approval gate |
| 11 | `day11_audit_log` | JSONL audit logger |
| 12 | `day12_evaluation` | Evaluation framework |
| 13 | `day13_iterative_pipeline` | Multi-pass iterative pipeline |
| 14 | `day14_health_dashboard` | Post-hoc 4-panel quality dashboard |
| 15 | `day15_week2_integration` | Week 2 end-to-end integration |
| 16 | `day16_agent_framework` | LangGraph StateGraph setup |
| 17 | `day17_monitor_agent` | Monitor agent |
| 18 | `day18_diagnoser_agent` | Diagnoser agent |
| 19 | `day19_fixer_agent` | Fixer agent |
| 20 | `day20_reporter_agent` | Reporter agent |
| 21 | `day21_orchestrator_agent` | Orchestrator + convergence logic |
| 22 | `day22_llm_reporter` | Ollama LLM reporter (llama3.2) |
| 23 | `day23_week3_integration` | Week 3 end-to-end integration |
| 24 | `day24_stream_simulation` | `StreamSimulator` — live stream demo |
| 25 | `day25_live_failures` | `ControlledStreamSimulator` — scripted faults |
| 26 | `day26_stress_test` | 50-batch stress test + audit verification |
| 27 | `day27_live_dashboard` | Live-updating `StreamDashboard` |
| 28 | `day28_cleanup_docs` | Project health check + documentation |

---

## Quick Start

```bash
# 1. Clone
git clone <repo-url>
cd Data-project

# 2. Create virtual environment
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Mac/Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Launch Jupyter (Python 3.11)
py -3.11 -m notebook

# 5. Run the full test suite
py -3.11 -m pytest tests/ -q
```

### Run the live dashboard demo

```python
# notebooks/day27_live_dashboard.ipynb
from src.simulation.controlled_stream import ControlledStreamSimulator
from src.dashboard.stream_dashboard   import StreamDashboard

sim     = ControlledStreamSimulator(clean_df, profile, schedule, rng_seed=27)
dash    = StreamDashboard(sim)
results = dash.run_live(batch_size=200)   # figure refreshes after each batch
fig     = dash.render_final(results)      # static summary
report  = StreamDashboard.summary(results)
```

### Run the stress test

```python
# notebooks/day26_stress_test.ipynb
from src.stress.stress_tester  import StressTester
from src.stress.audit_verifier import AuditVerifier

tester = StressTester(clean_df, profile, n_batches=50)
tester.run()
AuditVerifier('logs/').verify()
```

---

## Tech Stack

| Tool | Purpose |
|------|---------|
| Python 3.11 | Core language |
| pandas + NumPy | Data handling, detection, repair |
| LangGraph | Multi-agent orchestration and state graph |
| Ollama (llama3.2) | Local LLM backend — private, no API cost |
| Great Expectations | Schema and range validation rules |
| Matplotlib | Quality dashboard and visualisation |
| pytest | 1,048 tests across 25 files |
| tracemalloc | Memory tracking during stress tests (stdlib) |

---

## Design Decisions

**LLM reasons; deterministic code acts.** The LLM (Ollama) provides root-cause explanations and repair recommendations. The actual data mutation is handled by rule-based, unit-tested Python. This eliminates hallucinated repairs while keeping the system explainable.

**Confidence gate.** Fixes below 0.85 confidence (scored across reversibility, severity, % affected, and detector reliability) are held for human approval rather than applied automatically.

**Iterative convergence.** Each batch gets up to 10 passes through the agent loop. The orchestrator stops when `applied_fixes == 0` — meaning the data is clean. This handles cascading faults where one repair unmasks another issue.

**Audit trail.** Every batch, every diagnosis, every repair is written to a JSONL log. The `AuditVerifier` validates the log schema and completeness — so the system can prove what it did.

---

## Roadmap (Days 29–31)

- **Day 29** — Interview story & project write-up
- **Day 30** — Record demo video
- **Day 31** — Final review, GitHub push, resume/portfolio update
