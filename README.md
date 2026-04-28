# policy-intelligence-poc

Policy Intelligence Analysis & Bank Credit Strategy Generation — Proof of Concept.

## Purpose

Validate the end-to-end feasibility of:
- Ingesting policy text (regulatory, fiscal, industrial)
- Parsing policy into structured rules and scoring policy intensity
- Predicting industry credit growth and risk changes based on policy signals
- Identifying supply-chain anchor enterprises and existing bank customers via graph modeling
- Segmenting customers by policy impact (strong positive, neutral, no adjustment)
- Generating differentiated credit strategies per segment
- Producing a summary PoC report

## PoC Pipeline

```
policy text input
  → policy scoring
    → macro prediction
      → graph analysis
        → customer feature engineering
          → customer segmentation
            → strategy generation
              → result reporting
```

## Module Overview

| Module | Path | Responsibility |
|--------|------|----------------|
| `cli.py` | `src/policy_poc/cli.py` | Typer CLI entry point (`analyze` command placeholder) |
| `config.py` | `src/policy_poc/config.py` | Load and validate YAML configuration files |
| `schemas.py` | `src/policy_poc/schemas.py` | Data class / Pydantic model definitions (stub) |
| `io.py` | `src/policy_poc/io.py` | Read/write utilities for data files (stub) |
| `pipeline.py` | `src/policy_poc/pipeline.py` | Main orchestrator `run_policy_analysis_poc()` |
| `policy_scoring.py` | `src/policy_poc/policy_scoring.py` | Policy text → structured rules + intensity scores |
| `macro_model.py` | `src/policy_poc/macro_model.py` | Policy score → industry credit growth / risk forecast |
| `graph_model.py` | `src/policy_poc/graph_model.py` | Supply chain graph + anchor enterprise identification |
| `customer_segmentation.py` | `src/policy_poc/customer_segmentation.py` | Customer feature engineering + segmentation |
| `strategy_engine.py` | `src/policy_poc/strategy_engine.py` | Segment → credit strategy rules |
| `report.py` | `src/policy_poc/report.py` | PoC result aggregation and report generation |

## Current Status

**Scaffold only.** All modules contain TODOs, `raise NotImplementedError`, or empty stubs.
No business logic, algorithms, models, or data connectors are implemented.

## Suggested Development Order

1. **Schemas & I/O** — Define data contracts (`schemas.py`) and file read/write helpers (`io.py`)
2. **Config** — Wire up `config.py` to load `configs/settings.yaml` and `configs/rules.yaml`
3. **CLI** — Implement `cli.py` so `analyze` parses args and invokes the pipeline
4. **Pipeline** — Stitch module calls together in `pipeline.py`
5. **Policy Scoring** — Implement rule-based policy parsing and scoring
6. **Macro Model** — Build lightweight macro projection (heuristic or simple regression)
7. **Graph Model** — Build supply chain graph and anchor detection
8. **Customer Segmentation** — Feature engineering + rule-based segmentation
9. **Strategy Engine** — Map segments to credit strategy templates
10. **Report** — Generate output report in desired format
11. **Tests** — Expand test coverage after each module is implemented
