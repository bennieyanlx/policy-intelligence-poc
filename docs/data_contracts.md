# Data Contracts (Future)

Objects needed for the PoC pipeline. Field-level design deferred to implementation phase.

| # | Object | Description |
|---|--------|-------------|
| 1 | `PolicyDocument` | Raw or preprocessed policy text with metadata (source, date, type) |
| 2 | `PolicyScore` | Structured parse result: extracted rules, intensity scores per domain/industry |
| 3 | `MacroPredictionResult` | Predicted credit growth delta and risk change per industry |
| 4 | `CustomerProfile` | Bank customer master data (industry, size, financials, existing exposure) |
| 5 | `LoanProfile` | Existing loan facility details for a customer (amount, tenor, rate, status) |
| 6 | `SupplyChainEdge` | Directed edge in the supply-chain graph (upstream/downstream, relationship type) |
| 7 | `CustomerFeature` | Engineered feature vector combining policy exposure, graph position, and risk |
| 8 | `CustomerSegment` | Assigned segment label with confidence and rationale |
| 9 | `CreditStrategy` | Strategy output: limit adjustment, pricing, tenor, covenants, approval notes |
| 10 | `PocReport` | Aggregated output: summary stats, segment breakdowns, strategy counts |
