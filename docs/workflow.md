# PoC Workflow

End-to-end pipeline skeleton (no implementation yet).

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

## Step Descriptions

1. **Policy Text Input** — Read raw policy documents (regulatory notices, fiscal guidelines, industrial plans) from `data/raw/`.

2. **Policy Scoring** — Parse policy text into structured rules; compute policy intensity scores by domain and industry.

3. **Macro Prediction** — Map policy scores to projected changes in industry credit growth rates and risk indicators.

4. **Graph Analysis** — Build a supply-chain relationship graph; identify anchor enterprises (链主) and match against existing bank customer portfolios.

5. **Customer Feature Engineering** — Construct feature vectors for each customer combining policy exposure, graph position, financial profile, and risk metrics.

6. **Customer Segmentation** — Assign each customer to a segment: strong positive impact (强利好), neutral (中性), no adjustment (暂不调整), or watchlist.

7. **Strategy Generation** — Generate differentiated credit strategies per segment (limit adjustments, pricing, tenor, covenants).

8. **Result Reporting** — Aggregate all outputs into a structured PoC report (JSON, Excel, or Markdown).
