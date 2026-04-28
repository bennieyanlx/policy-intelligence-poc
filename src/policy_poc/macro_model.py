"""Macro prediction — linear regression on synthetic panel data.

A simplified model: one-hot industry dummies + policy_intensity + pmi.
No true panel fixed-effects; industry heterogeneity captured via dummies.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from policy_poc.schemas import MacroPredictionResult


class MacroModel:
    """Train two linear models: credit_growth and npl_rate on panel data."""

    def __init__(self):
        self.credit_model: LinearRegression | None = None
        self.npl_model: LinearRegression | None = None
        self.industry_dummies_: list[str] = []
        self.feature_columns_: list[str] = []

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def fit(self, panel_df: pd.DataFrame) -> "MacroModel":
        """Fit credit_growth and npl_rate models.

        Features: policy_intensity, pmi, industry_code (one-hot).
        Targets: credit_growth, npl_rate.
        """
        df = panel_df.copy()
        dummies = pd.get_dummies(df["industry_code"], prefix="ind")
        self.industry_dummies_ = list(dummies.columns)

        X = pd.concat(
            [df[["policy_intensity", "pmi"]].reset_index(drop=True), dummies.reset_index(drop=True)],
            axis=1,
        )
        self.feature_columns_ = list(X.columns)

        self.credit_model = LinearRegression()
        self.credit_model.fit(X, df["credit_growth"])

        self.npl_model = LinearRegression()
        self.npl_model.fit(X, df["npl_rate"])

        return self

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    def predict(
        self,
        policy_score: float,
        target_industries: list[str],
        current_pmi: float,
        current_loan_balance: float,
        current_npl_rate: float,
        rules: dict[str, Any],
    ) -> MacroPredictionResult:
        """Predict macro indicators for target industries given a policy score.

        Args:
            policy_score: Normalized policy score [0, 10].
            target_industries: Industry codes to predict for (e.g. ['C341', 'C359', 'C374']).
            current_pmi: Current PMI reading.
            current_loan_balance: Aggregate loan balance for scaling.
            current_npl_rate: Current NPL rate (used as baseline for clip reference).
            rules: The macro_prediction section from rules.yaml.

        Returns:
            MacroPredictionResult with predicted credit growth, NPL rate, and loan targets.
        """
        if self.credit_model is None or self.npl_model is None:
            raise RuntimeError("MacroModel not fitted. Call .fit() first.")

        macro_rules = rules["macro_prediction"]

        credit_forecasts: list[float] = []
        npl_forecasts: list[float] = []

        for ind in target_industries:
            # Build feature row: policy_intensity uses the policy_score directly
            row = self._build_prediction_row(policy_intensity=policy_score, pmi=current_pmi, industry_code=ind)

            cg = float(self.credit_model.predict(row)[0])
            nr = float(self.npl_model.predict(row)[0])

            credit_forecasts.append(cg)
            npl_forecasts.append(nr)

        # Average across target industries
        avg_credit_growth = np.mean(credit_forecasts)
        avg_npl_rate = np.mean(npl_forecasts)

        # Clip to config boundaries
        avg_credit_growth = max(macro_rules["min_credit_growth"], min(macro_rules["max_credit_growth"], avg_credit_growth))
        avg_npl_rate = max(macro_rules["min_npl_rate"], min(macro_rules["max_npl_rate"], avg_npl_rate))

        # Derived targets
        incremental_loan = current_loan_balance * avg_credit_growth

        return MacroPredictionResult(
            policy_score=policy_score,
            predicted_credit_growth=round(avg_credit_growth, 6),
            predicted_npl_rate=round(avg_npl_rate, 6),
            incremental_loan_amount=round(incremental_loan, 1),
            suggested_growth_target_low=round(incremental_loan * 1.5, 1),
            suggested_growth_target_high=round(incremental_loan * 2.5, 1),
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _build_prediction_row(
        self, policy_intensity: float, pmi: float, industry_code: str
    ) -> pd.DataFrame:
        """Build a single-row DataFrame matching the training feature columns."""
        row_data: dict[str, float] = {"policy_intensity": policy_intensity, "pmi": pmi}
        for col in self.industry_dummies_:
            row_data[col] = 1.0 if col == f"ind_{industry_code}" else 0.0

        # Ensure column order matches training
        return pd.DataFrame([row_data])[self.feature_columns_]
