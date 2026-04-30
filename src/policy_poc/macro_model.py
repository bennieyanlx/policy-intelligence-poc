"""宏观预测模块 — 基于面板数据的线性回归模型。

PoC 简化方案：
- 使用 sklearn LinearRegression 近似模拟面板回归
- 行业差异通过 industry（中文行业标签）one-hot 编码捕获（近似行业固定效应）
- 分别训练 credit_growth 和 npl_rate 两个独立模型
- 可选 period one-hot 捕捉时间效应

特征：policy_intensity, pmi, industry (one-hot), 可选 period (one-hot)
目标：credit_growth（行业信贷增速）, npl_rate（不良率）
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

from policy_poc.schemas import MacroPredictionResult


class MacroModel:
    """Train two linear models: credit_growth and npl_rate on panel data.

    Uses Chinese industry labels (e.g. 制造业, 新型工业化) for one-hot encoding.
    No C-class industry code mapping is performed.
    """

    def __init__(self, use_period_effects: bool = False):
        self.credit_model: LinearRegression | None = None
        self.npl_model: LinearRegression | None = None
        self.industry_dummies_: list[str] = []
        self.period_dummies_: list[str] = []
        self.feature_columns_: list[str] = []
        self.known_industries_: list[str] = []
        self.use_period_effects = use_period_effects
        self._fit_metadata: dict[str, Any] = {}

    def fit(self, panel_df: pd.DataFrame) -> "MacroModel":
        """Fit credit_growth and npl_rate models on panel data.

        Required columns: period, industry, policy_intensity, pmi, credit_growth, npl_rate

        Features: policy_intensity + pmi + industry one-hot (+ period one-hot if enabled).
        Targets: credit_growth, npl_rate.
        """
        required = {"period", "industry", "policy_intensity", "pmi", "credit_growth", "npl_rate"}
        missing = required - set(panel_df.columns)
        if missing:
            raise ValueError(f"panel_df 缺少必要字段：{sorted(missing)}")

        df = panel_df.copy()
        df = df.dropna(subset=list(required)).reset_index(drop=True)
        if df.empty:
            raise ValueError("panel_df 清洗后为空，无法训练宏观模型。")

        # Industry one-hot
        dummies = pd.get_dummies(df["industry"].astype(str).str.strip(), prefix="ind")
        self.industry_dummies_ = list(dummies.columns)
        self.known_industries_ = [col.removeprefix("ind_") for col in self.industry_dummies_]

        feature_blocks = [
            df[["policy_intensity", "pmi"]].reset_index(drop=True),
            dummies.reset_index(drop=True),
        ]

        # Period one-hot (optional)
        if self.use_period_effects:
            period_dummies = pd.get_dummies(df["period"].astype(str).str.strip(), prefix="pd")
            self.period_dummies_ = list(period_dummies.columns)
            feature_blocks.append(period_dummies.reset_index(drop=True))
        else:
            period_dummies = pd.DataFrame()
            self.period_dummies_ = []

        X = pd.concat(feature_blocks, axis=1)
        self.feature_columns_ = list(X.columns)

        y_cg = df["credit_growth"]
        y_nr = df["npl_rate"]

        self.credit_model = LinearRegression()
        self.credit_model.fit(X, y_cg)

        self.npl_model = LinearRegression()
        self.npl_model.fit(X, y_nr)

        # Compute fit metadata
        credit_pred = self.credit_model.predict(X)
        npl_pred = self.npl_model.predict(X)
        credit_r2 = float(r2_score(y_cg, credit_pred))
        npl_r2 = float(r2_score(y_nr, npl_pred))

        credit_coefs: dict[str, float] = {}
        npl_coefs: dict[str, float] = {}
        for i, col in enumerate(self.feature_columns_):
            credit_coefs[col] = round(float(self.credit_model.coef_[i]), 8)
            npl_coefs[col] = round(float(self.npl_model.coef_[i]), 8)

        self._fit_metadata = {
            "n_samples": int(len(df)),
            "n_industries": int(len(self.known_industries_)),
            "n_periods": int(df["period"].nunique()) if self.use_period_effects else 0,
            "use_period_effects": self.use_period_effects,
            "features": list(self.feature_columns_),
            "known_industries": list(self.known_industries_),
            "credit_r2": round(credit_r2, 6),
            "npl_r2": round(npl_r2, 6),
            "credit_model_intercept": round(float(self.credit_model.intercept_), 8),
            "npl_model_intercept": round(float(self.npl_model.intercept_), 8),
            "credit_model_coefficients": credit_coefs,
            "npl_model_coefficients": npl_coefs,
            "target_means": {
                "credit_growth": round(float(y_cg.mean()), 6),
                "npl_rate": round(float(y_nr.mean()), 6),
            },
            "data_note": (
                "credit_growth and npl_rate are simulated by industry baseline "
                "plus policy effect; not real observed outcomes."
            ),
        }

        return self

    def predict(
        self,
        policy_score: float,
        target_industries: list[str],
        current_pmi: float,
        current_loan_balance: float,
        current_npl_rate: float,
        rules: dict[str, Any],
    ) -> MacroPredictionResult:
        """Predict macro indicators for target Chinese industry labels.

        Args:
            policy_score: Normalized policy score (0-10).
            target_industries: Chinese industry labels, e.g. ["制造业", "新型工业化"].
            current_pmi: Current PMI value.
            current_loan_balance: Total loan balance (万元).
            current_npl_rate: Current NPL rate (decimal).
            rules: Full rules.yaml dict.

        Returns:
            MacroPredictionResult with predictions and warnings.

        Raises:
            RuntimeError: If model not fitted.
            ValueError: If target_industries is empty.
        """
        if self.credit_model is None or self.npl_model is None:
            raise RuntimeError("MacroModel not fitted. Call .fit() first.")

        if not target_industries or len(target_industries) == 0:
            raise ValueError("target_industries 不能为空，请提供至少一个中文行业标签（如 制造业、新型工业化）。")

        macro_rules = rules.get("macro_prediction", {})
        warnings: list[str] = []

        clean_targets = _dedupe([str(ind).strip() for ind in target_industries if str(ind).strip()])
        if not clean_targets:
            raise ValueError("target_industries 清洗后为空。")

        known = set(self.known_industries_)
        usable_targets = [ind for ind in clean_targets if ind in known]
        unknown_targets = [ind for ind in clean_targets if ind and ind not in known]

        if unknown_targets:
            warnings.append(
                f"以下行业未在宏观模型训练集中出现，已从本次预测中剔除：{unknown_targets}。"
                f"已知行业：{sorted(known)}"
            )

        if not usable_targets:
            fallback = macro_rules.get("fallback_industries") or self.known_industries_
            usable_targets = [ind for ind in fallback if ind in known]
            if usable_targets:
                warnings.append(
                    f"没有可用目标行业，宏觇预测改用配置 fallback_industries：{usable_targets}"
                )
            else:
                raise ValueError(
                    f"没有可用于宏观预测的行业。target_industries={clean_targets}, "
                    f"known={sorted(known)}"
                )

        credit_forecasts: list[float] = []
        npl_forecasts: list[float] = []
        industry_forecasts: list[dict[str, Any]] = []

        for ind in usable_targets:
            row = self._build_prediction_row(
                policy_intensity=policy_score,
                pmi=current_pmi,
                industry=ind,
            )

            cg = float(self.credit_model.predict(row)[0])
            nr = float(self.npl_model.predict(row)[0])

            credit_forecasts.append(cg)
            npl_forecasts.append(nr)
            industry_forecasts.append(
                {
                    "industry": ind,
                    "predicted_credit_growth_raw": round(cg, 6),
                    "predicted_npl_rate_raw": round(nr, 6),
                }
            )

        avg_credit_growth = float(np.mean(credit_forecasts))
        avg_npl_rate = float(np.mean(npl_forecasts))

        avg_credit_growth = max(
            float(macro_rules.get("min_credit_growth", 0)),
            min(float(macro_rules.get("max_credit_growth", 0.25)), avg_credit_growth),
        )
        avg_npl_rate = max(
            float(macro_rules.get("min_npl_rate", 0.0005)),
            min(float(macro_rules.get("max_npl_rate", 0.05)), avg_npl_rate),
        )

        incremental_loan = current_loan_balance * avg_credit_growth

        return MacroPredictionResult(
            policy_score=policy_score,
            predicted_credit_growth=round(avg_credit_growth, 6),
            predicted_npl_rate=round(avg_npl_rate, 6),
            incremental_loan_amount=round(incremental_loan, 1),
            suggested_growth_target_low=round(incremental_loan * 1.5, 1),
            suggested_growth_target_high=round(incremental_loan * 2.5, 1),
            target_industries_used=usable_targets,
            unknown_industries=unknown_targets,
            industry_forecasts=industry_forecasts,
            warnings=warnings,
        )

    @property
    def fit_summary(self) -> dict[str, Any]:
        """Return model fit metadata. Call after fit()."""
        if not self._fit_metadata:
            raise RuntimeError("MacroModel not fitted yet. Call .fit() first.")
        return dict(self._fit_metadata)

    def _build_prediction_row(
        self,
        policy_intensity: float,
        pmi: float,
        industry: str,
        period: str = "",
    ) -> pd.DataFrame:
        """Build a single-row DataFrame matching the training feature columns."""
        row_data: dict[str, float] = {"policy_intensity": policy_intensity, "pmi": pmi}

        for col in self.industry_dummies_:
            row_data[col] = 1.0 if col == f"ind_{industry}" else 0.0

        for col in self.period_dummies_:
            row_data[col] = 1.0 if col == f"pd_{period}" else 0.0

        return pd.DataFrame([row_data])[self.feature_columns_]


def _dedupe(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item not in seen:
            out.append(item)
            seen.add(item)
    return out
