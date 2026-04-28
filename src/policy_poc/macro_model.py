"""宏观预测模块 — 基于历史面板数据的线性回归模型。

PoC 简化方案：
- 使用 sklearn LinearRegression 近似模拟面板回归
- 行业差异通过 industry_code one-hot 编码捕获（近似行业固定效应）
- 分别训练 credit_growth 和 npl_rate 两个独立模型

特征：policy_intensity（政策力度）, pmi（采购经理指数）, industry_code（one-hot）
目标：credit_growth（行业信贷增速）, npl_rate（不良率）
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
        current_npl_rate: float,  # 保留参数，当前裁剪逻辑使用 config 中的 min/max 边界
        rules: dict[str, Any],
    ) -> MacroPredictionResult:
        """对目标行业进行宏观指标预测。

        预测流程：
        1. 对每个目标行业用线性模型预测 credit_growth 和 npl_rate
        2. 取目标行业均值
        3. 按 config 中的 min/max 裁剪边界
        4. 计算增量信贷规模 = 存量贷款余额 × 预测信贷增速
        5. 建议增长目标 = 增量 × 1.5（保守）/ 增量 × 2.5（积极）

        Args:
            policy_score: 归一化政策分数 [0, 10]，作为 policy_intensity 输入模型
            target_industries: 政策目标行业代码列表
            current_pmi: 当前 PMI 读数
            current_loan_balance: 存量贷款总余额（万元），用于缩放增量规模
            current_npl_rate: 当前不良率（当前仅配置边界裁剪，后续版本可用作基线）
            rules: rules.yaml 中 macro_prediction 段

        Returns:
            MacroPredictionResult: 包含预测信贷增速、不良率、增量规模和增长目标
        """
        if self.credit_model is None or self.npl_model is None:
            raise RuntimeError("MacroModel not fitted. Call .fit() first.")

        macro_rules = rules["macro_prediction"]

        credit_forecasts: list[float] = []
        npl_forecasts: list[float] = []

        for ind in target_industries:
            # 用 policy_score 作为 policy_intensity 特征值，模拟新政策落地后的政策力度
            row = self._build_prediction_row(policy_intensity=policy_score, pmi=current_pmi, industry_code=ind)

            cg = float(self.credit_model.predict(row)[0])
            nr = float(self.npl_model.predict(row)[0])

            credit_forecasts.append(cg)
            npl_forecasts.append(nr)

        # 目标行业均值作为预测结果
        avg_credit_growth = np.mean(credit_forecasts)
        avg_npl_rate = np.mean(npl_forecasts)

        # 边界裁剪：确保预测值在合理范围内（由 config 定义）
        avg_credit_growth = max(macro_rules["min_credit_growth"], min(macro_rules["max_credit_growth"], avg_credit_growth))
        avg_npl_rate = max(macro_rules["min_npl_rate"], min(macro_rules["max_npl_rate"], avg_npl_rate))

        # 增量信贷规模 = 存量贷款总额 × 预测信贷增速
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
