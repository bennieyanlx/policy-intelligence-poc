"""Core data structures for the PoC pipeline.

All models are defined with Pydantic for validation and serialization.
Fields are intentionally broad — detailed constraints deferred to later phases.

Industry fields use Chinese text labels (e.g. 制造业, 新型工业化) throughout.
``industry_code`` is kept only as a deprecated alias on CustomerProfile for
backward compatibility with old synthetic-data pipeline code.
"""

from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, Field


class PolicyDocument(BaseModel):
    """A policy document ingested for analysis.

    ``industry`` stores the human-readable industry tags curated in the screening
    workbook's ``政策方向`` column, for example ``["制造业", "新型工业化"]``.
    ``target_industries`` is a deprecated alias kept for legacy compatibility;
    new code should use ``industry`` directly.
    """

    policy_id: str
    title: str
    text: str
    effective_date: str = ""
    industry: list[str] = Field(default_factory=list)
    target_industries: list[str] = Field(default_factory=list)
    source_url: str = ""
    source_file: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class PolicyScore(BaseModel):
    """Structured parse and intensity score for a policy document."""

    policy_id: str
    tone_score: float = 0.0
    tool_score: float = 0.0
    breadth_score: float = 0.0
    raw_score: float = 0.0
    normalized_score: float = 0.0
    matched_tools: list[str] = Field(default_factory=list)
    matched_industries: list[str] = Field(default_factory=list)
    matched_tone_signals: list[dict] = Field(default_factory=list)
    matched_tool_details: list[dict] = Field(default_factory=list)
    matched_industry_details: list[dict] = Field(default_factory=list)
    evidence_summary: dict = Field(default_factory=dict)


class MacroPredictionResult(BaseModel):
    """Predicted macro indicators and loan growth targets.

    All industry fields use Chinese labels (e.g. 制造业, 新型工业化).
    """

    policy_score: float = 0.0
    predicted_credit_growth: float = 0.0
    predicted_npl_rate: float = 0.0
    incremental_loan_amount: float = 0.0
    suggested_growth_target_low: float = 0.0
    suggested_growth_target_high: float = 0.0
    target_industries_used: list[str] = Field(default_factory=list)
    unknown_industries: list[str] = Field(default_factory=list)
    industry_forecasts: list[dict] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class CustomerProfile(BaseModel):
    """A bank customer (or prospect) master record.

    ``industry`` is the preferred field (Chinese label).
    ``industry_code`` is a deprecated alias kept for legacy compatibility.
    """

    customer_id: str
    customer_name: str
    industry: str = ""
    industry_code: str = ""
    is_existing_customer: bool = False
    is_specialized_enterprise: bool = False
    park_name: str = ""


class LoanProfile(BaseModel):
    """An existing loan facility for a customer."""

    customer_id: str
    loan_balance: float = 0.0
    interest_rate: float = 0.0
    credit_limit: float = 0.0


class SupplyChainEdge(BaseModel):
    """A directed (or undirected) edge in the supply-chain graph."""

    source_customer_id: str
    target_customer_id: str
    relation_type: str = "supplier"  # supplier | client | partner


class CustomerFeature(BaseModel):
    """Engineered feature vector for one customer."""

    customer_id: str
    customer_name: str
    policy_match_score: float = 0.0
    is_core: bool = False
    financial_improvement_est: float = 0.0
    segment: str = ""


class CreditStrategy(BaseModel):
    """Generated credit strategy for one customer."""

    customer_id: str
    customer_name: str
    segment: str = ""
    rate_cut_bp: float = 0.0
    credit_limit_increase_pct: float = 0.0
    credit_limit_increase_amount: float = 0.0
    action: str = ""
    reason: str = ""


class PocReport(BaseModel):
    """Aggregated PoC output report."""

    policy_score: Optional[PolicyScore] = None
    macro_prediction: Optional[MacroPredictionResult] = None
    customer_features: list[CustomerFeature] = Field(default_factory=list)
    credit_strategies: list[CreditStrategy] = Field(default_factory=list)
    summary: dict = Field(default_factory=dict)
