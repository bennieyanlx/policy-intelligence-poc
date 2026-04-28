"""Core data structures for the PoC pipeline.

All models are defined with Pydantic for validation and serialization.
Fields are intentionally broad — detailed constraints deferred to later phases.
"""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel


class PolicyDocument(BaseModel):
    """A policy document ingested for analysis."""

    policy_id: str
    title: str
    text: str
    effective_date: str = ""
    target_industries: list[str] = []


class PolicyScore(BaseModel):
    """Structured parse and intensity score for a policy document."""

    policy_id: str
    tone_score: float = 0.0
    tool_score: float = 0.0
    breadth_score: float = 0.0
    raw_score: float = 0.0
    normalized_score: float = 0.0
    matched_tools: list[str] = []
    matched_industries: list[str] = []


class MacroPredictionResult(BaseModel):
    """Predicted macro indicators and loan growth targets."""

    policy_score: float = 0.0
    predicted_credit_growth: float = 0.0
    predicted_npl_rate: float = 0.0
    incremental_loan_amount: float = 0.0
    suggested_growth_target_low: float = 0.0
    suggested_growth_target_high: float = 0.0


class CustomerProfile(BaseModel):
    """A bank customer (or prospect) master record."""

    customer_id: str
    customer_name: str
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
    customer_features: list[CustomerFeature] = []
    credit_strategies: list[CreditStrategy] = []
    summary: dict = {}
