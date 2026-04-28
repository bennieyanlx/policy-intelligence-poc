"""Customer segmentation module (stub).

Feature engineering and rule-based customer segmentation by policy impact.
"""


def build_customer_features(
    customer_profile: dict,
    policy_scores: dict,
    macro_predictions: dict,
    graph_position: dict,
) -> dict:
    """Build a feature vector for a customer combining multiple data sources."""
    # TODO: implement feature engineering logic
    raise NotImplementedError


def segment_customers(features: list, rules: dict) -> list:
    """Assign each customer to a segment based on feature thresholds.

    Segments:
        - 强利好 (strong positive)
        - 中性 (neutral)
        - 暂不调整 (no adjustment)
    """
    # TODO: implement threshold-based segmentation
    raise NotImplementedError
