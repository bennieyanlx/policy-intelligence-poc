"""CLI entry point — Typer commands for running the PoC pipeline."""

from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console

from policy_poc.pipeline import run_policy_analysis_poc

app = typer.Typer(name="policy-poc")
console = Console()


@app.command()
def analyze(
    config: str = typer.Option("configs/settings.yaml", "--config", "-c", help="Path to settings.yaml"),
    rules: str = typer.Option("configs/rules.yaml", "--rules", "-r", help="Path to rules.yaml"),
) -> None:
    """Run the full PoC pipeline with the given config and rules files."""
    result = run_policy_analysis_poc(config_path=config, rules_path=rules)

    # Print high-level summary to terminal
    s = result["summary"]
    cs = s["customer_summary"]
    mp = s["macro_prediction"]

    console.print("\n[bold green]=== PoC Pipeline Complete ===[/bold green]")
    console.print(f"  Policy Score      : {s['policy_score']['normalized_score']}/10")
    console.print(f"  Credit Growth     : {mp['predicted_credit_growth']}")
    console.print(f"  Predicted NPL     : {mp['predicted_npl_rate']}")
    console.print(f"  Strong Positive   : {cs['number_of_strong_positive']} customers")
    console.print(f"  Neutral           : {cs['number_of_neutral']} customers")
    console.print(f"  No Adjustment     : {cs['number_of_no_adjustment']} customers")
    console.print(f"  Total Limit Incr  : {cs['total_credit_limit_increase_amount_wan']}")

    output_dir = result["settings"]["paths"]["output_dir"]
    console.print(f"\n[bold]Output files:[/bold] {Path(output_dir).resolve()}/")
    console.print("  policy_score.json  macro_prediction.json  customer_features.csv")
    console.print("  credit_strategies.csv  summary.json  report.md")


@app.command()
def demo() -> None:
    """Quick demo using default configs (same as analyze with defaults)."""
    analyze(config="configs/settings.yaml", rules="configs/rules.yaml")


if __name__ == "__main__":
    app()
