"""CLI entry point for the PoC pipeline (Typer placeholder)."""

import typer

app = typer.Typer(name="policy-poc")


@app.command()
def analyze(
    policy_file: str = typer.Option(..., "--policy", "-p", help="Path to policy text file"),
    config_dir: str = typer.Option("configs", "--config-dir", "-c", help="Path to config directory"),
) -> None:
    """Run the full policy intelligence analysis PoC pipeline."""
    # TODO: invoke pipeline.run_policy_analysis_poc(policy_file, config_dir)
    raise NotImplementedError("analyze command is not implemented yet")


if __name__ == "__main__":
    app()
