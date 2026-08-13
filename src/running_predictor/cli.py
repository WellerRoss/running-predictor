import logging

import typer
from garmin_running_data.storage import Storage as GarminStorage

from running_predictor.config import get_settings
from running_predictor.data.features import build_feature_matrix
from running_predictor.data.pipeline import build_training_examples
from running_predictor.evaluation.validation import evaluate
from running_predictor.models.baseline import LinearResidualQuantileModel
from running_predictor.models.quantile_regression import QuantileRegressionModel
from running_predictor.predict import DEFAULT_QUANTILES, predict_distance, predict_duration
from running_predictor.storage import load_training_examples, save_model, save_training_examples

app = typer.Typer(help="Predict achievable running distance/duration, with quantiles.")


@app.command()
def build_examples(refresh: bool = typer.Option(False, help="Recompute even if cached.")) -> None:
    """Join garmin-running-data + weather-context into a local training-examples cache."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    settings = get_settings()
    settings.ensure_dirs()

    if not refresh and settings.training_examples_path.exists():
        typer.echo(
            f"Using cached examples at {settings.training_examples_path} (--refresh to rebuild)."
        )
        return

    garmin_data_dir = settings.garmin_data_dir
    storage = GarminStorage(garmin_data_dir / "activities.db", garmin_data_dir / "samples")
    examples = build_training_examples(storage)
    examples.sort(key=lambda e: e.start_time)
    save_training_examples(examples, settings.training_examples_path)

    prescribed = sum(1 for e in examples if e.fidelity == "prescribed")
    typer.echo(
        f"Built {len(examples)} training examples "
        f"({prescribed} prescribed, {len(examples) - prescribed} actual_proxy)."
    )


@app.command()
def train() -> None:
    """Fit both the duration->distance and distance->duration baseline + step-up models."""
    settings = get_settings()
    settings.ensure_dirs()
    examples = load_training_examples(settings.training_examples_path)
    if not examples:
        typer.echo("No training examples found — run `rp build-examples` first.")
        raise typer.Exit(1)

    for given in ("duration", "distance"):
        X, y = build_feature_matrix(examples, given=given)
        baseline = LinearResidualQuantileModel().fit(X, y)
        save_model(baseline, settings.models_dir / f"{given}_model.pkl")
        typer.echo(f"Trained {given} model on {len(examples)} examples.")


@app.command()
def evaluate_models() -> None:
    """Run expanding-window leave-one-out validation for both models and both directions."""
    settings = get_settings()
    examples = load_training_examples(settings.training_examples_path)
    if not examples:
        typer.echo("No training examples found — run `rp build-examples` first.")
        raise typer.Exit(1)

    for given in ("duration", "distance"):
        X, y = build_feature_matrix(examples, given=given)
        for name, factory in (
            ("baseline", LinearResidualQuantileModel),
            ("quantile_regression", QuantileRegressionModel),
        ):
            result = evaluate(factory, X, y, DEFAULT_QUANTILES)
            typer.echo(f"\n[{given} -> {'distance' if given == 'duration' else 'duration'}] {name}")
            if result.small_n_caveat:
                typer.echo(
                    f"  n={result.n_examples} — plumbing check, not statistical "
                    "validation at this sample size."
                )
            typer.echo(f"  raw pre-correction crossing rate: {result.raw_crossing_rate:.2%}")
            for q in DEFAULT_QUANTILES:
                typer.echo(
                    f"  q{q}: pinball_loss={result.pinball_loss_by_quantile[q]:.1f}  "
                    f"coverage={result.coverage_by_quantile[q]:.2%}"
                )


@app.command()
def predict(
    duration_minutes: float = typer.Option(None, help="Given duration; predicts distance."),
    distance_km: float = typer.Option(None, help="Given distance; predicts duration."),
    target_hr: int = typer.Option(None, help="Target heart rate, if known."),
) -> None:
    """Predict distance from a given duration, or duration from a given distance."""
    if (duration_minutes is None) == (distance_km is None):
        typer.echo("Pass exactly one of --duration-minutes or --distance-km.")
        raise typer.Exit(1)

    if duration_minutes is not None:
        result = predict_distance(duration_minutes, target_hr=target_hr)
        typer.echo(f"Predicted distance (fidelity: {result.fidelity_note}):")
        for q, v in result.quantiles.items():
            typer.echo(f"  p{int(q * 100)}: {v / 1000:.2f} km")
        typer.echo(f"  point estimate: {result.point_estimate / 1000:.2f} km")
        typer.echo(
            f"  conservative (route-length) estimate: {result.conservative_estimate / 1000:.2f} km"
        )
    else:
        result = predict_duration(distance_km * 1000.0, target_hr=target_hr)
        typer.echo(f"Predicted duration (fidelity: {result.fidelity_note}):")
        for q, v in result.quantiles.items():
            typer.echo(f"  p{int(q * 100)}: {v / 60:.1f} min")
        typer.echo(f"  point estimate: {result.point_estimate / 60:.1f} min")
        typer.echo(
            f"  conservative (time-budget) estimate: {result.conservative_estimate / 60:.1f} min"
        )


if __name__ == "__main__":
    app()
