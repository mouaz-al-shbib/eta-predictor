"""Command-line interface."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

from eta_predictor import __version__
from eta_predictor.cleaning import clean_trips, load_ais_csv
from eta_predictor.config import ROUTES
from eta_predictor.features import build_features
from eta_predictor.modeling import (
    DEFAULT_MODELS,
    MODEL_NAMES,
    TrainedModel,
    predict_remaining,
    train,
)
from eta_predictor.synthetic import generate_trips


def _write_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"Saved {len(df)} reports from {df['TripID'].nunique()} trips to {path}")


def _demo_data(args) -> None:
    _write_csv(generate_trips(ROUTES[args.route], args.trips, args.seed), args.output)


def _clean(args) -> None:
    raw = load_ais_csv(args.input)
    _write_csv(clean_trips(raw, ROUTES[args.route], args.radius), args.output)


def _train(args) -> None:
    raw = load_ais_csv(args.input)
    df = build_features(clean_trips(raw, ROUTES[args.route], args.radius))
    model = train(df, args.models, max_rows=args.max_rows, seed=args.seed)
    print("Results on trips the model has never seen (lower is better):")
    print(model.results_table().to_string(index=False, float_format="%.1f"))
    print(f"Predictions are off by about {model.average_error:.0f} minutes on average.")
    print(f"Saved {model.name} model to {model.save(args.output)}")


def _predict(args) -> None:
    remaining = predict_remaining(
        TrainedModel.load(args.model),
        ROUTES[args.route],
        args.lat,
        args.lon,
        departure=args.departure,
        now=args.time,
        speed=args.speed,
        course=args.course,
    )
    hours, minutes = divmod(round(remaining.total_seconds() / 60), 60)
    print(f"Remaining: {hours} h {minutes} min")
    print(f"Arrival:   {args.time + remaining:%Y-%m-%d %H:%M}")


def _gui(args) -> None:
    try:
        from eta_predictor.gui import run
    except ImportError as error:
        raise ValueError('The GUI needs PySide6: pip install ".[gui]"') from error
    run()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="eta-predictor", description=__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("-v", "--verbose", action="store_true", help="show progress")
    commands = parser.add_subparsers(required=True, metavar="command")

    def command(name, handler, help_text, with_route=True):
        sub = commands.add_parser(name, help=help_text, description=help_text)
        sub.set_defaults(handler=handler)
        if with_route:
            sub.add_argument("--route", choices=ROUTES, default="bremerhaven-hamburg")
        return sub

    demo = command("demo-data", _demo_data, "create artificial AIS data")
    demo.add_argument("output", type=Path)
    demo.add_argument("--trips", type=int, default=40)
    demo.add_argument("--seed", type=int, default=42)

    clean = command("clean", _clean, "clean a raw AIS file")
    clean.add_argument("input", type=Path)
    clean.add_argument("output", type=Path)
    clean.add_argument("--radius", type=float, default=20, help="km around each port")

    training = command("train", _train, "clean a raw AIS file, then train and evaluate")
    training.add_argument("input", type=Path)
    training.add_argument("output", type=Path, help="model file (.joblib)")
    training.add_argument("--radius", type=float, default=20, help="km around each port")
    training.add_argument("--models", nargs="+", choices=MODEL_NAMES, default=DEFAULT_MODELS)
    training.add_argument("--max-rows", type=int, help="limit training rows to save time")
    training.add_argument("--seed", type=int, default=42)

    predict = command("predict", _predict, "predict the arrival time of one vessel")
    predict.add_argument("model", type=Path)
    predict.add_argument("--lat", type=float, required=True)
    predict.add_argument("--lon", type=float, required=True)
    predict.add_argument("--speed", type=float, required=True, help="knots")
    predict.add_argument("--course", type=float, help="degrees")
    predict.add_argument("--departure", type=pd.Timestamp, required=True)
    predict.add_argument("--time", type=pd.Timestamp, default=pd.Timestamp.now())

    command("gui", _gui, "open the desktop application", with_route=False)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING, format="%(message)s"
    )
    try:
        args.handler(args)
    except (ValueError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0
