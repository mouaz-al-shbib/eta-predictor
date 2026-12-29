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
from eta_predictor.features import EXTRA_COLUMNS, EXTRAS, build_features
from eta_predictor.modeling import (
    DEFAULT_MODELS,
    MODEL_NAMES,
    STACK,
    TrainedModel,
    train,
)
from eta_predictor.prediction import load_positions, predict_arrival, predict_file
from eta_predictor.synthetic import example_positions, generate_trips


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
    route = ROUTES[args.route]
    df = build_features(clean_trips(load_ais_csv(args.input), route, args.radius))
    model = train(df, args.models, args.extras, route, max_rows=args.max_rows, seed=args.seed)
    print("Results on trips the model has never seen (lower is better):")
    print(model.results_table().to_string(index=False, float_format="%.1f"))
    print(f"Best model: {model.best}, off by {model.average_error(model.best):.0f} min on average")
    print(f"Saved to {model.save(args.output)}")


def _predict(args) -> None:
    arrival = predict_arrival(
        TrainedModel.load(args.model),
        ROUTES[args.route],
        args.lat,
        args.lon,
        departure=args.departure,
        now=args.time,
        speed=args.speed,
        course=args.course,
        extras={
            column: getattr(args, column)
            for column in EXTRA_COLUMNS
            if getattr(args, column) is not None
        },
        name=args.use,
    )
    print(f"Arrival: {arrival}")


def _predict_file(args) -> None:
    model = TrainedModel.load(args.model)
    result = predict_file(model, ROUTES[args.route], load_positions(args.input), args.use)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    print(f"Saved {len(result)} predictions to {args.output}")


def _example_positions(args) -> None:
    example_positions(ROUTES[args.route]).to_csv(args.output, index=False)
    print(f"Saved example positions to {args.output}")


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
    training.add_argument(
        "--extras", nargs="+", choices=EXTRAS, default=[], help="optional inputs in the data"
    )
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
    for column in EXTRA_COLUMNS:
        predict.add_argument(f"--{column.lower()}", dest=column, type=float, metavar="VALUE")

    many = command("predict-file", _predict_file, "predict the arrival of every ship in a file")
    many.add_argument("model", type=Path)
    many.add_argument("input", type=Path)
    many.add_argument("output", type=Path)
    for sub in (predict, many):
        sub.add_argument("--use", choices=[*MODEL_NAMES, STACK], help="default: the best model")

    example = command("example-positions", _example_positions, "create a file for predict-file")
    example.add_argument("output", type=Path)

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
