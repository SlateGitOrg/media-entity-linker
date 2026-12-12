"""Command line: gen, train, calibrate, screen, evaluate."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from .dataset import SPLITS, Dataset, load_dataset, read_articles, write_dataset
from .evaluate import evaluate, format_report
from .nil import DEFAULT_FAR, Calibration, calibrate
from .pipeline import DEFAULT_TAU, Linker, screen_articles
from .rank import load_model, save_model
from .synth import SEED, generate


def run_train(dataset: Dataset) -> Linker:
    """Fit the ranker on the train split only."""
    linker = Linker(dataset.kb, dataset.link_log)
    linker.fit(dataset.train)
    return linker


def run_calibrate(dataset: Dataset, far: float) -> tuple[Linker, Calibration]:
    """Choose tau from the train and dev splits; the test split is never touched."""
    linker = Linker(dataset.kb, dataset.link_log)
    return linker, calibrate(linker, dataset.train, dataset.dev, far)


def _model_path(args: argparse.Namespace) -> Path:
    return Path(args.model) if args.model else Path(args.data) / "model.json"


def _load_linker(args: argparse.Namespace) -> tuple[Linker, Dataset]:
    dataset = load_dataset(args.data)
    path = _model_path(args)
    if not path.exists():
        raise SystemExit(f"no model at {path}: run `media-entity-linker train` first")
    ranker, tau, _ = load_model(path)
    if tau is None:
        print(
            f"warning: {path} has no calibrated threshold (only `train` was run); "
            f"using tau = {DEFAULT_TAU}. Run `media-entity-linker calibrate` first.",
            file=sys.stderr,
        )
        tau = DEFAULT_TAU
    return Linker(dataset.kb, dataset.link_log, ranker, tau), dataset


def _cmd_gen(args: argparse.Namespace) -> int:
    data = generate(args.seed)
    write_dataset(args.out, data.kb, data.link_rows, data.articles)
    counts = {s: sum(1 for a in data.articles if a.split == s) for s in SPLITS}
    print(f"wrote {len(data.kb)} clients, {len(data.articles)} articles to {args.out}")
    print("splits: " + ", ".join(f"{s} {n}" for s, n in counts.items()))
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    linker = run_train(load_dataset(args.data))
    path = _model_path(args)
    save_model(path, linker.ranker, None, {})
    print(f"trained ranker on the train split, wrote {path}")
    for name, weight in linker.ranker.weights().items():
        print(f"  {name:<20} {weight:8.3f}")
    return 0


def _cmd_calibrate(args: argparse.Namespace) -> int:
    linker, cal = run_calibrate(load_dataset(args.data), args.far)
    path = _model_path(args)
    save_model(path, linker.ranker, cal.tau, cal.to_dict())
    print(f"false-attribution budget {cal.budget:.3f}: tau = {cal.tau:.4f}")
    print(f"dev false-attribution rate {cal.dev_false_attribution_rate:.3f}")
    print(f"dev in-KB accuracy {cal.dev_in_kb_accuracy:.3f}")
    print(f"wrote {path}")
    return 0


def _cmd_screen(args: argparse.Namespace) -> int:
    linker, _ = _load_linker(args)
    articles = read_articles(args.articles)
    if args.split:
        articles = [a for a in articles if a.split == args.split]
    if args.limit:
        articles = sorted(articles, key=lambda a: a.id)[: args.limit]
    out = open(args.out, "w", encoding="utf-8") if args.out else sys.stdout
    try:
        for alert in screen_articles(linker, articles):
            out.write(json.dumps(alert.to_dict(), sort_keys=True) + "\n")
    finally:
        if args.out:
            out.close()
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    linker, dataset = _load_linker(args)
    split = {"train": dataset.train, "dev": dataset.dev, "test": dataset.test}[args.split]
    print(format_report(evaluate(linker, split)))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="media-entity-linker", description="Adverse-media screening against a client book."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def add_data(p: argparse.ArgumentParser) -> None:
        p.add_argument("--data", default="data", help="dataset directory (default: data)")
        p.add_argument("--model", help="model file (default: <data>/model.json)")

    p = sub.add_parser("gen", help="generate the synthetic client book and articles")
    p.add_argument("--out", default="data")
    p.add_argument("--seed", type=int, default=SEED)
    p.set_defaults(func=_cmd_gen)

    p = sub.add_parser("train", help="fit the logistic-regression ranker on the train split")
    add_data(p)
    p.set_defaults(func=_cmd_train)

    p = sub.add_parser("calibrate", help="choose the NIL threshold on the dev split")
    add_data(p)
    p.add_argument("--far", type=float, default=DEFAULT_FAR, help="false-attribution budget")
    p.set_defaults(func=_cmd_calibrate)

    p = sub.add_parser("screen", help="print client alerts for a JSONL file of articles")
    add_data(p)
    p.add_argument("articles", help="JSONL with id and text per line")
    p.add_argument("--split", choices=SPLITS, help="only articles of this split")
    p.add_argument("--limit", type=int, help="screen only the first N articles by id")
    p.add_argument("--out", help="write alerts here instead of stdout")
    p.set_defaults(func=_cmd_screen)

    p = sub.add_parser("evaluate", help="prior-only versus full model, NIL-aware")
    add_data(p)
    p.add_argument("--split", choices=SPLITS, default="test")
    p.set_defaults(func=_cmd_evaluate)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
