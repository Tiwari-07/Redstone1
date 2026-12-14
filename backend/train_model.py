"""Train (or retrain) the ISL classifier from collected landmark samples.

    python train_model.py --data data/samples.csv --out models/isl_model.joblib

Restart the server afterwards; it loads MODEL_PATH on startup and automatically
replaces the rule-based fallback. (The in-app "Teach a gesture" panel does the same
thing without a restart.)
"""
from __future__ import annotations

import argparse

from app.trainer import augment, load_csv, save_model, train  # noqa: F401  (re-exported)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="+", default=["data/samples.csv"])
    ap.add_argument("--out", default="models/isl_model.joblib")
    ap.add_argument("--augment", type=int, default=2, help="noisy copies of training data")
    ap.add_argument("--noise", type=float, default=0.01)
    args = ap.parse_args()

    try:
        X, y = load_csv(args.data)
        print(f"Loaded {len(X)} samples, {len(set(y))} classes: {sorted(set(y))}")
        model, acc, report = train(X, y, args.augment, args.noise)
    except ValueError as exc:
        raise SystemExit(str(exc))
    print(report)
    print(f"Held-out accuracy: {acc:.3f}")
    save_model(model, args.out)
    print(f"Saved model to {args.out}")


if __name__ == "__main__":
    main()
