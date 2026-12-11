"""Flask service exposing Isolation Forest anomaly detection over CSV data."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from flask import Flask, Response, jsonify, render_template, request
from pandas.errors import EmptyDataError, ParserError
from sklearn.ensemble import IsolationForest

BASE_DIR = Path(__file__).resolve().parent
SAMPLES_DIR = BASE_DIR / "data" / "samples"

MAX_UPLOAD_BYTES = 5 * 1024 * 1024
MAX_ROWS = 50_000
MIN_ROWS = 10
MAX_ESTIMATORS = 1000
INDEX_AXIS = "__index__"  # lets the x-axis show the row number
RANDOM_STATE = 42         # fixed so sliders give reproducible, comparable results
TOP_N = 10

SAMPLES = {
    "blobs_outliers.csv": "Two clusters of 2-D points with scattered outliers",
    "card_transactions.csv": "Card payments: amount, hour of day, distance from home",
    "sensor_readings.csv": "Machine sensors: temperature, vibration, pressure",
}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES


class InputError(ValueError):
    """A problem the user can fix; reported as HTTP 400."""


@app.errorhandler(InputError)
def handle_input_error(err: InputError):
    return jsonify(error=str(err)), 400


@app.errorhandler(413)
def handle_too_large(_err):
    return jsonify(error=f"File is larger than {MAX_UPLOAD_BYTES // 2**20} MB."), 413


# --------------------------------------------------------------------------- #
# Input handling
# --------------------------------------------------------------------------- #
def load_dataframe() -> pd.DataFrame:
    """Read the uploaded CSV, or the chosen example dataset."""
    upload = request.files.get("file")
    sample = request.form.get("sample")
    try:
        if upload and upload.filename:
            df = pd.read_csv(upload.stream, nrows=MAX_ROWS + 1)
        elif sample in SAMPLES:
            df = pd.read_csv(SAMPLES_DIR / sample, nrows=MAX_ROWS + 1)
        else:
            raise InputError("Upload a CSV file or choose an example dataset.")
    except (EmptyDataError, ParserError, UnicodeDecodeError) as exc:
        raise InputError("Could not read the file as CSV.") from exc

    if len(df) > MAX_ROWS:
        raise InputError(f"Dataset has more than {MAX_ROWS:,} rows.")
    df.columns = df.columns.astype(str)
    return df.replace([np.inf, -np.inf], np.nan)


def parse_params() -> tuple[float, int]:
    try:
        contamination = float(request.form.get("contamination", 0.05))
        n_estimators = int(request.form.get("n_estimators", 100))
    except ValueError as exc:
        raise InputError("Contamination must be a number and estimators a whole number.") from exc
    if not 0 < contamination <= 0.5:
        raise InputError("Contamination must be greater than 0 and at most 0.5.")
    if not 1 <= n_estimators <= MAX_ESTIMATORS:
        raise InputError(f"Number of estimators must be between 1 and {MAX_ESTIMATORS}.")
    return contamination, n_estimators


def resolve_columns(df: pd.DataFrame) -> tuple[list[str], list[str], str, str]:
    """Return (numeric columns, model features, x axis, y axis)."""
    numeric = df.select_dtypes(include="number").columns.tolist()
    if not numeric:
        raise InputError("No numeric columns found. Isolation Forest needs numeric data.")

    features = request.form.getlist("features") or numeric
    bad = [c for c in features if c not in numeric]
    if bad:
        raise InputError(f"Not numeric columns: {', '.join(bad)}")

    multi = len(features) > 1
    x = request.form.get("x") or (features[0] if multi else INDEX_AXIS)
    y = request.form.get("y") or (features[1] if multi else features[0])
    if x not in numeric + [INDEX_AXIS] or y not in numeric:
        raise InputError("Chart axes must be numeric columns.")
    return numeric, features, x, y


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
def run_isolation_forest(features: pd.DataFrame, contamination: float, n_estimators: int):
    """Fit on `features`; return (is_anomaly mask, anomaly scores, score cut-off).

    Scores are -score_samples(): higher means easier to isolate, i.e. more anomalous.
    """
    model = IsolationForest(
        n_estimators=n_estimators,
        contamination=contamination,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    labels = model.fit_predict(features)
    return labels == -1, -model.score_samples(features), -model.offset_


# --------------------------------------------------------------------------- #
# Routes
# --------------------------------------------------------------------------- #
@app.get("/")
def index():
    return render_template("index.html")


@app.get("/healthz")
def healthz():
    return jsonify(status="ok")


@app.get("/api/samples")
def list_samples():
    return jsonify([{"name": n, "description": d} for n, d in SAMPLES.items()])


@app.post("/api/detect")
def detect():
    df = load_dataframe()
    contamination, n_estimators = parse_params()
    numeric, features, x, y = resolve_columns(df)

    needed = list(dict.fromkeys(features + [c for c in (x, y) if c != INDEX_AXIS]))
    clean = df[df[needed].notna().all(axis=1)]
    if len(clean) < MIN_ROWS:
        raise InputError(f"Need at least {MIN_ROWS} rows with values in the selected columns.")

    is_anomaly, scores, threshold = run_isolation_forest(
        clean[features], contamination, n_estimators
    )

    if request.form.get("format") == "csv":
        result = clean.assign(anomaly_score=scores.round(6), is_anomaly=is_anomaly)
        return Response(
            result.to_csv(index=False),
            mimetype="text/csv",
            headers={"Content-Disposition": "attachment; filename=anomaly_results.csv"},
        )

    rows = clean.index.to_numpy() + 1  # 1-based row numbers as the user sees them
    x_values = rows if x == INDEX_AXIS else clean[x].to_numpy()

    top = clean[is_anomaly].assign(anomaly_score=scores[is_anomaly]).nlargest(TOP_N, "anomaly_score")
    top_rows = [
        {"row": int(i) + 1, "score": round(float(s), 4), "values": vals}
        for i, s, vals in zip(top.index, top["anomaly_score"], top[features].to_dict("records"))
    ]

    return jsonify(
        columns=numeric,
        features=features,
        x=x,
        y=y,
        points={
            "row": rows.tolist(),
            "x": np.round(x_values, 6).tolist(),
            "y": np.round(clean[y].to_numpy(), 6).tolist(),
            "score": np.round(scores, 6).tolist(),
            "anomaly": is_anomaly.tolist(),
        },
        threshold=round(float(threshold), 6),
        summary={
            "rows": len(clean),
            "anomalies": int(is_anomaly.sum()),
            "dropped_rows": len(df) - len(clean),
            "contamination": contamination,
            "n_estimators": n_estimators,
        },
        top=top_rows,
    )


if __name__ == "__main__":
    app.run(debug=True)
