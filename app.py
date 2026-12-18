import io
import os
import json
import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request
from preprocess import NSL_KDD_COLUMNS, TrafficPreprocessor, map_nsl_attack_category

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ARTIFACT_DIR = os.path.join(BASE_DIR, "artifacts")

app = Flask(__name__)

_model = None
_preprocessor = None
_test_df = None
_metrics = None

class ArtifactError(Exception):
    """Raised when required model artifacts cannot be loaded."""
    pass


def get_artifacts():
    global _model, _preprocessor, _test_df, _metrics

    try:
        if _model is None:
            model_path = os.path.join(ARTIFACT_DIR, "rf_model.joblib")
            if not os.path.isfile(model_path):
                raise FileNotFoundError("Random Forest model not found.")
            _model = joblib.load(model_path)

        if _preprocessor is None:
            _preprocessor = TrafficPreprocessor.load(ARTIFACT_DIR)

        if _test_df is None:
            test_path = os.path.join(ARTIFACT_DIR, "test_samples.pkl")
            _test_df = pd.read_pickle(test_path)

        if _metrics is None:
            metrics_path = os.path.join(ARTIFACT_DIR, "metrics.json")
            with open(metrics_path, "r", encoding="utf-8") as f:
                _metrics = json.load(f)

        return _model, _preprocessor, _test_df, _metrics

    except Exception as e:
        app.logger.exception("Failed to load model artifacts")
        raise ArtifactError(
            "Unable to load required model files. "
            "Please check the artifacts directory."
        ) from e


@app.errorhandler(ArtifactError)
def handle_artifact_error(error):
    return jsonify({"error": str(error)}), 500



@app.get("/")
def dashboard():
    return render_template("dashboard.html")


@app.get("/api/metrics")
def api_metrics():
    _, _, _, metrics = get_artifacts()
    return jsonify(metrics)


@app.get("/api/predict-sample")
def api_predict_sample():
    model, preprocessor, test_df, _ = get_artifacts()
    category = request.args.get("category", default="all", type=str).lower()

    if category != "all" and category in test_df["attack_category"].values:
        subset = test_df[test_df["attack_category"] == category]
    else:
        subset = test_df

    row = subset.sample(n=1)
    X_row = preprocessor.transform(row)

    pred = str(model.predict(X_row)[0])
    probs = model.predict_proba(X_row)[0]
    prob_map = {
        str(cls): round(float(p) * 100, 2)
        for cls, p in zip(model.classes_, probs)
    }

    raw_preview = {
        col: (row[col].iloc[0].item() if hasattr(row[col].iloc[0], "item") else str(row[col].iloc[0]))
        for col in ["duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes"]
        if col in row.columns
    }

    return jsonify({
        "status": "Normal" if pred == "normal" else "Abnormal (Intrusion Detected)",
        "is_abnormal": pred != "normal",
        "predicted_category": pred,
        "ground_truth": str(row["attack_category"].iloc[0]),
        "probabilities": prob_map,
        "traffic_summary": raw_preview,
    })



@app.post("/api/predict-csv")
def api_predict_csv():
    try:
        model, preprocessor, _, _ = get_artifacts()

        if "file" not in request.files:
            return jsonify({"error": "No file uploaded."}), 400

        file = request.files["file"]

        if file.filename == "":
            return jsonify({"error": "Please select a CSV file."}), 400

        if not file.filename.lower().endswith((".csv", ".txt")):
            return jsonify({"error": "Only CSV and TXT files are supported."}), 400

        content = file.read(5 * 1024 * 1024 + 1)

        if not content:
            return jsonify({"error": "Uploaded file is empty."}), 400

        if len(content) > 5 * 1024 * 1024:
            return jsonify({"error": "File size must be below 5 MB."}), 400

        try:
            content = content.decode("utf-8-sig")
        except UnicodeDecodeError:
            return jsonify({"error": "File must use UTF-8 encoding."}), 400

        lines = content.splitlines()

        if not lines or not any(line.strip() for line in lines):
            return jsonify({"error": "CSV contains no data."}), 400

        first_line = lines[0]
        has_header = "duration" in first_line or "protocol_type" in first_line

        try:
            if has_header:
                df = pd.read_csv(io.StringIO(content))
            else:
                df = pd.read_csv(io.StringIO(content), header=None)

                if df.shape[1] == len(NSL_KDD_COLUMNS):
                    df.columns = NSL_KDD_COLUMNS
                elif df.shape[1] == len(NSL_KDD_COLUMNS) - 1:
                    df.columns = NSL_KDD_COLUMNS[:-1]
                elif df.shape[1] == len(NSL_KDD_COLUMNS) - 2:
                    df.columns = NSL_KDD_COLUMNS[:-2]
                else:
                    return jsonify({
                        "error": f"Unexpected number of columns: {df.shape[1]}"
                    }), 400

        except pd.errors.ParserError:
            return jsonify({"error": "Invalid CSV structure."}), 400

        if df.empty:
            return jsonify({"error": "CSV contains no records."}), 400

        df = df.head(500).copy()

        X = preprocessor.transform(df)
        preds = [str(p) for p in model.predict(X)]

        counts = pd.Series(preds).value_counts().to_dict()
        normal_count = int(counts.get("normal", 0))
        abnormal_count = len(preds) - normal_count

        records = []

        for idx, pred in enumerate(preds[:25]):
            records.append({
                "row": idx + 1,
                "protocol": str(df["protocol_type"].iloc[idx])
                    if "protocol_type" in df.columns else "-",
                "service": str(df["service"].iloc[idx])
                    if "service" in df.columns else "-",
                "src_bytes": int(df["src_bytes"].iloc[idx])
                    if "src_bytes" in df.columns else 0,
                "prediction": pred,
                "status": "Normal" if pred == "normal" else "Abnormal",
            })

        return jsonify({
            "total_analyzed": len(preds),
            "normal_count": normal_count,
            "abnormal_count": abnormal_count,
            "category_breakdown": {
                str(k): int(v) for k, v in counts.items()
            },
            "sample_records": records,
        })

    except ArtifactError as e:
        return jsonify({"error": str(e)}), 500

    except Exception:
        app.logger.exception("CSV prediction failed")
        return jsonify({
            "error": "Unable to process the uploaded file."
        }), 500



if __name__ == "__main__":
    app.run(
        debug=os.getenv("FLASK_DEBUG", "False").lower() == "true",
        host="127.0.0.1",
        port=5000
    )