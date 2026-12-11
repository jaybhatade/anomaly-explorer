import io

import pytest

from app import app


@pytest.fixture()
def client():
    return app.test_client()


def detect(client, **fields):
    data = {"sample": "blobs_outliers.csv", **fields}
    return client.post("/api/detect", data=data, content_type="multipart/form-data")


def test_index_and_health(client):
    assert client.get("/").status_code == 200
    assert client.get("/healthz").json == {"status": "ok"}


def test_samples_listed(client):
    assert {s["name"] for s in client.get("/api/samples").json} >= {"blobs_outliers.csv"}


def test_detect_returns_scores_and_labels(client):
    body = detect(client, contamination="0.05").json
    n = body["summary"]["rows"]
    assert len(body["points"]["score"]) == len(body["points"]["anomaly"]) == n
    assert abs(body["summary"]["anomalies"] - 0.05 * n) <= 2
    assert body["x"] == "x" and body["y"] == "y"
    assert len(body["top"]) == 10


def test_higher_contamination_flags_more(client):
    low = detect(client, contamination="0.02").json["summary"]["anomalies"]
    high = detect(client, contamination="0.20").json["summary"]["anomalies"]
    assert high > low


def test_same_inputs_give_same_result(client):
    assert detect(client).json["points"]["score"] == detect(client).json["points"]["score"]


def test_csv_upload_with_missing_values_and_text_column(client):
    rows = ["id,a,b"] + [f"r{i},{i % 7},{(i * 3) % 11}" for i in range(60)] + ["bad,,5", "out,900,900"]
    upload = {"file": (io.BytesIO("\n".join(rows).encode()), "t.csv"), "contamination": "0.05"}
    res = client.post("/api/detect", data=upload, content_type="multipart/form-data")
    assert res.status_code == 200
    assert res.json["columns"] == ["a", "b"]
    assert res.json["summary"]["dropped_rows"] == 1


@pytest.mark.parametrize("field,value", [("contamination", "0"), ("contamination", "0.9"),
                                         ("contamination", "abc"), ("n_estimators", "0"),
                                         ("n_estimators", "5000")])
def test_invalid_parameters_rejected(client, field, value):
    assert detect(client, **{field: value}).status_code == 400


def test_no_numeric_columns_rejected(client):
    upload = {"file": (io.BytesIO(b"name\nalice\nbob\n"), "t.csv")}
    assert client.post("/api/detect", data=upload, content_type="multipart/form-data").status_code == 400


def test_missing_input_rejected(client):
    assert client.post("/api/detect", data={}).status_code == 400


def test_csv_export(client):
    res = detect(client, format="csv")
    assert res.mimetype == "text/csv"
    assert res.text.splitlines()[0].endswith("anomaly_score,is_anomaly")
