# Isolation Forest Anomaly Explorer

An interactive web app for spotting outliers in tabular data. Upload a CSV (or pick an example), move two sliders, and watch the flagged points update in a Plotly chart. No page refresh.

- **Back end:** Flask + scikit-learn `IsolationForest`
- **Front end:** vanilla JavaScript + Plotly.js
- **Use cases:** fraud screening, sensor/quality monitoring, data cleaning

## Quick start

```bash
git clone https://github.com/jaybhatade/anomaly-explorer.git anomaly-explorer && cd anomaly-explorer
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Open <http://127.0.0.1:5000>. An example dataset loads automatically.

## Using the tool

1. **Choose data.** Click an example, or upload / drag in your own CSV (max 5 MB, 50,000 rows). Non-numeric columns (IDs, timestamps, text) are ignored automatically. Rows with missing values in the used columns are skipped and counted in the summary.
2. **Tune the model.** Two sliders re-run detection after a short pause:
   - **Expected share of anomalies** (`contamination`): the fraction of rows to flag.
   - **Number of trees** (`n_estimators`): how many isolation trees are built.
3. **Read the results.**
   - The scatter plot shows normal points in grey-blue and anomalies as red diamonds. Hover for the row number and score.
   - The histogram shows how scores are distributed and where the cut-off sits.
   - The table lists the 10 most anomalous rows.
4. **Choose columns.** Tick which columns the model uses and pick the two plotted on the chart. With only one numeric column, the x-axis is the row number.
5. **Export.** *Download results* returns your rows plus `anomaly_score` and `is_anomaly`.

### Example datasets (`data/samples/`)

| File | Columns used | What to look for |
|---|---|---|
| `blobs_outliers.csv` | x, y | Two clusters plus scattered points far from both |
| `card_transactions.csv` | amount, hour, distance | Large, late-night, far-from-home payments (`txn_id` is text, so it is ignored) |
| `sensor_readings.csv` | temperature, vibration, pressure | Short fault spikes in a machine's readings |

Regenerate them with `python scripts/make_samples.py`.

## How the parameters change results

| Parameter | Effect | Guidance |
|---|---|---|
| `contamination` | Sets the score cut-off so that this share of rows is flagged. It does **not** change the scores, only where the line is drawn. | Start near your real expected rate. Too high flags normal points (false alarms); too low misses real anomalies. |
| `n_estimators` | More trees average out randomness, so scores become more stable. Returns diminish past a few hundred. | 100 is a good default. Raise it if flagged points change when you re-run with a different count. |

Scores are `-score_samples()` from scikit-learn: **higher means more anomalous**. `random_state` is fixed at 42, so identical inputs always give identical output, which keeps slider comparisons fair.

**Interpretability note:** Isolation Forest assumes anomalies are few and different. It flags points that are easy to separate, not points that are "wrong". Always check flagged rows against domain knowledge before acting.

## API

`POST /api/detect` (multipart form)

| Field | Required | Description |
|---|---|---|
| `file` or `sample` | yes | CSV upload, or the name of an example dataset |
| `contamination` | no | `0 < value <= 0.5`, default `0.05` |
| `n_estimators` | no | `1..1000`, default `100` |
| `features` | no | Repeat per column; default is all numeric columns |
| `x`, `y` | no | Plot columns (`x` may be `__index__`) |
| `format` | no | `csv` returns a downloadable results file |

Returns JSON with `points` (`row`, `x`, `y`, `score`, `anomaly`), `threshold`, `summary` and `top`. Invalid input returns `400` with `{"error": "..."}`.

`GET /api/samples` lists examples. `GET /healthz` is the health check.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

## Deploy to the cloud

The app is stateless (each request carries its own data), so it runs on any platform and scales with extra workers.

### Option A: Render (free tier, easiest)

1. Push this folder to a GitHub repository.
2. On <https://render.com>, choose **New → Blueprint** and select the repo. `render.yaml` configures everything.
   (Or choose **New → Web Service** with build command `pip install -r requirements.txt` and start command `gunicorn app:app --workers 2 --timeout 60 --bind 0.0.0.0:$PORT`.)
3. When the deploy finishes, open the `.onrender.com` URL. Free instances sleep when idle, so the first load may take about a minute.

### Option B: Heroku / Railway (uses `Procfile`)

```bash
heroku create my-anomaly-explorer
git push heroku main
heroku open
```

On Railway, create a project from the GitHub repo. It detects the `Procfile` automatically.

### Option C: Docker / Google Cloud Run

```bash
docker build -t anomaly-explorer .
docker run -p 8000:8000 anomaly-explorer        # test locally at http://localhost:8000

gcloud run deploy anomaly-explorer --source . --region <region> --allow-unauthenticated
```

### Production notes

- Debug mode is off under gunicorn. `python app.py` is for local development only.
- Uploads are limited to 5 MB and 50,000 rows; adjust `MAX_UPLOAD_BYTES` and `MAX_ROWS` in `app.py` for larger instances.
- Uploaded files are processed in memory and never written to disk.
- Plotly.js and the font load from a CDN, so the browser needs internet access.

## Project structure

```
app.py                  Flask app: validation, model, API routes
templates/index.html    Page layout
static/app.js           Controls, debounced requests, Plotly charts
static/style.css        Styling
data/samples/           Example CSVs
scripts/make_samples.py Regenerates the examples
tests/test_app.py       API tests
Procfile, render.yaml, Dockerfile, requirements*.txt   Deployment
```

## Limitations

- Isolation Forest works on numeric features only and does not explain *why* a row is anomalous; compare flagged rows with the column distributions.
- The chart shows two columns at a time, while the model may use more, so a point can look normal in the plotted view but be unusual in another column.
- Very large datasets should be sampled or processed in batch outside the web request.
