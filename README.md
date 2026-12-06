# TrendAtlas

### Mapping how attention moves.

TrendAtlas is an end-to-end data engineering, analytics, machine-learning, and applied-AI system for understanding how YouTube trending attention evolves across **time and markets**.

Instead of treating the trending page as a static leaderboard, TrendAtlas collects repeated snapshots across the **United States, Canada, United Kingdom, and India** to reconstruct how videos enter trending, gain or lose momentum, persist, spread across markets, and disappear.

The system combines automated ingestion, historical analytics, precomputed serving artifacts, next-day persistence prediction, grounded AI interpretation, data-quality monitoring, and an interactive analytical dashboard.

## 🔗 Live Project

**[Open the Live TrendAtlas Dashboard](https://aasthasheth180-ops-youtube-s3-gemini-pip-dashboard-trend-mxq9ji.streamlit.app/)**

> The live demo is hosted on Streamlit Community Cloud and may sleep after a period of inactivity. If necessary, allow a short time for the application to restart.

---

## Why I Built This

A trending page can tell us what is popular **right now**.

But a single snapshot cannot answer:

- When did a video enter trending?
- Is it gaining momentum or falling?
- How quickly is attention growing?
- How long does it remain trending?
- Does attention stay local or spread across markets?
- What kinds of content repeatedly appear?
- Can we estimate whether that attention will survive tomorrow?

TrendAtlas turns repeated YouTube trending snapshots into historical trend intelligence designed to answer those questions.

---

## Architecture

![TrendAtlas Architecture](assets/trendatlas-architecture.png)

TrendAtlas follows six analytical stages:

**Collect → Store → Understand → Predict → Explain → Present**

A data-quality and audit layer monitors the pipeline across these stages.

### 1. Collect

The YouTube Data API is sampled automatically across:

`US · CA · GB · IN`

GitHub Actions schedules the ingestion workflow every six hours.

The Python ingestion pipeline includes:

- API pagination
- retry handling with exponential backoff for retryable API failures
- video, category, and channel metadata enrichment
- snapshot validation
- duplicate detection within snapshots
- collection-window duplicate prevention
- pipeline audit records

### 2. Store

Validated snapshots are written to **Amazon S3** using timestamped, partitioned paths rather than overwriting previous observations.

Example partitioning:

```text
raw/trending/
└── year=YYYY/
    └── month=MM/
        └── day=DD/
            └── region=US/
                └── window=HH/
```

This preserves the changing trending board as historical data that can be reconstructed into time-series intelligence.

### 3. Understand

Historical snapshots are transformed into analytics describing:

- **Momentum** — how quickly rank and engagement are changing
- **Lifecycle** — how long videos remain observed on trending
- **Content** — which categories and creators repeatedly appear
- **Regions** — how attention appears across the four collected markets

Derived metrics include rank movement, growth, velocity, observed lifetime, re-entry behavior, category patterns, creator patterns, and cross-market presence.

### 4. Predict

A supervised machine-learning pipeline estimates:

> **Will this video-region state still be trending tomorrow?**

The current production model is a **Random Forest classifier** evaluated using a temporal train/test design rather than a random split.

### 5. Explain

Computed analytics and model outputs are converted into a structured fact package before being supplied to **Gemini 2.5 Flash**.

The AI layer is constrained to interpret the supplied evidence instead of independently inventing metrics or causal explanations.

### 6. Present

The Streamlit application organizes TrendAtlas into eight analytical chapters:

**Pulse · Momentum · Lifecycle · Content · Regions · Prediction · AI Brief · Data Health**

---

## Serving Architecture

The historical archive is designed to grow independently from dashboard-serving workloads.

Rather than reconstructing the full historical dataset whenever a user opens the dashboard, the scheduled pipeline prepares analytical serving artifacts in advance.

```text
YouTube Data API
        ↓
Scheduled Python ingestion
        ↓
Historical snapshots in Amazon S3
        ↓
Historical intelligence processing
        ↓
Precomputed serving artifacts
        ↓
Streamlit analytical dashboard
```

The serving layer currently produces six artifacts:

```text
ai_fact_package.json
current_predictions.json
latest_video_state.json
lifecycle_history.json
content_regions_history.json
data_health.json
```

This separates historical storage and processing from interactive dashboard serving.

---

## From Snapshots to Trend Intelligence

The core idea behind TrendAtlas is:

> **One snapshot shows state. Repeated snapshots reveal movement.**

Repeated observations of the same video-region state allow the system to reconstruct patterns such as:

```text
Entry → Rise → Peak → Persistence → Decline → Exit
```

TrendAtlas derives metrics including:

- current and previous trending rank
- rank movement
- view, like, and comment growth
- view, like, and comment velocity
- engagement rate and movement
- first observed timestamp
- observations so far
- observed trending duration
- peak and entry behavior
- cross-market presence
- creator and category patterns

---

## Next-Day Persistence Prediction

TrendAtlas includes a machine-learning pipeline for estimating whether a video-region state will remain trending the following day.

### Model

**Random Forest Classifier**

The current feature pipeline includes information such as:

- current and previous rank
- rank movement
- observations so far
- observed trending duration so far
- view and engagement growth
- velocity metrics
- channel statistics
- category
- market
- same-day cross-market presence

### Temporal Evaluation

The model is evaluated using a **time-based train/test split** rather than randomly mixing historical and future rows.

The current evaluation reports:

| Metric | Random Forest |
|---|---:|
| **ROC-AUC** | **0.871** |
| **F1 Score** | **0.743** |
| **Precision** | **0.794** |
| **Recall** | **0.697** |

A logistic-regression model was also evaluated as a baseline.

> **Evaluation note:** These are the current experimental results for the collected dataset. Same-day cross-region features require additional leakage review before the evaluation should be described as fully leakage-free. The metrics are therefore reported as current model results rather than a claim of production-generalizable performance.

---

## Grounded AI Interpretation

TrendAtlas does not send the raw historical dataset to an LLM and ask it to discover arbitrary conclusions.

Instead:

```text
Historical Analytics
        +
ML Predictions
        ↓
Structured Fact Package
        ↓
Grounding Rules
        ↓
Gemini 2.5 Flash
        ↓
Grounded AI Brief
```

The grounding layer instructs the model to:

- use supplied facts
- avoid invented metrics
- avoid unsupported causal claims
- distinguish predictions from observations
- interpret cross-market behavior only within the collected markets

---

## Data Quality & Reliability

### Collection and retry policy

Trending pages, category lookups, and channel batches share a three-attempt
policy. HTTP 429, 500, 502, 503, and 504, transient connection errors, and
socket timeouts are retried with a base delay of 1 second, then 2 seconds,
plus up to 1 second of jitter. Each request uses a 20-second socket timeout
and the bundled YouTube discovery document. A 403 with a recognized rate
limit reason is retried. Daily or project quota exhaustion stops new YouTube
requests for the run. Other 403 responses fail the affected market. Audits
omit YouTube request URLs and count retries even when a later request fails.
See the [YouTube quota and API error reference](https://developers.google.com/youtube/data/reference/rest/v3/core_errors).

### Window recovery and reconciliation

The four collection windows begin at 00:00, 06:00, 12:00, and 18:00 UTC.
Ingestion checks each market for a validated S3 snapshot before calling
YouTube. It recognizes older timestamped snapshots in both partition
layouts. New filenames use the window start and store the actual collection
timestamp in the payload. S3 conditional puts make concurrent writes
idempotent. If the primary key is already occupied by a corrupted snapshot,
a second deterministic key ending in `.recovery.json` allows a current-window
repair while preserving the original object.
See [S3 conditional writes](https://docs.aws.amazon.com/AmazonS3/latest/userguide/conditional-writes.html).

The run audit records expected and present market windows, collection
attempts, successful and failed market counts, and per-market fetched,
validated, and written counts. A market is successful when it has either a
validated checkpoint or a confirmed write. `SUCCESS` requires every expected
market window, `PARTIAL_SUCCESS` indicates some are present, and `FAILED`
indicates none are confirmed or setup failed. Both incomplete statuses fail
the workflow. Independent markets still run after a market-specific failure.
Category or channel request failure leaves the affected market unwritten.
An S3 checkpoint read or list failure blocks collection for that market
until a rerun can check it safely. An S3 write failure records the stage
and leaves validated and written counts separate. If the run stops or its
audit upload fails, confirmed snapshots remain available as checkpoints.
An audit upload failure fails the workflow and logs the run ID.
A same-window rerun checks completed markets and collects eligible gaps.

### Validation, freshness, and historical gaps

Raw snapshots require nonempty items with unique video IDs and ranks,
snippet and statistics objects, a consistent UTC timestamp and date, and
a consistent region. Recognized statistics are checked when present.
Schema 1.0 metadata must agree with the items. The reader also accepts
older partitioned snapshots without a schema version. Malformed objects
are excluded and logged with their source key, observation time, and reason
under `audit/quarantine/` where permissions permit. The source remains in S3.
Validation errors for incoming data appear in the run audit before raw upload.

A valid 98- or 99-record snapshot counts as present. The Data Health artifact
reports expected and present market windows and counts below the 100-record
request target separately. Freshness uses the latest validated six-hour
window with every expected market present. The automatic range starts at the
first usable observation and includes closed windows and any observed current
window. Use an explicit range for periods with different market coverage:

```bash
python build_history.py --gaps 2026-08-20T00:00:00Z 2026-08-21T18:00:00Z --regions US,CA,GB,IN
```

YouTube's `mostPopular` endpoint returns current rankings. A missed historical
window can be reported, and derived artifacts can be rebuilt from the raw
snapshots that exist. Collection can recover a missing current window.
See the [YouTube videos.list reference](https://developers.google.com/youtube/data/reference/rest/v3/videos/list).

### Incremental history loading and serving recovery

```bash
python build_history.py --cache history.sqlite
python build_serving_artifacts.py --cache history.sqlite
python build_serving_artifacts.py --full-rebuild
```

The optional SQLite cache reuses validated rows by bucket, object key,
ETag, and validation version. New or changed objects are read and
validated. Each run lists S3 so removed objects are excluded. Historical
loads deduplicate by video, region, and capture timestamp. Lifecycle output
keeps the final observation per video, region, and calendar day.

Serving shares one historical load, one intelligence computation, and one
prediction pass across its six artifacts. The scheduled workflow uses an
uncached build on its ephemeral runner. Analytics and predictions still use
the validated history together because late arrivals can change prior-row,
rolling, and cross-region calculations. A full rebuild bypasses the optional
cache and rewrites the same six serving keys. If the local cache is
unreadable, the cached run fails before publishing and the full rebuild
reads S3 directly.

---

## Automation

GitHub Actions runs the ingestion and serving pipeline on a six-hour schedule.

The workflow performs:

```text
Checkout repository
        ↓
Configure Python
        ↓
Install dependencies
        ↓
Run YouTube ingestion
        ↓
Validate and store snapshots
        ↓
Build TrendAtlas serving artifacts
```

The production workflow can also be triggered manually. It serializes
scheduled and manual runs and builds serving artifacts after successful
ingestion. A separate push and pull request quality gate compiles Python
and runs the offline regression suite without production credentials.

```bash
python -m compileall -q *.py ai analytics ml tests
python -m unittest discover -s tests -v
```

Tests fake the YouTube transport and S3, pin the collection clock and
retry jitter where needed, and exercise the serving builders with synthetic
snapshots. `test_phase9_intelligence.py` remains a separately invoked
live diagnostic.

---

## Technology Stack

| Layer | Technologies |
|---|---|
| **Data Source** | YouTube Data API v3 |
| **Ingestion** | Python |
| **Automation** | GitHub Actions |
| **Storage** | Amazon S3 |
| **Cloud Integration** | AWS, Boto3 |
| **Processing** | Pandas, NumPy |
| **Machine Learning** | scikit-learn |
| **AI Interpretation** | Gemini 2.5 Flash |
| **Dashboard** | Streamlit |
| **Visualization** | Plotly |
| **Configuration** | Environment variables, python-dotenv |
| **Version Control** | Git, GitHub |

---

## Repository Structure

```text
TRENDATLAS/
├── .github/
│   └── workflows/
│       └── youtube_ingestion.yml       # Scheduled ingestion + serving build
│
├── ai/
│   ├── build_fact_package.py           # Structured AI evidence package
│   └── gemini_interpreter.py           # Grounded Gemini interpretation
│
├── analytics/
│   └── historical_intelligence.py      # Historical trend transformations
│
├── assets/
│   └── trendatlas-architecture.png     # Architecture diagram
│
├── ml/
│   ├── build_ml_dataset.py             # ML feature and target construction
│   ├── train_model.py                  # Model training
│   └── evaluate_model.py               # Model evaluation
│
├── models/                             # Trained model artifacts
├── build_history.py                    # Historical dataset construction
├── build_serving_artifacts.py          # Six dashboard serving artifacts
├── dashboard_trend.py                  # Streamlit analytical application
├── fetch_to_s3.py                      # YouTube ingestion → Amazon S3
├── test_phase9_intelligence.py         # Historical-intelligence checks
├── youtube_analysis.ipynb              # Exploratory analysis
├── requirements.txt
└── README.md
```

---

## Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/aasthasheth180-ops/TRENDATLAS.git
cd TRENDATLAS
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Configure environment variables

Create a local `.env` file:

```text
YOUTUBE_API_KEY=
YOUTUBE_REGIONS=US,CA,GB,IN

AWS_ACCESS_KEY_ID=
AWS_SECRET_ACCESS_KEY=
AWS_DEFAULT_REGION=
S3_BUCKET=

GOOGLE_API_KEY=
```

`.env` is excluded by `.gitignore`. Never commit credentials or API keys.

### 5. Start TrendAtlas

```bash
streamlit run dashboard_trend.py
```

---

## Limitations

TrendAtlas should be interpreted within the scope of its collected data.

- Analysis currently covers **US, CA, GB, and IN**.
- Trending status represents scheduled observations rather than continuous monitoring.
- Cross-market findings refer only to the four markets collected by this project.
- Missing metadata enrichment can affect some creator-level analysis.
- Historical and serving datasets continue to evolve as new snapshots are collected.
- Prediction performance reflects the available historical collection window and may change as attention patterns evolve.
- Same-day cross-region predictive features require additional leakage review.
- Model predictions identify statistical patterns and should not be interpreted as causal explanations for why a video trends.
- AI-generated interpretation is constrained by the computed fact package but should still be treated as an explanatory interface over pipeline outputs rather than a source of new measurements.

---

## Engineering Focus

TrendAtlas was built around several engineering concerns that extend beyond dashboard visualization:

- repeatable scheduled ingestion
- immutable historical snapshots
- retry and validation behavior
- duplicate prevention
- partitioned cloud storage
- historical reconstruction
- feature engineering
- temporal model evaluation
- precomputed serving data
- grounded LLM interpretation
- pipeline auditing
- data-health monitoring
- interactive analytical presentation

The project evolved from asking:

> **“What is trending?”**

to:

> **“How does attention move, how long does it survive, where does it travel, and what is likely to happen next?”**

---

## Author

**Aastha Sheth**

Built as an end-to-end data engineering, machine-learning, analytics, and applied-AI portfolio project.
