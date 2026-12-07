# liveleak: Workplace Risk Detection

Computer-vision safety monitoring for construction sites. A desktop app streams camera or video frames to an inference
backend that detects people, PPE, machinery, vehicles and safety cones, tracks them, and produces a continuously updated
risk estimate. Built by Team Werkzeug for COMP 425 (Software Engineering), final submission.

![Live monitor](docs/images/live-monitor.png)

|                   |                                                                                                                                                                                               |
|-------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| **Live endpoint** | `wss://ca-workplace-risk-backend.bravepebble-19f7fdb9.northcentralus.azurecontainerapps.io` (WebSocket inference service on Azure Container Apps; used by the desktop client, not a web page) |
| **Release**       | [v1.0.0](https://github.com/ggarciabaez/liveleak/releases/tag/prod), git tag `prod`                                                                                                           |
| **Repository**    | https://github.com/ggarciabaez/liveleak                                                                                                                                                       |
| **Instructor**    | Dr. Mohammad Shahab                                                                                                                                                                           |

## What it does

1. **Detect and track.** YOLO26 finds people, PPE (hardhat, mask, vest), machinery, vehicles and cones. ByteTrack keeps
   object IDs across frames.
2. **Score two ways.** `DetNG` evaluates four deterministic safety rules. An ST-GNN forecasts each object's motion, and
   a calibrator turns the forecast error into a 0 to 1 unusual-motion score.
3. **Fuse.** A Kalman-style step combines both scores into one fused risk plus a covariance, so you can see which source
   drives it.
4. **Display and save.** The desktop app draws boxes, IDs and PPE status, shows the live risk, and saves every estimate
   to SQLite. The Retroactive tab reloads past sessions with a timeline, a daily high-risk histogram, an incident log
   and CSV export.

The fused score is an uncalibrated risk signal. It has not been validated as the probability of an accident.

![Retroactive tab](docs/images/retroactive-tab.png)

## Team

| Member         | Area                                                                       |
|----------------|----------------------------------------------------------------------------|
| Gabriel Garcia | Rule engine (DetNG), Kalman fusion, integration, desktop app, SQLite store |
| Ambar Pichardo | ST-GNN and calibrator, PyTorch container                                   |
| Alvin Almonte  | CI/CD, Docker Compose, model delivery, deployment                          |
| Lewdys Aquino  | YOLO detection, UI, diagrams                                               |

## Documentation

| Document                                      | What it covers                                                             |
|-----------------------------------------------|----------------------------------------------------------------------------|
| [Requirements](docs/requirements.md)          | Requirements, status, and what was added, changed or dropped               |
| [Design](docs/design.md)                      | Architecture, components, data model, interfaces, design decisions         |
| [AI feature](docs/ai-feature.md)              | Models, failure handling, evaluation, limitations, ethics                  |
| [Testing](docs/testing.md)                    | Strategy, how to run tests, latest results, acceptance tests, traceability |
| [Deployment](docs/deployment.md)              | Azure setup, CI/CD pipeline, environment variables, deploy and roll back   |
| [User guide](docs/user-guide.md)              | How to sign in, run a session, read the display and review history         |
| [Manual test checklist](docs/manual-tests.md) | The seven desktop scenarios                                                |
| [Docker notes](docs/DOCKER.md)                | Model releases and the WebSocket protocol                                  |
| [Module contracts](docs/SSOT.md)              | Feature vector, window and ID contracts. The code wins if they disagree.   |
| [Diagram sources](docs/diagrams)              | Mermaid sources                                                            |

## Run it

### 1. Backend (Docker)

Requires Docker.

```sh
git clone https://github.com/ggarciabaez/liveleak
cd liveleak
cp .env.example .env
docker compose up --build
```

- There is no web page. The service listens on **`ws://localhost:5020`**.
- On first start it downloads the model files (`ppe_50ep.pt`, `stgnn.pth`, `calib.npz`) from the GitHub Release
  `models-v2` into `./models` and reuses them afterwards. The first connection waits while the models load.
- The default image is CPU. With an NVIDIA GPU and the
  [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
  run `docker compose -f compose.gpu.yaml up --build` instead.
- Stop it with `Ctrl+C`, then `docker compose down`.
- Prefer not to run it yourself? Use the live endpoint above as the **WebSocket URI** in the desktop app.

Configuration is in `.env` (copy of `.env.example`; never committed):

| Variable            | Default                           | Purpose                                                |
|---------------------|-----------------------------------|--------------------------------------------------------|
| `MODEL_REPO`        | `ggarciabaez/liveleak`            | GitHub repo hosting the model release (must be public) |
| `MODEL_RELEASE_TAG` | `models-v2`                       | Release tag to download from                           |
| `MODELS_DIR`        | `/models`                         | Where the container looks for weights                  |
| `MODEL_FILES`       | `ppe_50ep.pt,stgnn.pth,calib.npz` | Files to fetch and load, in this order                 |

### 2. Desktop app

Python 3.12 or newer and [uv](https://docs.astral.sh/uv/).

```sh
uv sync
uv run python -m app.app
```

Sign in with Google and your authenticator app, then in the **Live Worksite Monitor** tab set the WebSocket URI, set the
source to `0` (webcam) or a video file path, and press **Start Session**. Press it again to stop. Open the
**Retroactive** tab to review saved sessions. Sign-in needs the Google OAuth client file `oauth_secret.json` in the
folder
you launch from (it is not in the repo; ask the team). Defaults are in [`app/config.toml`](app/config.toml); estimates
are saved to `risk.db` in the folder you launch from. Step by step instructions: [user guide](../docs/user-guide.md).

## Test it

```sh
uv run pytest -q                                                   # unit, contract and API tests
uv run pytest --cov=modules --cov-branch --cov-report=term-missing # with line and branch coverage
uv run --no-project --with ruff ruff check --isolated tests        # lint (same as CI)
python tests/smoke.py                                              # smoke test, needs a backend running
python tests/smoke.py --uri wss://ca-workplace-risk-backend.bravepebble-19f7fdb9.northcentralus.azurecontainerapps.io
```

- **Unit and contract tests** cover DetNG rules, detector utilities, the Kalman filter, the ST-GNN and calibrator, and
  cross-module handoffs.
- **API tests** (`tests/api_test.py`) start a real local WebSocket server with a stub model, so they need no GPU or
  weights.
- **Smoke test** (`tests/smoke.py`) connects to a running backend, sends a valid frame, sends bad bytes, and checks the
  backend still responds. It exits 0 on pass.
- **CI/CD** (`.github/workflows`) runs lint, tests, coverage and type checks on every pull request and push to `main`.
  A green run on `main` builds the image and deploys it to Azure automatically.
- Results, coverage and the traceability matrix are in [`docs/testing.md`](docs/testing.md). Manual scenarios are in
  [`docs/manual-tests.md`](docs/manual-tests.md).

## Backend protocol

Send one JPEG or PNG per WebSocket message (raw bytes or base64 text, up to 16 MiB), one connection per camera. The
server replies with one pickled dictionary per frame containing `rule_score`, `model_score`, `fused_score`,
`model_unavailable_reason` and a `results` block. Scores are `None` when there are no detections (reason
`no_detections`). An invalid frame returns `{"error": ...}`. Only unpickle replies from a server you trust. Details are
in [`docs/DOCKER.md`](docs/DOCKER.md).

## Project structure

```
.
├── app/                 Desktop app (PySide6)
│   ├── app.py           Live Worksite Monitor and Retroactive tabs
│   ├── auth.py          Google sign-in and TOTP
│   ├── worker.py        Capture + WebSocket streaming thread
│   ├── db.py            SQLite EventHistoryStore (USERS, SESSION, RISK_ESTIMATE)
│   └── config.toml      App defaults
├── backend/             Inference service (runs in Docker)
│   ├── backend.py       WebSocket server and frame validation
│   └── fetch_models.py  Downloads model files from the GitHub Release
├── modules/             Risk pipeline
│   ├── Detector.py      YOLO + ByteTrack, 13-column feature vectors
│   ├── detng.py         Deterministic safety rules
│   ├── stgnn.py         ST-GNN and motion-anomaly calibrator
│   ├── kfilter.py       Kalman fusion
│   └── risk.py          RiskDetector: ties the pipeline together
├── tests/               pytest suite (unit, contract, API) and smoke.py
├── scripts/             Dataset and training tools
├── docs/                Requirements, design, AI feature, testing, deployment, user guide, diagrams
├── Dockerfile           Backend image (cpu or gpu build arg)
├── compose.yaml         Backend service (CPU)
├── compose.gpu.yaml     Backend service (NVIDIA GPU)
├── .env.example         Environment variable template
└── .github/workflows/   CI and CD
```

`sandbox` holds experiments and is not part of the app. Model weights are never committed; they come from the GitHub
Release.
