# Design document

This document describes the system as built in release v1.0.0 (tag `prod`). Where the Milestone 3 design differed from
what shipped, the difference is listed in [Changes from Milestone 3](#changes-from-milestone-3).

## 1. Overview

Workplace Risk Detection helps construction-site safety staff review live or recorded camera footage. A native desktop
client captures frames and streams them to an inference backend. The backend detects and tracks people, protective
equipment (PPE), machinery, vehicles and cones, scores risk in two independent ways, fuses the scores, and returns them.
The client draws the result, and saves every estimate to a local SQLite database so staff can review earlier sessions.

The fused score is an uncalibrated risk signal, not a validated accident probability. See [
`ai-feature.md`](ai-feature.md).

## 2. Architecture

```mermaid
flowchart LR
    SRC["Webcam index or video file"]

    subgraph WS["Workstation: native desktop app (PySide6)"]
        direction TB
        AUTH["Google sign-in + TOTP (app/auth.py)"]
        LM["LiveMonitorTab: overlays, gauges, strip chart"]
        SW["StreamWorker (QThread): OpenCV capture, JPEG encode"]
        RT["RetroactiveDataTab: sessions, histogram, CSV export"]
        EH["EventHistoryStore: single writer thread"]
        DB[("SQLite risk.db, WAL")]
        AUTH --> LM
        SW -->|" frame, scores, rtt "| LM
        LM -->|" record_estimate "| EH
        EH --> DB
        RT -->|" read-only queries "| DB
    end

    subgraph BE["Backend container (Azure Container Apps CPU, or Docker Compose CPU/GPU)"]
        direction TB
        WSS["WebSocket server :5020 (backend.py): decode, validate"]
        RD["RiskDetector"]
        DET["Detector: YOLO26 + ByteTrack, 13-column vectors"]
        DNG[/"DetNG: 4 safety rules"\]
        ST[/"ST-GNN + MotionAnomalyCalibrator"\]
        KF{{"Kalman fusion"}}
        FM["fetch_models.py: downloads missing weights on start"]
        WSS --> RD --> DET
        DET --> DNG
        DET --> ST
        DNG -->|" rule score "| KF
        ST -->|" learned score "| KF
    end

    GOOG["Google OAuth"]
    VOL[/"Model files: ppe_50ep.pt, stgnn.pth, calib.npz"/]
    GHR[("GitHub Release models-v2")]
    ENVF[/"Environment: MODEL_REPO, MODEL_RELEASE_TAG, MODELS_DIR, MODEL_FILES"/]
    SRC --> SW
    AUTH <-->|" HTTPS "| GOOG
    SW <-->|" wss://host (TLS) or ws://localhost:5020: JPEG up, pickled scores down "| WSS
    GHR -->|" HTTPS "| FM
    FM --> VOL
    VOL -.->|" load at connect "| RD
    ENVF -.-> BE
```

Two deployable parts:

| Part              | Runs where                                              | Responsibility                                                                             |
|-------------------|---------------------------------------------------------|--------------------------------------------------------------------------------------------|
| Desktop client    | Operator workstation (`python -m app.app`)              | Sign-in, capture, rendering, session history in SQLite, reports and CSV export.            |
| Inference backend | Docker container: Azure Container Apps, or local Docker | WebSocket service on port 5020. Detection, tracking, rule scoring, motion scoring, fusion. |

The deployed topology (CI/CD, Azure, Docker Hub) is in [`deployment.md`](deployment.md).

## 3. Components

| Component                          | File                         | What it does                                                                                                                                             |
|------------------------------------|------------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------|
| WebSocket service                  | `../backend/backend.py`      | Accepts one connection per camera, decodes JPEG/PNG (binary or base64), builds a detector per connection, replies with one pickled dictionary per frame. |
| Model fetcher                      | `../backend/fetch_models.py` | On container start, downloads any missing model files from a GitHub Release. Verifies `SHA256SUMS` when the release has one.                             |
| `RiskDetector`                     | `../modules/risk.py`         | Ties the pipeline together and keeps a sliding window of the last 5 frames per stream.                                                                   |
| `Detector`                         | `../modules/Detector.py`     | YOLO26 detection, ByteTrack tracking, PPE-to-person matching, 13-column feature vectors.                                                                 |
| `DetNG`                            | `../modules/detng.py`        | Four deterministic safety rules combined into one rule score.                                                                                            |
| `STGNN`, `MotionAnomalyCalibrator` | `../modules/stgnn.py`        | Forecasts each moving entity's next position and velocity. The calibrator turns forecast error into a 0-1 score.                                         |
| `KalmanFilter`                     | `../modules/kfilter.py`      | Fuses the two scores and returns the fused value, covariance and gain.                                                                                   |
| `StreamWorker`                     | `../app/worker.py`           | Client thread: OpenCV capture, JPEG encoding, WebSocket exchange, error reporting.                                                                       |
| Desktop UI                         | `../app/app.py`              | Live Monitor tab and Retroactive tab. Reads thresholds and defaults from `../app/config.toml`.                                                           |
| Sign-in                            | `../app/auth.py`             | Google OAuth installed-app flow, then TOTP (QR setup on first use).                                                                                      |
| Session store                      | `../app/db.py`               | `EventHistoryStore`: one writer thread, read-only queries for the Retroactive tab.                                                                       |

Module contracts (feature columns, window shapes, ID conventions) are in [`SSOT.md`](SSOT.md). When `SSOT.md` and the
code disagree, the code wins.

## 4. Data flow for one frame

1. The client reads a frame, encodes it as JPEG, and sends it over the WebSocket. It waits for the reply before sending
   the next frame.
2. The backend decodes the frame. An undecodable message returns `{"error": ...}` and the connection stays open.
3. `Detector` runs YOLO26, tracks people, machinery and vehicles with ByteTrack, matches PPE boxes to people, and emits
   one 13-column vector per entity.
4. `RiskDetector` appends the frame to a window of the last 5 frames and builds a `(T, N, 13)` tensor with a `(T, N)`
   validity mask.
5. `DetNG` scores the latest frame. The ST-GNN forecasts the last frame from the earlier ones, and the forecast error is
   turned into a calibrated 0-1 score.
6. `KalmanFilter.fuse` combines the two scores. The backend replies with `rule_score`, `model_score`, `fused_score`,
   `model_unavailable_reason` and a `results` block.
7. The client draws boxes, IDs and PPE tags, updates the gauge and chart, and writes the fused score and covariance to
   SQLite.

A frame with no tracked entities returns null scores with reason `no_detections` and the client shows `NO_DETECTIONS`
instead of `0`.

## 5. Interfaces

### WebSocket protocol

- Endpoint: `ws://localhost:5020` locally, `wss://` on Azure. One connection per camera, because tracker and motion
  state live per connection.
- Client to server: one JPEG or PNG per message, raw bytes or base64 text, up to 16 MiB.
- Server to client: one pickled dictionary per frame (pickle protocol 4). Keys: `rule_score`, `model_score`,
  `fused_score`, `model_unavailable_reason`, `results`. On a bad frame the dictionary is
  `{"error": "Expected a JPEG or PNG frame as binary bytes or base64 text"}`.
- Clients must only unpickle replies from a server they trust. Replacing pickle with JSON is listed under future work.

### Feature vector (13 columns)

`[id, person, machine, vehicle, cone, px, py, vx, vy, hh, mask, vest, na]`: track ID, one-hot entity type, centroid,
velocity, three PPE flags, and a flag for entities where PPE does not apply. Column order is a contract: the ST-GNN and
DetNG both depend on it. Details in [`SSOT.md`](SSOT.md).

## 6. Data model

```mermaid
erDiagram
    USERS ||--o{ SESSION: has
    SESSION ||--o{ RISK_ESTIMATE: records

    USERS {
        string id PK
        string email
        string name
        string picture
        string otp
    }
    SESSION {
        string SessionID PK
        string UserID FK
        string Date
    }
    RISK_ESTIMATE {
        string SessionID PK, FK
        string Timestamp PK
        float Score
        float Covariance
    }
```

SQLite runs in WAL mode. All writes go through one writer thread; the Retroactive tab reads on separate connections.
Incidents are not stored. The Retroactive tab derives them from `Score` with a configurable threshold (default 0.65 in
`../app/config.toml`).

## 7. Key design decisions

| Decision                                                  | Reason                                                                                                                                   |
|-----------------------------------------------------------|------------------------------------------------------------------------------------------------------------------------------------------|
| Split into a native client and a remote inference backend | Inference needs heavy dependencies and ideally a GPU. Capture, UI and history stay on the operator's machine.                            |
| Two independent scoring paths, fused                      | Rules are interpretable and need no training. The ST-GNN catches unusual motion that no rule describes. Showing both explains the score. |
| Self-supervised ST-GNN on incident-free footage           | Safety rules and ethics rule out footage of injuries. The model learns normal motion and flags departures from it.                       |
| Fixed 13-column feature vector with a validity mask       | Objects appear and disappear. A mask lets the window hold a variable number of tracks without padding values leaking into scores.        |
| Detector and tracker state per WebSocket connection       | Each camera needs its own track IDs and motion history.                                                                                  |
| Single-writer SQLite in WAL mode                          | Avoids write contention from the UI thread and keeps the Retroactive tab responsive during a live session.                               |
| Weights downloaded from a GitHub Release at start         | Keeps large model files out of git and lets one tag define a consistent set of files.                                                    |
| CPU image on Azure                                        | The Container Apps consumption plan has no GPU. A GPU Compose file is provided for local NVIDIA hosts.                                   |

## 8. Security and privacy design

- Scoring uses object positions, motion and PPE flags only. No faces or identities are stored.
- Sign-in uses Google OAuth plus TOTP. The OAuth client file (`../oauth_secret.json`) is read from disk and is never
  committed. Pipeline credentials are GitHub Secrets.
- The TOTP secret is stored in the local `USERS.otp` column of `risk.db` without encryption. Anyone with access to that
  file can read it.
- There is no role model. Any account that completes sign-in has the same rights (see NFR-22 in [
  `requirements.md`](requirements.md)).
- The backend has no authentication of its own. Anyone who knows the WebSocket address can send frames to it.

## 9. Diagram sources

As-built diagrams in [`diagrams`](diagrams):

| File                | Shows                                                     |
|---------------------|-----------------------------------------------------------|
| `container.mermaid` | Client and backend containers, as in section 2            |
| `deploy.mermaid`    | CI/CD and the Azure deployment (see `deployment.md`)      |
| `sequence.mermaid`  | One live session from Start Session to the saved estimate |
| `erd.mermaid`       | Session store entities                                    |

The remaining files in `diagrams` (`client_class.mmd`, `srv_class.mmd`, `data_class.mmd`, `sd01-sd03.mermaid`,
`monitor_state.mermaid`, `model_state.mermaid`, `ai_pipeline.mermaid`) are Milestone 3 design artifacts. They describe a
server-side monitoring service with access control, a camera worker, MJPEG streaming and a weekly report service that
were not built in this form. Treat them as design history.

## Changes from Milestone 3

| Milestone 3 design                                          | As built                                                                            | Reason                                                                                                              |
|-------------------------------------------------------------|-------------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------|
| Server with HTTPS API, MJPEG stream and server-side reports | WebSocket inference service. Rendering and reports live in the desktop client.      | Smaller surface to build and test in one semester.                                                                  |
| Server-side `AccessControl` and password hashes             | Client-side Google sign-in plus TOTP                                                | Avoids storing passwords. Backend authentication is future work.                                                    |
| Single cloud GPU VM with TLS proxy, images in GHCR          | Azure Container Apps (CPU), images in Docker Hub, TLS at the Container Apps ingress | No GPU on the consumption plan, and OIDC login avoids long-lived cloud secrets.                                     |
| Cloud-hosted SQLite and weekly report service               | SQLite on the workstation, reports built in the client                              | Time. Cloud-hosted storage is future work.                                                                          |
| Warning above 0.9                                           | Incident threshold configurable in the Retroactive tab, default 0.65                | With the default weights and variances the fused score cannot exceed about 0.81, so a 0.9 warning would never fire. |
