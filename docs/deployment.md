# Deployment guide

## 1. What is deployed

| Part                          | Where it runs                                                                | Notes                                                                              |
|-------------------------------|------------------------------------------------------------------------------|------------------------------------------------------------------------------------|
| Inference backend (CPU image) | Azure Container Apps, app `ca-workplace-risk-backend`, resource group `base` | WebSocket service on port 5020. TLS is terminated by the Container Apps ingress.   |
| Container image               | Docker Hub, `workplace-risk`, tags `<commit-sha>-cpu` and `latest-cpu`       | Built by the CD workflow from the same `../Dockerfile` used locally.               |
| Model files                   | GitHub Release `models-v2` (`ppe_50ep.pt`, `stgnn.pth`, `calib.npz`)         | Downloaded by the container at start. Not stored in git or in the image.           |
| Desktop client + SQLite       | Operator workstation                                                         | Connects to the backend over `wss://`. Session history stays in a local `risk.db`. |

**Live endpoint:** `wss://ca-workplace-risk-backend.bravepebble-19f7fdb9.northcentralus.azurecontainerapps.io`

This is a WebSocket inference endpoint, not a web page. It is used by the desktop client, and checked with the smoke
test
in section 5.

```mermaid
flowchart LR
    DEV["Developer: git push, pull request"]

    subgraph GH["GitHub"]
        REPO["Repository: code, docs, tag prod, release v1.0.0"]
        subgraph PIPE["GitHub Actions"]
            CI["CI: ruff, pytest with coverage, mypy"]
            CD["CD: runs after CI succeeds on main"]
        end
        SEC[/"GitHub Secrets: DOCKERHUB_USERNAME, DOCKERHUB_TOKEN, AZURE_CLIENT_ID, AZURE_TENANT_ID, AZURE_SUBSCRIPTION_ID"/]
        REL[("Release models-v2: ppe_50ep.pt, stgnn.pth, calib.npz")]
    end

    HUB[("Docker Hub: workplace-risk, tags SHA-cpu and latest-cpu")]

    subgraph AZ["Azure"]
        OIDC["Azure login via OIDC (no stored password)"]
        subgraph CAE["Container Apps: ca-workplace-risk-backend, resource group base"]
            ING["Ingress: TLS termination, wss on 443"]
            CTR["Backend container, CPU image, WebSocket :5020"]
        end
    end

    subgraph WKS["Operator workstation"]
        APP["Native Qt desktop client"]
        SQL[("Local SQLite risk.db")]
    end

    DEV -->|" push or merge to main "| REPO
    REPO --> CI
    CI -->|" success "| CD
    SEC -.-> CD
    CD -->|" build and push image "| HUB
    CD -->|" az containerapp update, image SHA-cpu "| OIDC
    OIDC --> CAE
    HUB -->|" image pull "| CTR
    REL -->|" download weights at container start "| CTR
    APP <-->|" wss: JPEG frames up, scores down "| ING
    ING --> CTR
    APP --> SQL
```

## 2. CI/CD pipeline: from commit to production

| Stage              | Trigger                            | What happens                                                                                                                        | File                          |
|--------------------|------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------|-------------------------------|
| CI: lint           | Pull request, push to `main`       | Ruff on `../tests`                                                                                                                  | `../.github/workflows/ci.yml` |
| CI: test           | Pull request, push to `main`       | Installs CPU PyTorch and test dependencies, runs pytest with coverage, runs mypy on `../backend/backend.py`, uploads `coverage.xml` | `../.github/workflows/ci.yml` |
| CD: build and push | CI finished with success on `main` | Checks out the exact commit that passed CI, builds the CPU image, pushes `<sha>-cpu` and `latest-cpu` to Docker Hub                 | `../.github/workflows/cd.yml` |
| CD: deploy         | Same job                           | Logs in to Azure with OIDC, runs `az containerapp update` with the new image and the model release tag                              | `../.github/workflows/cd.yml` |

A merge to `main` that fails CI never deploys, because CD only starts when CI succeeds. The pipeline publishes the same
`../Dockerfile` that developers build locally.

## 3. Configuration

### Environment variables (names only)

| Variable            | Used by           | Purpose                                                           |
|---------------------|-------------------|-------------------------------------------------------------------|
| `MODEL_REPO`        | `fetch_models.py` | GitHub `owner/repo` that hosts the model release (must be public) |
| `MODEL_RELEASE_TAG` | `fetch_models.py` | Release tag to download from. Current value: `models-v2`          |
| `MODELS_DIR`        | backend           | Directory the container reads model files from (`/models`)        |
| `MODEL_FILES`       | backend, fetcher  | Comma-separated model file names, in load order                   |
| `MODEL_BASE_URL`    | `fetch_models.py` | Optional. Overrides the release download URL                      |

Docker build argument: `DEVICE` (`cpu` or `gpu`). Azure uses `cpu` because the Container Apps consumption plan has no
GPU.

### Secrets and variables (names only, values never in the repo)

| Name                    | Kind                          | Used for                                                      |
|-------------------------|-------------------------------|---------------------------------------------------------------|
| `DOCKERHUB_USERNAME`    | GitHub Secret                 | Docker Hub login and image name                               |
| `DOCKERHUB_TOKEN`       | GitHub Secret                 | Docker Hub access token                                       |
| `AZURE_CLIENT_ID`       | GitHub Secret                 | Azure OIDC login                                              |
| `AZURE_TENANT_ID`       | GitHub Secret                 | Azure OIDC login                                              |
| `AZURE_SUBSCRIPTION_ID` | GitHub Secret                 | Azure OIDC login                                              |
| `MODEL_RELEASE_TAG`     | GitHub Variable               | Optional override of the model release (default `models-v2`)  |
| `../oauth_secret.json`  | Local file on the workstation | Google OAuth client for the desktop sign-in. Never committed. |

Azure login uses OIDC, so no Azure password or long-lived key is stored in GitHub.

## 4. How to deploy and roll back

**Deploy.** Merge a pull request into `main`. When CI passes, CD builds, pushes and deploys automatically. Watch the
*CD* workflow in the Actions tab. A successful run ends with the `az containerapp update` step green.

**Redeploy a specific commit.** Open the successful CD run for that commit in the Actions tab and choose *Re-run all
jobs*.

**Roll back the code.** Every deployed image is tagged with its commit SHA, so rolling back is a redeploy of an earlier
tag:

```sh
az containerapp update \
  --name ca-workplace-risk-backend \
  --resource-group base \
  --image docker.io/<dockerhub-user>/workplace-risk:<previous-sha>-cpu
```

Find `<previous-sha>` in the Actions history or in the Docker Hub tag list. Run the smoke test afterwards. Reverting the
bad commit on `main` and letting CD redeploy is the other route, and leaves the repository consistent with production.

**Roll back the models.** Set `MODEL_RELEASE_TAG` to an earlier release tag (GitHub repository variable, then redeploy,
or
`az containerapp update --set-env-vars MODEL_RELEASE_TAG=<tag>`). `stgnn.pth` and `calib.npz` must always come from the
same release.

**Run locally instead.** From the repository root: `docker compose up --build` (CPU) or
`docker compose -f compose.gpu.yaml up --build` (NVIDIA GPU, needs the NVIDIA Container Toolkit). See
[`DOCKER.md`](DOCKER.md) for model-release details.

## 5. Smoke test after every deployment

The backend has no HTTP page, so the health check is a WebSocket exchange. Run it after each deployment:

```sh
python tests/smoke.py --uri wss://ca-workplace-risk-backend.bravepebble-19f7fdb9.northcentralus.azurecontainerapps.io
```

It checks that the server accepts a connection, that a valid frame returns a well-formed score reply, that a malformed
frame returns a clear error, and that the connection still works afterwards. Exit code 0 is a pass. The first reply can
take a few minutes on a cold container while models download and load, which is why the default per-reply timeout is
180 seconds.

For local Docker the compose file also runs a TCP health check on port 5020 every 15 seconds.

## 6. Known limits of this deployment

| Limit                                            | Detail                                                                                              |
|--------------------------------------------------|-----------------------------------------------------------------------------------------------------|
| No browser client                                | The product is a native desktop client. The public endpoint is a WebSocket service.                 |
| Session database is local                        | Session history is SQLite on each workstation, not in the cloud. A cloud database is future work.   |
| Smoke test is a documented script, not a CD step | It is run by hand after deployment. Automating it in CD is future work.                             |
| CPU inference in the cloud                       | No GPU on the consumption plan. Latency numbers in the report are local GPU measurements.           |
| Cold start                                       | A new revision downloads models from GitHub at start, so the first connection can wait for minutes. |
| Backend is unauthenticated                       | Anyone who knows the endpoint can send frames. Authentication is future work.                       |
