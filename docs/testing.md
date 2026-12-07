# Testing document

## 1. Strategy

| Level                   | What it covers                                                                                                              | Tool                 | Where                                |
|-------------------------|-----------------------------------------------------------------------------------------------------------------------------|----------------------|--------------------------------------|
| Unit and contract tests | DetNG rules, detector utilities, Kalman fusion, ST-GNN, calibrator, module handoffs                                         | pytest               | `tests/*_test.py`                    |
| API / integration tests | Real local WebSocket server with a stub model: valid, base64, malformed, empty and no-detection frames, missing model files | pytest, `websockets` | `../tests/api_test.py`               |
| Smoke test              | Running backend (local or Azure): connect, valid frame, bad frame, still works afterwards                                   | Python script        | `../tests/smoke.py`                  |
| Manual end-to-end       | Desktop client against a running backend: seven scenarios                                                                   | Checklist            | [`manual-tests.md`](manual-tests.md) |
| Static checks           | Lint for tests, type check for the backend                                                                                  | Ruff, mypy           | CI                                   |
| Acceptance              | Outside users completing the main scenarios                                                                                 | Observed sessions    | Section 5 below                      |

There are no automated GUI tests. The desktop client is verified by the manual scenarios. API and unit tests run without
a
GPU or model weights, which is what lets CI run them on a plain runner.

## 2. How to run each kind

```sh
uv sync
uv run pytest -q                                                   # all unit, contract and API tests
uv run pytest --cov=modules --cov-branch --cov-report=term-missing # with line and branch coverage
uv run --no-project --with ruff ruff check --isolated tests        # lint (same as CI)
uv run --no-project mypy backend/backend.py                        # type check (same as CI)
```

Smoke test against a backend that is already running:

```sh
python tests/smoke.py                                    # local, ws://localhost:5020
python tests/smoke.py --uri wss://<container-app-host>   # Azure deployment
```

The first reply can take minutes on a cold container because the models load on the first connection, so the default
per-reply timeout is 180 seconds. Exit code 0 means pass. `../test.sh` runs the unit tests, lint, type check and smoke
test in order.

Manual scenarios: start the backend (`docker compose up --build`) and the desktop client (`uv run python -m app.app`),
then
follow [`manual-tests.md`](manual-tests.md).

## 3. Latest results

### CI on `main` (GitHub Actions)

| Check              | Result                                                        |
|--------------------|---------------------------------------------------------------|
| Unit and API tests | 101 passed, 0 failed (CI run #24 on `main`, commit `792d017`) |
| Lint (Ruff)        | Passed                                                        |
| Type check (mypy)  | Passed                                                        |
| Line coverage      | 62.18% (342 of 550 lines) of the `modules` package            |

The coverage result for every run is shown in the *Unit tests* step of the CI workflow's `test` job.

### Coverage by module (line and branch)

Measured on the submitted code with `uv run pytest --cov=modules --cov-branch --cov-report=xml`.

| Module                                           | Line coverage      | Branch coverage       | Notes                                                                             |
|--------------------------------------------------|--------------------|-----------------------|-----------------------------------------------------------------------------------|
| `../modules/detng.py`                            | 95.0%              | 84.2% (32 of 38)      | Rule engine                                                                       |
| `../modules/stgnn.py`                            | 79.2%              | 75.8% (50 of 66)      | Motion model and calibrator                                                       |
| `../modules/kfilter.py`                          | 70.6%              | 25.0% (1 of 4)        | Uncovered lines are the `__main__` demo block, not fusion logic                   |
| `../modules/Detector.py`                         | 34.4%              | 16.7% (6 of 36)       | Needs YOLO weights; only the PPE matching helpers are unit tested                 |
| `../modules/risk.py`                             | 18.2%              | 0.0% (0 of 18)        | Wires the pipeline together; exercised by the manual scenarios and the smoke test |
| **All modules**                                  | **62.2%**          | **54.9% (89 of 162)** |                                                                                   |
| **Core scoring modules** (DetNG, ST-GNN, Kalman) | 84.4% (282 of 334) | **76.9% (83 of 108)** | Meets the 70% branch target                                                       |

> **Definition of "core modules".** The team treats the three scoring modules (DetNG, ST-GNN, Kalman fusion) as the core
> because they hold the project's decision logic and can be tested without model weights. They meet the 70% branch
> target
> at 76.9%. `Detector.py` and `risk.py` are integration code that needs real weights and a GPU-class detector; they are
> below 70% and are covered by manual and smoke testing instead. Raising them (by mocking YOLO output) is future work.
> CI currently reports line coverage only. Adding `--cov-branch` to the pytest step makes CI report branch coverage too.

### Manual and smoke tests

| Check                         | Result                                                                                                                              |
|-------------------------------|-------------------------------------------------------------------------------------------------------------------------------------|
| Manual desktop scenarios 1-7  | All seven passed in Milestone 4                                                                                                     |
| Cross-device functional check | A team member ran the app on a Windows PC with an NVIDIA GPU (commit `1c9da49`) and it worked                                       |
| Azure smoke test              | Passed manually against the deployed backend over WSS: connect, valid frame, invalid frame rejected, still working. Run outside CI. |
| Local latency                 | 32 ms (PyTorch), 12.5 ms (TensorRT); target p95 <= 100 ms excluding network                                                         |

### Not measured

Final latency percentiles on the cloud deployment, detection accuracy on held-out footage, false-alarm and missed-event
rates, and a secret-scan with a dedicated tool. A pattern search of the working tree and commit history for private
keys,
OAuth client secrets and tokens found none.

## 4. Test strategy for features added since Milestone 4

| Feature added                 | Unit tests                                  | Integration test             | End-to-end                    |
|-------------------------------|---------------------------------------------|------------------------------|-------------------------------|
| Calibrator upper-tail scoring | `../tests/stgnn_test.py` (calibrator tests) | Pipeline handoff test        | Manual 1-2                    |
| Google sign-in and TOTP       | None (needs a live Google account)          | None                         | Manual (sign-in at app start) |
| Azure deployment and CD       | n/a                                         | `../tests/smoke.py` over WSS | Manual smoke test             |

Sign-in is the one feature without automated tests. This is a known gap.

## 5. Acceptance testing

**Acceptance criteria.** An observer records each outcome without helping.

| Task | Journey                                                                                         | Pass when                                                   |
|------|-------------------------------------------------------------------------------------------------|-------------------------------------------------------------|
| T1   | Sign in, point the client at the backend, choose a video, start a session                       | Status shows LIVE MONITORING and boxes appear, with no help |
| T2   | Read the dashboard: current risk, which source (rules or motion) drives it, the uncertainty     | All three answered correctly within 10 seconds (NFR-41)     |
| T3   | Stop the session, open the Retroactive tab, find the session, read the incident log, export CSV | Session found, incident count read, CSV file saved          |

**Results.** One row per outside participant. Record the real outcome, including failures.

| # | Participant (role, no names needed) | Date | Device / backend | T1 | T2 (seconds) | T3 | Problems hit | What we changed afterwards |
|---|-------------------------------------|------|------------------|----|--------------|----|--------------|----------------------------|
| 1 |                                     |      |                  |    |              |    |              |                            |
| 2 |                                     |      |                  |    |              |    |              |                            |
| 3 |                                     |      |                  |    |              |    |              |                            |

## 6. Final traceability matrix

Every requirement links to an automated test, a manual scenario, or both. Gaps are written in the last column rather
than hidden.

| Requirement | Automated test                                                                                                                            | Manual scenario  | Result / gap                                                      |
|-------------|-------------------------------------------------------------------------------------------------------------------------------------------|------------------|-------------------------------------------------------------------|
| FR-101      | `api_test::test_valid_frame_returns_scores`, `smoke.py`                                                                                   | 1                | Pass                                                              |
| FR-102      | `detutils_test::test_class_table_matches_constants`, `test_match_ppe_assigns_by_box_containment`                                          | 1, 2             | Pass. Accuracy on held-out footage not measured                   |
| FR-103      | `api_test::test_valid_frame_returns_scores`                                                                                               | 1                | Pass                                                              |
| FR-104      | `api_test::test_frame_without_detections_reports_reason`                                                                                  | 3                | Pass. Cloud covered by smoke test only                            |
| FR-201      | `stgnn_test::test_forward_rejects_id_change_within_a_slot`, `test_forward_rejects_duplicate_ids_across_slots`                             | 1                | Pass. Recovery after ID breaks not tested                         |
| FR-202      | `stgnn_test::test_late_appearance_equals_fresh_start`, `test_empty_middle_frame_is_skipped`                                               | 1                | Pass                                                              |
| FR-203      | `stgnn_test::test_window_error_matches_manual_rmse`                                                                                       | 1                | Pass. Live velocity accuracy not measured                         |
| FR-204      | `detng_test::test_gen_valid_feature_one_hot_and_shape`, `test_gen_valid_feature_ppe_bitmask`, `stgnn_test::test_forward_shape_and_finite` | 1                | Pass                                                              |
| FR-301      | `stgnn_test::test_window_error_one_value_per_entity_present_in_last_two_frames`, `test_window_error_is_zero_when_target_equals_forecast`  | 1                | Pass. Field accuracy not measured                                 |
| FR-302      | `stgnn_test::test_calibrator_score_monotonic_and_bounded`, `test_calibrator_score_of_many_errors_is_the_max`                              | 1                | Pass                                                              |
| FR-303      | `detng_test::test_ppe_compliance_*`, `test_proximity_*`, `test_ttc_converging_scores_positive_diverging_zero`, `test_cone_zone_*`         | 2                | Pass                                                              |
| FR-304      | `kfilter_test::test_fused_lies_between_inputs`, `pipeline_test::test_detng_to_kalman_handoff`                                             | 1                | Pass                                                              |
| FR-305      | `api_test::test_frame_without_detections_reports_reason`                                                                                  | 3                | Partly: sparse history can return 0.0 with no reason              |
| FR-401      | None (UI)                                                                                                                                 | 1                | Pass (manual)                                                     |
| FR-402      | `detng_test::test_ppe_compliance_no_ppe_is_one`, `test_ppe_compliance_full_ppe_is_zero`                                                   | 2                | Pass                                                              |
| FR-403      | None (UI)                                                                                                                                 | 1                | Partly: no role model                                             |
| FR-404      | None (UI)                                                                                                                                 | 1                | Pass (manual)                                                     |
| FR-405      | None (UI and SQLite)                                                                                                                      | 6, 7             | Pass (manual)                                                     |
| FR-406      | None (UI and SQLite)                                                                                                                      | 6                | Pass (manual)                                                     |
| NFR-11      | Latency measurement, Milestone 4                                                                                                          | n/a              | Pass: 32 ms and 12.5 ms vs 100 ms target                          |
| NFR-12      | n/a                                                                                                                                       | n/a              | Dropped (see `requirements.md`)                                   |
| NFR-21      | None                                                                                                                                      | n/a              | Met by design: scoring inputs are scene features only. Not tested |
| NFR-22      | None                                                                                                                                      | Sign-in at start | Partly: sign-in only, no roles                                    |
| NFR-31      | None                                                                                                                                      | 4, 5             | Partly: failure messages verified, stall detection not tested     |
| NFR-32      | n/a (container restart policy)                                                                                                            | n/a              | Partly: client auto-recovery not tested                           |
| NFR-41      | n/a                                                                                                                                       | Acceptance T2    | See acceptance table                                              |
| NFR-42      | None (UI)                                                                                                                                 | 1, 2             | Pass (manual)                                                     |
| NFR-43      | `kfilter_test::test_posterior_variance_shrinks`                                                                                           | 6                | Pass. Covariance is constant by design, see `ai-feature.md`       |
| NFR-44      | None (UI)                                                                                                                                 | 6                | Pass (manual)                                                     |
