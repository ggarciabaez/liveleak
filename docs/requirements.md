# Requirements specification

Workplace Risk Detection (COMP 425, Team Werkzeug). This is the Milestone 2 requirements list as it stands at the final
submission (release v1.0.0, tag `prod`). Anything added, changed or dropped since Milestone 2 is marked with the reason
in the change log at the end.

Status values: **Delivered**, **Partly delivered**, **Dropped**. "Manual N" refers to the scenarios in
[`manual-tests.md`](manual-tests.md). Automated tests live in `../tests`. The full requirement-to-test matrix is in
[`testing.md`](testing.md).

## Functional requirements

| ID     | Requirement                                       | Status           | Verified by and remaining gap                                                                                                               |
|--------|---------------------------------------------------|------------------|---------------------------------------------------------------------------------------------------------------------------------------------|
| FR-101 | Accept camera or video input                      | Delivered        | Manual 1. One camera feed or video file per session.                                                                                        |
| FR-102 | Detect people, PPE, machinery, vehicles and cones | Delivered        | Manual 1-2; `../tests/detutils_test.py` (class table, PPE matching). Accuracy on held-out footage is unmeasured.                            |
| FR-103 | Locate detections in the frame                    | Delivered        | Manual 1. Bounding boxes appear around tracked entities.                                                                                    |
| FR-104 | Continue after empty frames                       | Delivered        | `tests/api_test.py::test_frame_without_detections_reports_reason`; Manual 3. Cloud behavior is covered by the manual smoke test only.       |
| FR-201 | Maintain object identities                        | Delivered        | Manual 1; ST-GNN identity checks in `../tests/stgnn_test.py`. Recovery after tracker ID breaks and tracking under occlusion are unverified. |
| FR-202 | Track position over time                          | Delivered        | ST-GNN window and motion-error tests; desktop footage review.                                                                               |
| FR-203 | Derive movement information                       | Delivered        | ST-GNN RMSE tests. Live velocity accuracy is unmeasured.                                                                                    |
| FR-204 | Produce scene feature vectors                     | Delivered        | Feature layout, PPE bitmask and model-shape tests (`../tests/detng_test.py`, `tests/stgnn_test.py`).                                        |
| FR-301 | Identify unusual motion                           | Delivered        | ST-GNN window and motion-error tests. Field accuracy is unverified.                                                                         |
| FR-302 | Produce a learned score between 0 and 1           | Delivered        | Calibrator percentile, maximum-score and score-bounds tests in `../tests/stgnn_test.py`.                                                    |
| FR-303 | Evaluate safety rules independently               | Delivered        | `../tests/detng_test.py` (PPE, hazard proximity, collision risk, restricted area).                                                          |
| FR-304 | Fuse learned and rule-based scores                | Delivered        | `../tests/kfilter_test.py`; `tests/pipeline_test.py::test_detng_to_kalman_handoff`.                                                         |
| FR-305 | Indicate when the learned score is unavailable    | Partly delivered | No detections return a null score with reason `no_detections` (API test, Manual 3). Sparse motion history can return 0.0 with no reason.    |
| FR-401 | Display objects and tracking IDs                  | Delivered        | Manual 1.                                                                                                                                   |
| FR-402 | Display PPE status                                | Delivered        | Manual 2; DetNG PPE tests.                                                                                                                  |
| FR-403 | Display fused risk to authorized users            | Partly delivered | Manual 1 verifies the display. Sign-in is required to start a session. There is no role model, so role enforcement is unverified.           |
| FR-404 | Update risk continuously                          | Delivered        | Manual 1. The live chart and score update as frames are processed.                                                                          |
| FR-405 | Persist risk estimates and incident events        | Delivered        | Manual 6-7 (SQLite persistence). Incidents are derived from saved scores with a threshold (default 0.65).                                   |
| FR-406 | Weekly report with incidents and a histogram      | Delivered        | Manual 6: interactive incident list, daily histogram, CSV export over a weekly date range.                                                  |

## Non-functional requirements

| ID     | Requirement                                              | Status           | Verified by and remaining gap                                                                                                      |
|--------|----------------------------------------------------------|------------------|------------------------------------------------------------------------------------------------------------------------------------|
| NFR-11 | Meet the local inference latency target                  | Delivered        | Target revised in Milestone 3 to GPU p95 <= 100 ms excluding network. Milestone 4 measured 32 ms (PyTorch) and 12.5 ms (TensorRT). |
| NFR-12 | Discard stale frames                                     | Dropped          | See change log. The client is synchronous, so no frame queue builds up.                                                            |
| NFR-21 | Exclude personally identifiable information from scoring | Delivered        | Scoring uses scene features only. Account profile data is handled separately by the desktop app.                                   |
| NFR-22 | Require authentication and role-based access             | Partly delivered | Google sign-in and TOTP are implemented. Role-based access is not: any authenticated account has the same rights.                  |
| NFR-31 | Flag an offline feed within 5 seconds                    | Partly delivered | Manual 4-5 verify failure messages. Stall detection and continuity across feeds are unverified.                                    |
| NFR-32 | Recover inference within 30 seconds                      | Partly delivered | The backend container has a restart policy. Automatic session recovery in the desktop app is unverified.                           |
| NFR-41 | Let users interpret risk within 10 seconds               | Delivered        | The live dashboard is implemented. A timed first-use acceptance test with outside users is recorded in [`testing.md`](testing.md). |
| NFR-42 | Use color and non-color indicators                       | Delivered        | The interface shows numeric scores and text cues next to color.                                                                    |
| NFR-43 | Show covariance and score contributions                  | Delivered        | Kalman variance test; Manual 6. See [`ai-feature.md`](ai-feature.md) for what the covariance does and does not convey.             |
| NFR-44 | Present comprehensible metrics                           | Delivered        | Manual 6 covers analytics and CSV export. Interpretation by new users is covered by the acceptance sessions.                       |

## Change log since Milestone 2

| Change                                           | Type          | Reason                                                                                                                                                                |
|--------------------------------------------------|---------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Smart-vest alert story                           | Dropped       | Needs wearable hardware integration that the team does not have.                                                                                                      |
| Automatic machine emergency-stop story           | Dropped       | Needs integration with machine controls, which is unsafe to prototype in a course project.                                                                            |
| US-02 weekly review for the safety team          | Kept          | Delivered as the Retroactive tab (FR-405, FR-406).                                                                                                                    |
| NFR-11 latency target                            | Changed       | Milestone 3 revised it to GPU p95 <= 100 ms, excluding network time, to match measurable local inference.                                                             |
| NFR-12 discard stale frames                      | Dropped       | The desktop client sends one frame and waits for the reply, so frames cannot queue up and no latest-frame logic was written. Reply time bounds the staleness instead. |
| NFR-22 authentication and role-based access      | Changed       | Authentication (Google sign-in plus TOTP) shipped. Roles did not, so the status is Partly delivered.                                                                  |
| Browser client and cloud-hosted session database | Not delivered | The team shipped a native desktop client with local SQLite history. Listed under future work in the final report.                                                     |
