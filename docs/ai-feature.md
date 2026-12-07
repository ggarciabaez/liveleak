# AI feature document

## 1. What the AI does

The system turns video of a worksite into a **risk signal between 0 and 1** that safety staff can watch live and review
later. It does this in four steps, and two of them use machine learning:

| Step                 | Technique                             | Learned?             |
|----------------------|---------------------------------------|----------------------|
| Detect objects       | YOLO26, fine-tuned (`ppe_50ep.pt`)    | Yes, supervised      |
| Track objects        | ByteTrack (`trackers` package)        | No                   |
| Score by rules       | DetNG, four hand-written safety rules | No                   |
| Score unusual motion | ST-GNN plus calibrator                | Yes, self-supervised |
| Fuse                 | Kalman-style weighted fusion          | No                   |

The fused score is a **risk signal for human review**. It has not been validated as the probability of an accident.

```mermaid
flowchart TD
    F["Frame from client"] --> Y["YOLO26: detect people, PPE, machinery, vehicles, cones"]
    Y --> D{"Any tracked entities?"}
    D -->|" No "| N["Reply: null scores, reason no_detections"]
    D -->|" Yes "| T["ByteTrack: stable IDs for people, machinery, vehicles"]
    T --> V["13-column feature vectors, PPE matched to people"]
    V --> W["Window of last 5 frames: features (T,N,13) and validity mask (T,N)"]
    W --> R["DetNG: PPE, proximity, collision time, cone zone"]
    W --> S["ST-GNN: forecast next position and velocity, compute error"]
    S --> C["Calibrator: error to percentile score 0-1"]
    R --> K["Kalman fusion"]
    C --> K
    K --> O["Reply: rule_score, model_score, fused_score, covariance, gain"]
```

## 2. Models and services used

| Component    | Model or method                                                                                                                         | Where it comes from                                                    |
|--------------|-----------------------------------------------------------------------------------------------------------------------------------------|------------------------------------------------------------------------|
| Detector     | YOLO26 (Ultralytics), classes: Hardhat, Mask, NO-Hardhat, NO-Mask, NO-Safety Vest, Person, Safety Cone, Safety Vest, machinery, vehicle | `ppe_50ep.pt`, trained by the team, downloaded from the GitHub Release |
| Tracker      | ByteTrack from the `trackers` package, lost-track buffer 5 s at 30 FPS                                                                  | Library, no training                                                   |
| Rule engine  | `../modules/detng.py`                                                                                                                   | Written by the team                                                    |
| Motion model | ST-GNN: node encoder, radius graph with relative-position messages, two GRU cells, residual motion head                                 | `stgnn.pth`, trained by the team on incident-free footage              |
| Calibrator   | Empirical percentile of normal forecast errors                                                                                          | `calib.npz`, fitted for the matching `stgnn.pth`                       |
| Fusion       | `../modules/kfilter.py`                                                                                                                 | Written by the team                                                    |

No external AI service or API is called at run time. The model files are downloaded once from a GitHub Release
(`models-v2`) when the backend container starts. `stgnn.pth` and `calib.npz` are a matched pair and must always be
released together.

## 3. How each score is produced

**DetNG (rule score).** Four rules, each returning 0 to 1, combined as `1 - exp(-sum(weight * score))` with weights
0.1, 0.25, 0.5 and 0.15:

1. PPE compliance: share of people missing a hardhat or vest (weight 0.1).
2. Proximity: a person close to machinery or a vehicle (weight 0.25).
3. Time to collision: a person and a hazard converging within a short horizon (weight 0.5).
4. Cone zone: a person inside the area marked by three or more cones (weight 0.15).

The engine also reports which rules fired, which the UI shows as rule pills.

**ST-GNN (learned score).** The model sees the previous frames of the window and predicts each moving entity's next
position and velocity. The root-mean-square forecast error is compared with errors measured on normal footage. The
calibrator maps the error to its percentile in that reference set, then rescales the top 5 percent to 0-1, so anything
below the 95th percentile of normal motion scores 0. The score for a frame is the maximum over entities. An optional
exponential smoothing step exists and is off by default.

**Fusion.** `KalmanFilter.fuse` treats the ST-GNN score as the prediction and the rule score as the update. It returns
the fused risk, a covariance and a gain. The client stores the fused score and covariance for every frame and shows the
two source scores so staff can see what drives a change.

## 4. How failure is handled

| Situation                               | Behavior                                                                                                                        |
|-----------------------------------------|---------------------------------------------------------------------------------------------------------------------------------|
| No detections in the frame              | Scores are `null`, reason `no_detections`. The UI shows `NO_DETECTIONS` and `---`, never `0`. The session continues.            |
| Frame cannot be decoded                 | Backend returns `{"error": ...}`. The connection stays open and the next frame works (API tests, smoke test).                   |
| Model files missing                     | Backend refuses to start a detector and raises a clear error naming the missing file (`test_missing_model_file_fails_clearly`). |
| Backend unreachable                     | The client shows `ERROR: Connection failed` and stays usable (Manual 5).                                                        |
| Video source cannot be opened           | The client shows `ERROR: Failed to open video source` (Manual 4).                                                               |
| Too little track history for the ST-GNN | The learned score can come back as 0.0 without an explicit "unavailable" reason. This is a known gap (FR-305).                  |

The system always degrades to showing the rule score and the raw detections. It never blocks the operator's view.

## 5. Evaluation results

What has been measured:

- **Automated tests:** 101 tests pass on CI (see [`testing.md`](testing.md)). They cover feature layout, masking, score
  bounds, calibrator behavior, rule logic and the API.
- **Latency (local, Milestone 4):** 32 ms per frame with PyTorch and 12.5 ms with TensorRT, against a target of p95 <=
  100 ms excluding network time.
- **Manual scenarios:** seven desktop scenarios pass, including a person without PPE (rule pill lights, score rises) and
  an empty scene.

What has **not** been measured, and is therefore not claimed:

- Detection accuracy (mAP, per-class precision and recall) on held-out site footage.
- False-alarm and missed-event rates of the fused score in the field.
- Whether the fused score predicts real incidents.
- Behavior across lighting, camera angles and PPE visibility.

## 6. Known limitations

1. **Constant covariance.** The two variances passed to the Kalman step are fixed constants (0.1 each), and the filter
   does not carry state between frames. The gain (about 0.52) and covariance (about 0.052) are therefore the same on
   every
   frame. The covariance shown in the app tells you the configured trust in each source, not a per-frame uncertainty.
   The fused score is effectively a fixed blend of 48 percent learned and 52 percent rule score.
2. **Score ceiling.** With the default weights the rule score cannot exceed about 0.63, and the fused score cannot
   exceed about 0.81.
3. **Pixel-space rules.** Distance thresholds in DetNG (for example 10 px "safe distance") were written for a synthetic
   0-100 space and are applied to pixel coordinates. Changing camera resolution changes rule behavior. The ST-GNN input
   is normalized by a fixed 1920 px reference.
4. **Short motion memory.** The window is 5 frames, so the ST-GNN sees about 4 frames of history.
5. **Cone identity.** Cones are hashed into 32 px grid cells, so two cones in one cell overwrite each other.
6. **Train/inference consistency.** Position and velocity definitions are part of the model's input contract. Any
   retraining must use the same definitions as the live detector, and the calibrator must be refitted with the model.
7. **No labeled incidents.** The ST-GNN is trained only on incident-free footage, so "unusual" means "unlike the
   training
   footage", not "dangerous".

## 7. Ethical considerations

- **No footage of injuries.** Safety rules and ethics rule out collecting it, so the learned model is self-supervised on
  normal footage only. There is no labeled-injury training path in the code, and none should be added.
- **Privacy.** Scoring uses positions, motion and PPE flags. No face recognition, no identity and no per-person profile.
  Track IDs are temporary numbers. Video frames are not stored by the app; only scores are saved. Operators sign in with
  Google, and that profile data is kept separate from scoring (NFR-21).
- **Bias and coverage.** The detector was fine-tuned on the PPE dataset the team used. It may perform worse for PPE
  types, skin tones, clothing, body sizes, camera angles or lighting that the dataset under-represents. Missed PPE
  detections raise the rule score (a false alarm) and missed people lower it (a missed hazard). These error rates are
  unmeasured.
- **What happens when the AI is wrong.** A false alarm costs a supervisor's attention. A missed event could give false
  reassurance, which is the more serious error. The score is shown with its two sources so staff can judge it, and it
  must not replace site procedures, spotters or physical safeguards.
- **Worker monitoring.** Continuous camera analysis can feel like surveillance. The tool is meant to flag hazards, not
  to rate individual workers, and sites should tell workers when it is in use.
- **Human in the loop.** The system supports review. It does not trigger machine stops or discipline, and those stories
  were dropped on purpose.
