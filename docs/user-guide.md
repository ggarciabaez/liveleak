# User guide

This guide shows how to complete the three main tasks with the desktop client: start a monitoring session, read the
risk display, and review past sessions.

## 0. Before you start

You need:

- Python 3.12 or newer and [uv](https://docs.astral.sh/uv/) on the workstation.
- A running backend. Either the team's Azure endpoint
  (`wss://ca-workplace-risk-backend.bravepebble-19f7fdb9.northcentralus.azurecontainerapps.io`) or a local one
  (`docker compose up --build`, address `ws://localhost:5020`).
- A Google account that is allowed to sign in, and the Google OAuth client file `../oauth_secret.json` in the folder you
  launch the app from. The file is not in the repository. Ask the team for it.
- An authenticator app (Google Authenticator, Authy, 1Password and similar) on your phone.

Start the client from the repository root:

```sh
uv sync
uv run python -m app.app
```

Defaults (backend address, video source, JPEG quality, incident threshold) are in `../app/config.toml`. Session history
is
saved to `risk.db` in the folder you launched from.

## 1. Sign in

1. Use the sign-in control in the window header. Your browser opens the Google sign-in page.
2. Choose your Google account.
3. **First time only:** a dialog shows a QR code. Scan it with your authenticator app, then type the 6-digit code it
   shows. If the QR code will not scan, click the **?** button to reveal the text key and enter it in the app by hand.
4. **Every later sign-in:** type the current 6-digit code from the authenticator app.

After sign-in your name and photo appear in the header and the **Operator** field shows your account. Without signing
in,
the field reads "Not signed in (Guest)" and **Start Session** shows a "Please sign in" message.

## 2. Start a monitoring session (Live Worksite Monitor tab)

1. Check **WebSocket URI**. Use `ws://localhost:5020` for a local backend or the `wss://` address above for Azure.
2. Set **Video Source**. Type `0` for the webcam, or click **Browse...** and pick a video file.
3. Leave **JPEG Quality** as is unless the connection is slow. Lower values send smaller frames.
4. Click **Start Session**.

The status badge turns to **LIVE MONITORING** and the feed shows boxes, track IDs and PPE tags on each person. On a cold
cloud backend the first frame can take a few minutes because the models are still loading.

## 3. Read the risk display

| Where                        | What it tells you                                                                                                                        |
|------------------------------|------------------------------------------------------------------------------------------------------------------------------------------|
| Big number and gauge         | The fused risk, smoothed with an exponential average. Raw fused value is shown underneath.                                               |
| ST-GNN and DetNG values      | The two sources. **DetNG** is the rule score, **ST-GNN** is the unusual-motion score. Compare them to see which one is driving a change. |
| Active DetNG rule violations | Which safety rules are firing: PPE compliance, proximity, time to collision, cone zone.                                                  |
| Person tag turns red         | That person is missing a hardhat or vest.                                                                                                |
| Status badge                 | `LIVE MONITORING`, `NO_DETECTIONS` (nothing in view, risk shows `---`), `ERROR` (see section 5).                                         |
| Rolling telemetry chart      | Recent smoothed risk against the raw and component scores.                                                                               |
| Kalman Cov                   | The fusion step's covariance. With the default settings it stays constant, so it does not signal per-frame uncertainty.                  |

The **EMA Smoothing** slider trades responsiveness for stability. The score is a risk signal to help you look at the
right
place. It is not a prediction that an accident will happen, so follow your site's safety procedures.

To stop, click **Stop Session**. The session and every estimate are already saved.

## 4. Review earlier sessions (Retroactive tab)

1. Open the **Retroactive** tab. Use **Query Database** to refresh the list.
2. Optionally filter by **User**, **Start Date** and **End Date** to cover the week you want to review.
3. Set **Incident Threshold** (default 0.65). Estimates at or above it count as high-risk spikes.
4. Read the cards for total sessions, samples, peak risk score and high-risk spikes.
5. Click a session in **Recorded Sessions** to see its timeline, with a band showing score plus or minus the square root
   of the covariance, and its high-risk estimate log. The daily histogram shows how many spikes happened each day.
   **Show All Sessions** clears the selection.
6. Click **Export CSV** to save the filtered estimates (session, timestamp, score, covariance) for a spreadsheet or
   report.

Closing and reopening the app keeps your sessions, because they are stored in `risk.db`.

## 5. Troubleshooting

| What you see                                | What to do                                                                                                         |
|---------------------------------------------|--------------------------------------------------------------------------------------------------------------------|
| `ERROR: Failed to open video source`        | Check the path or webcam index. Pick the file with **Browse...**.                                                  |
| `ERROR: Connection failed`                  | The backend is not reachable. Check the address, that the container is running, and your network.                  |
| Status stays on a loading state for minutes | A cold cloud backend is downloading and loading models. Wait, or run the smoke test (`docs/deployment.md`).        |
| `OAuth secret file not found`               | Put `../oauth_secret.json` in the folder you launch the app from, or set `oauth_secret_path` in `app/config.toml`. |
| Sign-in page says access is blocked         | Your Google account must be added as a test user on the OAuth client. Ask the team.                                |
| Authenticator code rejected                 | Check your phone's clock is automatic. Codes are time-based.                                                       |
| Risk shows `---` and status `NO_DETECTIONS` | No people, machinery, vehicles or cones are in view. This is expected for an empty scene.                          |
| Risk looks wrong for the footage            | Lighting, camera angle and PPE visibility affect detection. Treat the score as a prompt to look, not a verdict.    |
