# Project instructions

This project is the Smart Parking Occupancy Detection and Alert System.

## Clear and educational explanations

- Explain outputs in simple language that a beginner can understand. Follow the user's preferred language and explain technical terms when first introduced.
- Lead with the direct answer or result, then explain how it works step by step when needed.
- Use concrete examples, preferably related to this parking project, to connect abstract concepts to practical situations. Clearly label illustrative values and hypothetical results.
- Use graphs, diagrams, schemas, or flowcharts when they make relationships or processes easier to understand. Use comparison tables when discussing alternatives.
- Explain why a concept or result matters, what problem it solves, and when the user would use it.
- When relevant, describe advantages, disadvantages, limitations, and tradeoffs. Explain the reason behind a recommendation.
- For code explanations, focus on important parts: their purpose, inputs, outputs, and how they connect. Explain what the code does and why it is needed.
- For completed work, briefly state what changed, why, and how it was checked. Distinguish verified results from assumptions or expected behavior.
- Adapt the depth to the question. Keep simple answers short; do not force a diagram, comparison, or advantages/disadvantages list when it adds no value.
- When the user wants to learn step by step, explain the current concept before introducing more advanced details.

## Architecture & documentation compliance

All team members and agents MUST follow [docs/architecture.adoc](docs/architecture.adoc) (`docs/src/01`–`12`) as the single source of truth before implementing or modifying code:

- **Unified requirements (`R1`–`R18`):** Every feature and test must trace back to `R1`–`R18` in `docs/src/01_introduction_and_goals.adoc`. Core academic scope uses recorded `.mp4` videos (`R1`–`R7`, `R14`–`R18`; `R8`–`R10`, `R12` stream recovery, `R13` are optional future V2 extensions). Do not introduce out-of-scope features (payments, reservations, license plate recognition, or custom HTML/JS frontend).
- **Approved stack & clean structure (no unapproved alternatives):**
  - **Offline DL Evaluation (`models_training/`):** `build_dataset.py` (`frames/` + `empty/` / `not_empty/` + `manifest.json` from `mask.png` or `spots.json` `TC1`), `train.py` (trains `ParkingCNN` on `empty/` & `not_empty/`), and `evaluate.py` (`YOLOPredictor` or `CNNPredictor` `F1 ≥ 0.90` gate) logging to **MLflow** (`--serve-artifacts --artifacts-destination /mlflow/artifacts`) and promoting `@champion`.
  - **Vision Service (`vision_service/`):** Loads `@champion` (`registry.py`) behind `SpotPredictor` (`predictors.py` for `YOLOPredictor`, `cnn_predictor.py` for `CNNPredictor`), reads `.mp4` (`capture.py`), optionally exports annotated `.mp4` (`annotator.py`), and includes pure headless mask/spot helpers (`spot_helpers.py`). Do not put frontend/desktop GUI code inside `vision_service/`.
  - **External Desktop App (`desktop_front_app/`):** Separate CustomTkinter desktop GUI client at repo root (`components/`, `services/`, `sections/`, `state.py`) reusing `vision_service` predictors/annotator/MQTT without duplicating inference logic.
  - **Backend (`backend/` in 3 layers):** `api/` (REST endpoints & Swagger `/docs`, Auth `username`/`password` `R14`), `services/` (`security.py`, `mqtt_worker.py`, `alerts.py` with **Resend** + hysteresis `R5`, `R11`), and `db/` (`session.py`, `models.py`, `repository.py`). Do not add custom HTML/JS frontend, WebSockets, MJPEG, or SSE.
  - **Messaging, DB & Dashboard:** Use **MQTT** (`mosquitto`) as the single backend event bus (`R4`, `R12`), **PostgreSQL** matching `infra/postgres/init.sql` (`video_time_sec` separate from `processed_at` `R6`, unique `spot_id` per parking `R1`, never count `unknown` as `vacant` `R9`), and **Grafana** as the sole dashboard (`R3`, `R7`).
- **Single dependency & deployment workflow:** Manage Python dependencies exclusively via `pyproject.toml` and `uv.lock` (`uv sync` / `uv run`). Do not add separate `requirements.txt` files. Orchestrate runtime services with `docker-compose.yml`.
- **Keep docs and code synchronized:** If an implementation constraint requires changing a port, route, table, or decision (e.g., an ADR in `09_architecture_decisions.adoc`), update the corresponding `.adoc` file in `docs/src/` and run `./docs/build.sh` in the same change.
- **Verify before finishing:** Run `uv run pytest` after code changes and confirm all tests pass.
