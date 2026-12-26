# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A standalone Python 3.14 service and CLI suite that reads construction-drawing PDFs and scans:

1. **Title-block / metadata extraction** (production): Azure OpenAI vision agent, then deterministic cleaning, then Echo-ready workbooks.
2. **Symbol takeoff** (bench): vector candidates plus an agent that checks numbered marks.
3. **2D → 3D floor plans** (`model3d/`): deterministic vector geometry, no Azure by default.

It is a drop-in replacement for edde-api's server, called by the `echo-data-wizard` desktop app. It imports nothing from the sibling `..\edde-api`; only comparison tools (`bench/`, some `scripts/`) read test drawings there (`EDDE_REFERENCE_ROOT`).

## Commands

Run from this folder with its venv, `vedde-agentic\` (exclude it from searches: it is large). `README.md` has the full command list with options.

```powershell
# setup
py -3.14 -m venv vedde-agentic
vedde-agentic\Scripts\python.exe -m pip install -r requirements-dev.txt   # requirements.txt = what Docker installs
copy .env.example .env
vedde-agentic\Scripts\python.exe scripts\port_edde.py --source ..\edde-api --data   # gitignored run-time data, once

# tests (offline, no Azure)
vedde-agentic\Scripts\python.exe -m pytest
vedde-agentic\Scripts\python.exe -m pytest tests\test_vision_extract.py
vedde-agentic\Scripts\python.exe -m pytest tests\test_standalone.py::test_config_no_longer_knows_edde_api

# server (needs EDDE_API_TOKEN, 16+ characters)
vedde-agentic\Scripts\python.exe -m uvicorn edde_server.app:get_app --factory --port 8001

# extraction: LIVE, costs money
vedde-agentic\Scripts\python.exe extract\run_extract.py --name <name> [--uids UHN-000015] [--random 12 --seed 7]
# rebuild workbooks from a run's stored answers after a rule change: no Azure, writes <run>_reclean
vedde-agentic\Scripts\python.exe extract\run_extract.py --reclean runs\<run> --name <name>
# did a change help? (no Azure)
vedde-agentic\Scripts\python.exe extract\compare_runs.py runs\<old> runs\<new>
vedde-agentic\Scripts\python.exe extract\score_echo.py runs\<run> --misses

# 3D: no Azure
vedde-agentic\Scripts\python.exe model3d\build_sheet.py <PDF>                       # -> drawings_2d_3d/
vedde-agentic\Scripts\python.exe model3d\pipeline.py <JOB FOLDER> --out runs\<name> --workers 4   # resumable
```

No linter or formatter is configured. The test files split cleanly into groups that can run at the same time: `test_engine_*`, the 3D ones (`test_model3d_*`, `test_vision_model3d*`, `test_vision_find_view`), the server ones (`test_edde_server_*`, `test_vision_server_*`, `test_cloud_sync_*`), and the rest. Give each process its own `--basetemp`.

For a cleaning or classification rule change, use `--reclean` on an existing run and compare, rather than paying for a new live run.

## Architecture

### A production wave

`edde_server/` (FastAPI, batches in `edde_jobs/`) spawns `edde_server_entry.py` as a subprocess for each wave. The two talk through a **contract the server and wizard depend on**, described in the entry's docstring: input through `EDDE_INPUT_DIR` / `EDDE_CONFIG_INI` / `EDDE_ROW_SINK`, progress as exact stdout lines (`[i/N] Processing: ...`, `Completed in X seconds`), rows appended to `rows.jsonl`. `tests/fixtures/fake_edde.py` is the reference. State in `<work folder>/.edde_vision/` lets a wave resume without sending a drawing to Azure again.

`extract/run_extract.py` is the CLI over the same extraction code. It does not queue cloud documents; only server waves do.

### Extraction: the agent reads, code cleans

- `page_source.py` / `sheet_kind.py`: one page behind one interface (view ↔ PDF coordinates, rotation); searchable, scan or raster.
- `agent/loop.py`: tool-calling session using `tools/` (overview with an A–J × 1–10 grid, tiles, CAD layers, text regions). `agent/client.py` makes the calls.
- `extract/evidence.py`: every value is checked against the PDF's text layer (`printed` / `not_printed` / `image_only` / `empty`).
- `extract/clean.py` + `field_corrections.py` + `echo_rules.py`: dates, revisions, site, authors, using org lists from baseline-cad-api.
- `extract/classification.py` → `vision_engine/`: Disciplines and Buildings (scikit-learn models in `lib/` plus locked rules). It also runs the Document Intelligence calls for scans.
- `extract/summary_check.py` / `summary_claims.py`: the Summary may state only what the sheet prints.
- `extract/jobwide.py`: consistency across a job's sheets. `extract/workbooks.py`: raw and cleaned Excel.
- `extract/cloud_docs.py` + `mongodb_utils.py` + `cloud_sync/`: queue EDDE-shaped documents for baseline-cad-api when `[CLOUD_SYNC_SETTINGS] enable_cloud_sync = 1`.

The default model is `gpt-5.6-luna` on the Responses API; `gpt-5.6-terra` is used only where luna left a gap.

### 2D → 3D

`build_sheet.py` finds every floor plan on a sheet (`views`), settles its scale (`calibrate`, `sheet_scale`, `floor_scale`), builds geometry (`walls`, `openings`, `rooms`, `heights`, `fire`), exports (`export`, `ifc_export`, `ifc_check`) and grades it (`quality`). `levels.py` and `stack.py` give floors their elevations and stack them, only where grid lines or columns place them for sure. `pipeline.py` runs whole jobs, and runs inside waves and `run_extract` when `config.ini` has `[MODEL3D] enabled = 1` (off by default).

## Rules that hold across the code

- **Only `agent/client.py` calls Azure OpenAI**, so the ledger and the spending caps (`EDDE_VISION_MAX_CAD_PER_PAGE`, `EDDE_VISION_MAX_CAD_TOTAL`) see every call. A model missing from `config.MODEL_RATES` needs its rates in `.env`, or the client refuses to start.
- **The drawing decides.** Printed values beat Echo's records and stored org lists; do not fill in a value the sheet does not print.
- **3D shows what the drawing says**; it is never presented as a code check.
- **Nothing imports from outside this folder** (`tests/test_standalone.py`). Scripts put this folder on `sys.path` and then `import config`.
- **Python only:** no Node, npm or bundled JS that needs Node to rebuild.
- Tests must not reach Azure: `tests/conftest.py` makes Document Intelligence calls fail unless a test patches them.

## Code copied from edde-api

`vision_engine/PORTED.md` lists what was copied, and every local change with its reason.

- **`vision_engine/`** can be re-synced with `scripts/port_engine.py`, which overwrites every file except those in its `VISION_CHANGED`. If you edit another engine file, add it there and to `PORTED.md`, or a re-sync loses the change.
- **`edde_server/`, `cloud_sync/`, `mongodb_utils.py`, `field_corrections.py`, `azure_*.py`** and others were a one-time fork through `scripts/port_edde.py`. Record local changes in that script's `VISION_CHANGED` too: `--force` overwrites the rest.

## Configuration and deployment

- `.env`: Azure deployment and keys, caps, `EDDE_API_TOKEN`, `CLOUD_SYNC_API_TOKEN`. Shell variables win over `.env`. `EDDE_VISION_*` switches are documented in `edde_server_entry.py` and the README.
- `config.ini` (gitignored): engine, field-correction, server, cloud-sync and 3D settings. Keep `config.example.ini` in step when adding or removing a setting. A non-empty cloud-sync `authorization_header` overrides the `.env` token, so leave it blank.
- `.dockerignore` is an allowlist: a new folder the service needs must be added there **and** as a `COPY` in the `Dockerfile`. Models, `config.ini`, `credentials.json` and `.env` are mounted, not baked in.
- `docker-compose.server.yml` keeps edde-api's service name, container name and port.

## Learning notes

`learning/` holds numbered notes with the reason and measurements behind each change; `learning/README.md` is the index. Code comments and the README cite them as `learning/NN`. Start with `38-system-design-architecture.md`, `07-code-map.md` and `39-code-architecture-deep-dive.md`, and read the cited note before changing a rule: many odd-looking rules come from measured failures.
