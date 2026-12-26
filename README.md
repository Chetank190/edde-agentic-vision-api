# edde-vision — agentic drawing bench on Azure

A standalone folder and service (`edde-agentic-vision-api`, Python 3.14): it no longer needs edde-api to run
(EDDE's modules it calls and the EDDE server were copied in once: `scripts/port_edde.py`,
`vision_engine/PORTED.md`). It started as a bench for three questions.
The design notes, the storage map, how every part of the code works (07–13), cascade/kinds (15),
3D auto-view (16), 3D for every view with doors, glass and fixtures (36), quality grades, rooms,
before / after and coverage on real jobs (37), a viewer review and fire separations (40), 2D -> 3D inside
the pipeline with `[MODEL3D]` in config.ini (41), and the measured results (04, 14, 15, 16, 36, 37) are
in `learning/`.

1. **OCR**: does an image-capable model read the title block better than EDDE's Document
   Intelligence custom model?
2. **Takeoff**: can an agent count symbols on a sheet (tiles, PDF layers, vector candidates,
   numbered marks it checks itself)?
3. **2D → 3D**: can a plan view become a wall model at the right scale?

Values must be printed on the sheet, the same rule as EDDE's `field_corrections`: every answer
is checked against the PDF's text layer (`printed` / `not_printed` / `image_only` / `empty`).

## Setup

```powershell
py -3.14 -m venv vedde-agentic
vedde-agentic\Scripts\python.exe -m pip install -r requirements-dev.txt   # requirements.txt = the service only
copy .env.example .env   # then fill it in, never commit it
# once, the run-time data from edde-api (gitignored; a local file that differs is never overwritten):
vedde-agentic\Scripts\python.exe scripts\port_edde.py --source ..\edde-api --data
```

The run-time data lives in this folder (gitignored; mounted in the container): `credentials.json` (Document
Intelligence), `config.ini` (engine settings, the baseline-cad-api token), `lib/*.joblib` (discipline / building
models) and `building_bifurcation/` (sealed client files). The comparison tools (bench/, some scripts/) read EDDE's
test drawings and outputs from `..\edde-api` (`EDDE_REFERENCE_ROOT` points elsewhere); nothing else does.

### Azure portal (trial credit, expires Dec 1, 2026)

- Resource group `rg-edde-vision`.
- Deployed, both Global Standard, version `2026-07-09`, on the Azure OpenAI v1 API
  (`.../openai/v1/`, plain `openai.OpenAI` client, no api-version):
  - `gpt-5.6-terra`: 204K tokens per minute (raised from 60K on 2026-11-19).
  - `gpt-5.6-luna` (deployed 2026-11-19): the cheapest of the 5.6 series, 200K tokens per minute.
  Reasoning effort low, no temperature; 429s back off (Retry-After first) and retry.
- `.env` picks the deployment and the API: **luna on responses since 2026-11-20** (learning/17;
  terra on chat before). A shell variable wins over `.env`, so one run can use the other:
  `$env:AZURE_VISION_DEPLOYMENT="gpt-5.6-terra"; $env:AZURE_VISION_API="chat"`.
  `AZURE_VISION_API=chat` (default) is `/chat/completions`, where gpt-5.6 refuses tools with a
  reasoning effort, so every tool step runs with reasoning off; `responses` is `/responses`, where
  tool steps keep the effort (`store=false`, encrypted reasoning sent back between steps).
- Rates in `config.MODEL_RATES`, CAD per 1M tokens (Azure retail price list, read 2026-11-19):
  terra input 2.81, cached input 0.29, output 16.85; luna exactly a tenth (0.2807, 0.0281,
  1.6845). Uncached input is charged at the input rate, reasoning tokens as output: that matches
  Azure's bill (Cost Management by meter, 2026-11-20: cache writes CA$0.01 of CA$25.18). Until
  2026-11-20 the ledger used the cache-write rate (3.51) and ran about 18 % high, so older CA$
  figures are above the bill by that much. A model not in the table needs
  `AZURE_VISION_CAD_PER_M_*`, or the client refuses to start (the caps would be wrong). Every call
  sends `prompt_cache_key = <run_id>-<page>`.
- Budget and alerts: see "Monitoring" below (set up 2026-11-20; the budget this line used to
  describe did not exist). Alerts only email; the `.env` caps below are what stop spending.
- Do not upgrade to pay-as-you-go; leave the S0 Document Intelligence resource as it is.
- Version upgrade (Foundry: Build → Models → Deployments → `gpt-5.6-terra` → Edit → Model
  version settings): model version `2026-07-09`, upgrade policy "Once the current version
  expires" (`OnceCurrentVersionExpired`), checked 2026-11-19, so the model never changes between
  two runs being compared. "Opt out of automatic model version upgrades" would stop the
  deployment at retirement; "Upgrade once new default version becomes available" swaps it
  silently. The same panel holds the token limit (60K of a 250K quota at the time) and the
  guardrail. `gpt-5.6-luna` was deployed with the same policy and guardrail.
- Keep key auth on (do not disable local auth): the client uses the key in `.env`.

#### Guardrails (new Foundry portal: Build → Guardrails)

`Microsoft.DefaultV2` is the one applied to `gpt-5.6-terra`, and it fits; checked 2026-11-19
(1,608 calls in `runs/`, no filter hit). Its controls: Jailbreak on user input; Hate, Self-harm,
Sexual, Violence at Medium blocking on user input and output; 2 protected-material controls; all
Block. In the new portal "High" is the strictest blocking level, "Low" the loosest.

| Control | Setting | Why |
| --- | --- | --- |
| Hate, Sexual, Violence, Self-harm | Medium, input and output | Images are checked too. Off on output needs Microsoft approval (not on a trial) |
| User prompt attacks (jailbreak) | on | input only |
| Indirect / document attacks | off | reads only text tagged `<documents>`, which edde-vision never sends |
| Protected material, text and code | on | output only |
| PII (preview) | **off** | would redact or block names and initials: the Authors column |
| Groundedness (preview) | off | streaming only; `agent/verify.py` already checks printed text |
| Blocklists | none | |

A blocked prompt is a 400 naming `content_filter` (not retried, the sheet ends `error`); a
blocked answer has `finish_reason` `content_filter`. Both land in the sheet's `audit.jsonl`.

#### Monitoring (Azure portal, set up 2026-11-20)

All email chetank@lucernix.ai. Azure first sends a verification email for the action group's
address; the three metric alerts mail nothing until it is confirmed (the budget and the anomaly
alert do not need it).

**Verification status: not confirmed yet (2026-11-20).** The first link, opened the day after the
action group was created, answered "Verification failed: This verification link is no longer
valid". The link expires, so click it soon after it arrives. To get a new one: Azure portal →
Monitor → Alerts → Action groups → `ag-edde-vision-email` → Edit → Notifications tab → leave the
email row as it is → Save. A new email comes from azure-noreply@microsoft.com (add it to the allow
list so it does not land in spam). Update this line once it is confirmed.

| What | Where in the portal | Fires when | Cost |
| --- | --- | --- | --- |
| Budget `monthly-subscription-200cad` | Subscription → Cost Management → Budgets | actual spend 50 / 80 / 100 % of CA$200 a month (CA$100 / 160 / 200), forecast 100 % | free |
| Cost anomaly `Daily anomaly by resource group` | Subscription → Cost Management → Cost alerts | Azure's daily anomaly detection flags a resource group (until 2027-11-20) | free |
| Metric alert `edde-vision token spike` (sev 2) | Monitor → Alerts → Alert rules, scope `lucernix-edde-vision` | Processed Inference Tokens > 10M in 1 h, checked every 15 min: a runaway loop, a leaked key, or several 167-sheet runs at once (one is about 2.4M) | US$0.10 / month |
| Metric alert `edde-vision rate limited` (sev 3) | same | Azure OpenAI Requests with StatusCode 429 > 50 in 15 min: the tokens-per-minute limit is too low for the work | US$0.10 / month |
| Metric alert `edde-vision errors` (sev 2) | same | Total Errors > 10 in 15 min: guardrail blocks (400 `content_filter`), bad requests after a code change, 408 timeouts, 5xx | US$0.10 / month |

The metric alerts send through action group `ag-edde-vision-email` (rg-edde-vision). The budget
covers the whole subscription, so it also counts `lucernix-ocr` (EDDE's Document Intelligence).
Not set up, on purpose: diagnostic settings to Log Analytics (paid ingestion, and every call is
already in the run's `audit.jsonl`) and Foundry tracing (Application Insights). Recent status codes
seen on the resource: 200, 408, 503 (no 429 since the limits were raised).

#### Data

- Global Standard runs inference in any Azure region; data at rest stays in the resource's
  geography. There is no Canada data zone: a client that needs processing in Canada needs a
  regional Standard deployment in a Canadian region.
- Abuse monitoring is on (only flagged prompts are kept, for Microsoft review); a trial cannot
  opt out. Prompts and images are not used for training; chat completions keep nothing
  (`store` is never sent) and Responses calls send `store=false`.

Caps (`.env`): `EDDE_VISION_MAX_STEPS` (12 tool steps per task), `EDDE_VISION_MAX_CAD_PER_PAGE`
(0.50), `EDDE_VISION_MAX_CAD_TOTAL` (150). A call that would start past a cap is not sent.

## Commands (from this folder)

```powershell
# one image call, prints the reading and its cost (exit 2 = .env not filled)
vedde-agentic\Scripts\python.exe scripts\smoke_azure.py

# labels for edde_api_test from ..\EDDE_DocNumber_Test\manifest.csv -> bench\labels\
vedde-agentic\Scripts\python.exe bench\make_labels.py

# OCR bench; readers: edde_xlsx (no Azure), docintel (LIVE, ~$0.036/page), vision_page, vision_agent
vedde-agentic\Scripts\python.exe bench\run_ocr_bench.py --readers edde_xlsx,docintel
vedde-agentic\Scripts\python.exe bench\run_ocr_bench.py --readers vision_page,vision_agent --uids UHN-000015

# takeoff bench; readers: candidates (no Azure), vision_agent
vedde-agentic\Scripts\python.exe bench\run_takeoff_bench.py --readers candidates

# every floor plan on a sheet -> drawings_2d_3d/<SHEET>_view<N>_1-<scale>/ (2d/ + 3d/), each view at its
# own printed scale, with doors, glass and fixture blocks; drawings_2d_3d/sheets/<SHEET>.json (no Azure; learning/36)
vedde-agentic\Scripts\python.exe model3d\build_sheet.py ..\edde-api\edde_api_test\UHN-000026.pdf ..\edde-api\edde_api_test\UHN-000018.pdf
# whole jobs: how many floor plans they hold and how many build -> runs/<date>-coverage/ (no Azure; learning/37)
vedde-agentic\Scripts\python.exe model3d\coverage.py SO-20260391 SO-20260396 SO-20260397 SO-20260400 --workers 10
# a model against the walls of its own DWG (DXF from ODA File Converter; learning/37 §6)
vedde-agentic\Scripts\python.exe model3d\accuracy.py --model <folder>\3d --dxf <SHEET>.dxf
# one view -> walls_overlay.png, model.glb, viewer.html, report.json (exit 2 = not a vector PDF,
# 3 = scale not confirmed, 4 = no wall polygons in the view: report.json "status": "no_walls");
# --printed-scale 1:N = the view's own scale, --walls-only = no doors / glass / fixtures
vedde-agentic\Scripts\python.exe model3d\build_model.py ..\edde-api\edde_api_test\UHN-000026.pdf --cells D6:F9 --out runs\3d_UHN-000026
# auto-pick one plan view (wall bbox / scale cluster; vision if needed), gate line pairs, optional --check
vedde-agentic\Scripts\python.exe model3d\build_model.py ..\edde-api\edde_api_test\UHN-000026.pdf --auto-view --check --out runs\3d_auto_UHN-000026
# check a built model: metrics always; vision only when metrics look bad (--always-vision / --no-vision)
vedde-agentic\Scripts\python.exe model3d\check_walls.py runs\3d_UHN-000026
# 2D -> 3D for a whole job: every PDF under the folder, each page in its own process, resumable;
# models + 3d_summary.csv (one row per view: what happened, model folder, grade) -> --out (learning/41)
vedde-agentic\Scripts\python.exe model3d\pipeline.py SO-20260400 --out runs\SO-20260400-3d --workers 4
# ... or inside every run: config.ini [MODEL3D] enabled = 1 -> at the end of each EDDE server wave (after its
# rows and workbooks; GET /batches/<id>/download/3d = a zip) and of each run_extract run (<run>/3d);
# run_extract --model3d does it for one run whatever config.ini says
# floor heights from the job's section sheets (LEVEL 3 +23'-0"), and floors stacked into one building
# (<folder>\stacked_3d\<BUILDING>\: glb, viewer, IFC; only where grid lines place them; learning/46); the same
# levels file keeps the scale the job's sections are drawn at, by page size: a plan with nothing of its own to
# measure its printed scale by takes it (HPHA: drawn 1.348x its labels, learning/48)
vedde-agentic\Scripts\python.exe model3d\levels.py SO-20260400 --out runs\SO-20260400-levels.json
vedde-agentic\Scripts\python.exe model3d\build_sheet.py <PDF> --levels runs\SO-20260400-levels.json
vedde-agentic\Scripts\python.exe model3d\stack.py drawings_2d_3d

# EDDE-style workbooks from vision (LIVE, list prices: terra ~CA$0.027, luna ~CA$0.003 a sheet): raw + cleaned + comparison
# with EDDE's own rows. Default route always_agent (full pass on every sheet, learning/17)
vedde-agentic\Scripts\python.exe extract\run_extract.py --name edde_vision_test     # default: 6 UHN sheets
vedde-agentic\Scripts\python.exe extract\run_extract.py --route auto --uids UHN-000015  # cheap-first on searchable (loses revisions)
# luna first (model / API from the shell), terra only when luna leaves Document # or the title blank (learning/17)
$env:AZURE_VISION_DEPLOYMENT="gpt-5.6-luna"; $env:AZURE_VISION_API="responses"
vedde-agentic\Scripts\python.exe extract\run_extract.py --random 167 --seed 1 --save-every 10 --escalate-deployment gpt-5.6-terra --escalate-api chat --name luna_then_terra
# two finished runs of the same sheets, terra only where their cleaned values disagree (learning/17)
vedde-agentic\Scripts\python.exe extract\arbitrate.py runs\<luna chat run> runs\<luna responses run> --dry-run
vedde-agentic\Scripts\python.exe extract\arbitrate.py runs\<luna chat run> runs\<luna responses run> --deployment gpt-5.6-terra --api chat --name luna2_terra
# the 35-sheet hold-out (no rule tuned on it), scored against EDDE's shipped run
vedde-agentic\Scripts\python.exe extract\run_extract.py --random 35 --seed 1 --orgs cn_tower,honeywell,lhsc,tldsb --manifest ..\EDDE_DocNumber_Test\holdout\manifest.csv --source-dir ..\EDDE_DocNumber_Test\holdout\runs --name holdout35
vedde-agentic\Scripts\python.exe extract\score_echo.py runs\<run> --edde-root ..\EDDE_DocNumber_Test\holdout\runs
# stratified sample across searchable + scan kinds (see learning/15)
vedde-agentic\Scripts\python.exe scripts\run_kind_sample.py --dry-run --per-kind 4
vedde-agentic\Scripts\python.exe scripts\run_kind_sample.py --per-kind 4 --seed 7 --route auto --name kind_cascade --score
vedde-agentic\Scripts\python.exe extract\show_diff.py runs\<run> --raw  # vision vs EDDE per sheet
# random labelled sheets from ..\EDDE_DocNumber_Test (uhn, mbs, cn_tower), scored against Echo's Document # / title
vedde-agentic\Scripts\python.exe extract\run_extract.py --random 12 --seed 7 --name random12
vedde-agentic\Scripts\python.exe extract\show_run.py runs\<run>          # label vs vision, summary, blanks
# the whole labelled set: all 167 sheets (the 173 minus the 6 UHN defaults); 25-35 min, terra ~CA$4.5, luna ~CA$0.5
vedde-agentic\Scripts\python.exe extract\run_extract.py --random 167 --seed 1 --name full167
# every Echo column of a run against Echo's own rows, next to EDDE's cleaned rows for the same sheets (no Azure)
vedde-agentic\Scripts\python.exe extract\score_echo.py runs\<run> [--misses]
# did a change help? two runs on the sheets both read: per column right / gained / lost, and CA$ / tokens per sheet
vedde-agentic\Scripts\python.exe extract\compare_runs.py runs\<old run> runs\<new run>
# any list of sheets, the org per row (path, uid, org, page); --no-docintel: never send a page to Document Intelligence
vedde-agentic\Scripts\python.exe extract\run_extract.py --jobs-csv jobs.csv --name x --save-every 10
# what the workflow costs (learning/42): the per-drawing table in CAD (mean, median, min, 90 %, max, per 1,000,
# share escalated) from the reads.jsonl that every wave and run keeps; no Azure
vedde-agentic\Scripts\python.exe scripts\cost_matrix.py runs\SO-20260391_20261207\work\SO-20260391 runs\SO-20260400_20261203\work\SO-20260400
# cost per drawing by document kind (learning/18): survey -> select -> make-scans (no Azure) -> run -> report
vedde-agentic\Scripts\python.exe scripts\cost_study.py select --pool pool.csv --per-group 30 --seed 11 --out-dir DIR
vedde-agentic\Scripts\python.exe scripts\cost_study.py report <run> [<run> ...] --jobs DIR\jobs_all.csv --out DIR\cost_study.xlsx
#   (the report prices every call from its tokens as Azure bills it: on /responses uncached input is a cache write, learning/21)
# the Buildings pass on Azure's Read model (learning/21): LIVE, one Read page per pass sheet; then re-clean copies and compare
vedde-agentic\Scripts\python.exe scripts\read_pass_bench.py fetch --study DIR\cost_study.json --model luna --out runs\read_pass_X
vedde-agentic\Scripts\python.exe scripts\read_pass_bench.py reclean --out runs\read_pass_X
vedde-agentic\Scripts\python.exe scripts\read_pass_bench.py compare --out runs\read_pass_X
# the EDDE server runs edde-vision instead of EDDE's pipeline (learning/20): set in the server's environment
#   EDDE_SERVER_SCRIPT=edde_server_entry.py (the default)   (EDDE_VISION_ESCALATE_DEPLOYMENT: gpt-5.6-terra by
#   default, only where luna left a gap, off = none: learning/30; EDDE_VISION_DOCINTEL=0: no Buildings pass;
#   EDDE_VISION_DOCINTEL_MODEL=read (default, Azure's Read model) | custom (EDDE's custom model): learning/22)
#   EDDE_VISION_DOCINTEL_ALL_SCANS=1: every page with no text layer to Read, found Buildings or not: learning/28
#   EDDE_VISION_SUMMARY_OCR=0: no Read page for a scan's summary check alone (on by default: learning/44 §6)
#   EDDE_VISION_SUMMARY_ROOMS=0: no sentence naming the rooms a vector sheet's tags print (on: learning/45)
#   EDDE_VISION_SUMMARY_WORDS=1: a scan's printed words (letters only) in the first message, for its summary (learning/45)
#   EDDE_VISION_OCR_HINT=1: scans get their Read OCR text as a hint (default off: no gain on labelled scans, worse
#   hand-lettered numbers on SO-20260397): learning/35
# rebuild the workbooks from stored answers after a rule change (no Azure, no cost: Document Intelligence text comes from the run's docintel_cache/; overwrites <run>_reclean)
vedde-agentic\Scripts\python.exe extract\run_extract.py --reclean runs\<run> --name x

# offline tests (no Azure)
vedde-agentic\Scripts\python.exe -m pytest      # pytest.ini: tests/, no cache
```

## The EDDE server (standalone)

`edde_server/` is the EDDE server API echo-data-wizard calls (copied from edde-api); each wave runs
`edde_server_entry.py`. Locally (needs `EDDE_API_TOKEN` of 16+ characters in `.env` or the shell):

```powershell
vedde-agentic\Scripts\python.exe -m uvicorn edde_server.app:get_app --factory --port 8001
```

A wave leaves what edde-api's does: the rows (`rows.jsonl`, `cleaned-rows`), `<Folder>_combined.xlsx`,
`<Folder>_combined_dataclean.xlsx` and `<Folder>_box.xlsx` (each read drawing's text lines in EDDE's OCR columns, from
the PDF's text layer or the Document Intelligence reads the run made anyway: no new call). With
`[CLOUD_SYNC_SETTINGS] enable_cloud_sync = 1` it also queues EDDE's documents for baseline-cad-api with edde-api's
own builders (`mongodb_utils.py`, ported) and drains them at the end, so baseline-cad-api's
`/drawings/{unique_id}` finds the drawings (learning/51). The sync token is `CLOUD_SYNC_API_TOKEN` in `.env`
(`authorization_header` blank in config.ini). edde-api's DiT and summary models are not used, and their settings
are gone from config.ini, so `GET /` reports `models.ok: true`.

On the droplet it replaces edde-api's `edde-server` container: `Dockerfile`, `docker-compose.server.yml`
(same service, container name, port, token; `EDDE_HOST_DIR` = edde-api's folder keeps its batches and
models), `docker-compose.https.yml`, `Caddyfile.server` / `Caddyfile.shared`. Written, not deployed yet.

`--cells` uses the A–J × 1–10 grid drawn on the overview image (columns left to right, rows top
to bottom, as the sheet is read). `viewer.html` embeds the model; open it over http (three.js
loads from unpkg).

## Layout

| Path | What |
| --- | --- |
| `config.py` | paths, `.env`, caps, CAD rates per model (`MODEL_RATES`), a second deployment (`with_deployment`), EDDE's Document Intelligence credentials |
| `edde_server_entry.py` | the EDDE server's per-wave script, in place of EDDE's pipeline (`EDDE_SERVER_SCRIPT`, learning/20); state in `<work folder>/.edde_vision/` |
| `page_source.py` | one PDF page or raster; view ↔ PDF coordinates (page rotation) |
| `tools/` | `tiling` (overview + grid, tiles up to 2000 px), `layers` (OCG hide, redraw fallback), `pdf_region` (words / vectors in a box), `marks` (numbered badges), `candidates` (vector clusters, same-size paths, template match), `coords` |
| `agent/` | `client` (Azure call on chat or Responses API, ledger, caps), `loop` (tool-calling session, audit log), `prompts`, `verify` (printed-text evidence) |
| `extract/` | `run_extract` (`--route`, `--random`, `--reclean`, `--escalate-deployment`), `cascade` (cheap-first / escalate), `arbitrate` (a third model where two runs disagree), `evidence`, `clean`, `echo_rules`, `summary_check` + `summary_claims` + `text_digest`, `classification`, `workbooks`, `score_echo`, `compare_runs` |
| `vision_engine/` | edde-vision's copy of EDDE's discipline / building engine (ported 2026-11-29, `PORTED.md`; re-sync with `scripts/port_engine.py`); `lib/` holds its keywords and rules spec |
| `bench/` | labels, OCR and takeoff benches, Excel report |
| `sheet_kind.py` | searchable / scan / raster + vector flags; extract route hint |
| `extract/cascade.py` | cheap-first vs full agent + org prompt block (sites/statuses) |
| `scripts/run_kind_sample.py` | stratified live extract across kinds |
| `model3d/` | `calibrate`, `walls`, `find_view` (auto plan crop), `pair_gate`, `export` (parts, legend), `views` (every view from its title and scale lines), `openings` (doors, glass, fixture blocks), `rooms` (rooms, tags, areas), `heights` (ceiling tags, door schedule), `quality` (High / Medium / Low), `preview`, `build_model` (`--auto-view`, `--printed-scale`, pair gate), `build_sheet` (every floor plan on a sheet, before / after pairs), `compare` (before / after), `coverage` (whole jobs), `accuracy` (against the DWG), `check_walls` (vision on fail only) |
| `runs/` | every run: images sent, `audit.jsonl`, `report.xlsx` / `report.json` |

## Findings so far

Details, run folders and every number:
- `learning/04-results-2026-11-17.md` (morning) and `learning/14-results-2026-11-17-full-set.md`
  (afternoon/evening, 167-sheet set, −31 % cost cut)
- `learning/15-cascade-and-kinds-2026-11-18.md` — searchable vs scan routing, stratified sample
- `learning/18-cost-study-2026-11-27.md` — 150 drawings × luna / terra by document kind: luna CA$0.00365 a
  sheet (0.0022–0.0061, 16K tokens), terra 0.029 (0.012–0.054), Document Intelligence 0.0421 flat (as
  billed); on sheets with no text layer the Buildings pass (one DI page, at most once per file since
  2026-11-27) is most of luna's cost
- `learning/19-cost-vs-edde-2026-11-27.md` — for stakeholders: EDDE pays C$50.54 per 1,000 drawings with
  high-res (C$42.11 without; the pricing note says 49.70 / 41.40); luna C$3.65 vision only, C$18.81 with the
  Buildings pass on the custom model, C$4.41 with it on the Read model; accuracy on the hold-out
- `learning/21-bill-check-and-holdout-2026-11-28.md` — the study against Azure's bill (Responses API bills
  uncached input as a cache write; the repeat bug's 590 pages), Luna vs EDDE with high-res on the 35-drawing
  hold-out, the Buildings pass on `prebuilt-read` (`scripts/read_pass_bench.py`)
- `learning/22-buildings-pass-and-date-rule-2026-11-28.md` — what the Buildings pass is (one OCR page for a
  no-text sheet whose Buildings stayed blank); on the Read model by default since 2026-11-28
  (`EDDE_VISION_DOCINTEL_MODEL=read|custom`, C$0.0021 vs 0.0421 a page); 13 of the 14 Buildings it found are
  review-flagged and blank in the cleaned file; `05/05/25` dates take the year-last reading
- `learning/23-drawing-first-status-and-dates-2026-11-28.md` — the drawing decides, not Echo: an AS-BUILT
  stamp beats an earlier revision row; AS BUILT in the notes is not a status (only a dated revision row);
  dates settled by a garbled printed format, a format label near the date, or the same date printed plainly
  elsewhere; the prompt reads the AS-BUILT stamp box and the PROJECT NUMBER box
- `learning/24-new-sncdsb-drawings-findings-2026-11-28.md` — 35 new drawings (never in Echo or Development
  Sandbox): no building the sheet does not name (the ≥90 % no-text guess is gone), the agent is not shown
  the file name and ignores filing stickers, sites named by their own words, org authors only in the notes
  not added
- `learning/25-scan-variance-and-more-new-drawings-2026-11-29.md` — scans read 3 times: Revision Status stable
  (11 → 20 of 20) after cutting negations from stamps and three prompt clauses (rotated title, LAYOUT #, whole
  stamp); 16 CN Tower originals; a scan's Document # checked against the Read OCR text (P101), prefix kept
- `learning/26-random-30-and-two-fixes-2026-11-29.md` — a random 30 from every pool, sent to Azure: what reads
  right; a project number equal to the file's own ID is the filing sticker; a building's 4+ letter initials
  printed as a word (PMCRT) name it; the model's veto of a printed building name, left for later
- `learning/27-engine-port-and-building-rules-2026-11-29.md` — EDDE's discipline / building engine copied into
  `vision_engine/` (427 sheets re-cleaned on both: identical); a building the project / site / address boxes
  name is no longer blanked by the model (8 sheets); EDDE's S-sheet keyword step now runs in vision too;
  a printed discipline naming two org disciplines settles neither (it flipped from run to run)
- `learning/28-live-99-zones-and-read-every-scan-2026-12-01.md` — 99 new drawings live on the ported engine;
  Read on every scan measured and left off (`EDDE_VISION_DOCINTEL_ALL_SCANS`); scans over 10,000 px now scaled
  for Read; three or more zones named in the text are a list, written only where the title names one; a printed
  discipline matches loosely only as one word and keeps only its own sub-disciplines
- `learning/29-creation-date-month-year-2026-12-01.md` — Creation Date misses read on the drawings (mostly Echo's
  habits, not reading); a date printed as month and year (`NOVEMBER 2022`, `AGOSTO 2014`) is the 1st of the
  month, as EDDE's `month_name_date` (copied as `extract/month_names.py`): recall 75 % → 79–80 %
- `learning/30-so-20260396-toh-elekta-fixes-2026-12-02.md` — SO-20260396 (toh, 94 sheets) through the EDDE entry; printed values beat the stored org lists (user rule): sheet code printed alone as Document #, revision-date sequence, number-or-letter revision mark, org facility as Site, printed company type in Authors, no comma before it; summaries flagged not padded, repaired item by item; printed status over a change-only revision row, the latest revision row, a summary prompt naming only text-layer names
- `learning/43-level-3-rooms-and-checked-summaries-2026-12-22.md` — HPHA-06806 Level 3 found 30 of about 70
  rooms: wall-pattern fills, square-only gap closing, the circle fit's precision, the view's border; one-plan
  sheets, room tags off the tag layer; scans' summaries checked against their OCR text (`vision_summary_proof`)
- `learning/44-summaries-that-make-sense-2026-12-22.md` — the Summary says only what the sheet prints: lower-case
  claims checked (`extract/summary_claims.py`), a summary from the fields where nothing can be checked or too
  little is left; 645 rows: 74 % kept, 13 % trimmed, 12 % from the fields, empty 12 -> 2
- `learning/45-research-round-2026-12-22.md` — a research round, built and measured, with every source: walls
  on PDFs with no CAD layers from their grey fill (82 -> 94 plans), the printed scale against the doors, each
  model as IFC4 and a run's rooms list (COBie's Space sheet), a scan trial; room names in the summary, a sheet's
  typo grounding its word, an LLM audit of the word check, a scan's printed words (A/B: better summaries, left off for the revision mark);
  round 2: each model.ifc checked against an IDS requirements file (`model3d/ifc_check.py`, also for a client's own IDS),
  the scale caliper no longer reading years, duct sizes and plot times as dimensions on feet-and-inch sheets (Low 4 -> 1);
  a review flag and stacking floors measured and left; what was not used and why
- `learning/46-floor-heights-and-stacked-floors-2026-12-22.md` — the levels a job's section sheets print (`model3d/levels.py`)
  give each floor its elevation and storey height; a building's floors stacked into their own `stacked_3d/` folder
  (`model3d/stack.py`) only where their grid lines place them for sure (HPHA Levels 3 and 6); `[MODEL3D] stack`
- `learning/47-travel-distance-dot-and-hpha-scale-2026-12-22.md` — why a travel distance starts at a dot, and the
  printed figures showing HPHA's PDFs drawn 1.348x their printed scales
- `learning/48-sheet-scale-fix-2026-12-22.md` — the fix: a plan's printed scale checked against what its sheet prints
  about itself (section level marks, travel distances from their dot; `model3d/sheet_scale.py`), else its job's
  sections of the same page size unless its own doors refuse it; doors checked against standard leaf widths
  (`quality.door_leaves`); before and after on drawings_2d_3d and the coverage run
- `learning/20-edde-server-entry-2026-11-27.md` — `edde_server_entry.py`: the EDDE server's subprocess
  contract, tested with edde-api's own Worker and live (3 UHN drawings, 40 s, CA$0.0094)
- `learning/36-2d-to-3d-every-view-doors-ai-2026-12-18.md` — every view read from its title and scale lines,
  each at its own printed scale (the half-size view 7), doors from swing arcs with the wall above, glass
  runs, fixture blocks, coloured parts and a viewer legend, `build_sheet.py` into `drawings_2d_3d/`; a
  CA$0.0055 live test of what a vision model adds (labels views; misread view 7's scale and the meaning of heights)
- `learning/37-quality-rooms-coverage-before-after-2026-12-19.md` — a quality grade and the 2D plan on
  the floor of every model, rooms with names and areas, a measuring tool, counters out of the walls,
  heights from the sheet, before / after models; the first run over four whole jobs (0 plans built, 76
  after reading imperial scales, fixing view kinds and finding views with no frame); `accuracy.py`
  against the DWG, built, not yet run
- `learning/16-3d-auto-view-and-pairs-2026-11-18.md` — `--auto-view`, pair gate, vision-on-fail
- `learning/17-models-and-apis-2026-11-19.md` — terra / luna × chat / responses, 167 sheets each

### Model and API: the 167 sheets, 2026-11-19 (learning/17)

Same code, same sheets, four live runs (`runs/20261119-224938_extract_*`):

| Column | terra, chat | terra, responses | luna, chat | luna, responses |
| --- | --- | --- | --- | --- |
| Document # / Description | 161 / 159 | 159 / 160 | 159 / 159 | 158 / 159 |
| Discipline / Site | 150 / 159 | 151 / 150 | 151 / 162 | 148 / 161 |
| Project number / Creation Date | 154 / 73 | 148 / 71 | 147 / 75 | 148 / 67 |
| Revision Number / Date / Status | 124 / 113 / 110 | 129 / 118 / 114 | 115 / 103 / 107 | 120 / 112 / 110 |
| Buildings / Authors exact | 132 / 78 | 131 / 77 | 133 / 72 | 134 / 72 |
| CA$ for 167 sheets | 5.22 | 6.65 | 0.71 | 0.62 |

(CA$ here is the ledger of the day, about 18 % above Azure's bill; at list prices 4.47 / 5.83 /
0.60 / 0.54.) luna on responses reads the main columns within 3 sheets of terra on chat for 12 %
of the cost; it loses a few sheets each of Project number, Creation Date and Authors. Reasoning in
the tool steps (responses) helps revisions on both models; on terra it costs +28 %.

Measured after (2026-11-20, all in learning/17):
- **Ledger vs bill**: Azure bills uncached input at the input rate (cache writes CA$0.01 of
  CA$25.18); the ledger now does too.
- **Site rule**: the title block's project before EDDE's whole-text project rule (`site_from_org`):
  re-cleaned, Site +2 / +11 / 0 / +2 on the four runs, no sheet lost.
- **luna first, terra on a blank Document # / title**: fired on 2 of 167 sheets, no gain.
- **Two luna reads, terra where they disagree** (`arbitrate.py`): terra's quality (better
  revisions, worse Project / Authors) at 85–90 % of terra's cost. Not worth it.
- **Hold-out (35)**: luna equals terra on Document #, title, discipline, project; terra ahead on
  revisions and Site; EDDE still leads on Revision Date / Status.
- **Scans**: luna misses Document # on 2 of the 13 scans (both runs), terra none.
- **Route**: the cheap-first pass (default 2026-11-18 to 20) cost the revisions. Full route
  (`--route always_agent`): luna on the 167 Revision Number / Date / Status 130 / 121 / 117
  against 120–124 / 107–112 / 110–114 over three cheap-first runs, for less money (CA$0.51); terra
  on the hold-out 32 / 21 against 27 / 17, nothing lost. **`always_agent` is the default since
  2026-11-20.**
- **Noise** (3 luna runs of the same code): Document # / title / Site stable to a sheet; revision
  columns and Authors move by up to 5 between runs with a dozen sheets swapping each way, so only
  one-sided changes or bigger ones count. luna's real gaps to terra: Project (−4 to −7) and
  Creation Date (−4 to −8); its revision gaps are inside the noise.
- **Default reader since 2026-11-20: luna on responses** (`.env`), with the full route: about
  CA$0.003 a sheet. Terra stays deployed for runs that need it (Project number, Creation Date).

Where a run's results are: `runs/<time>_extract_<id>/` holds the raw workbook (every value read, and
`vision_cad` / tokens / steps per sheet), the cleaned Echo workbook, `_vision_vs_edde.xlsx`, and once
scored `echo_score.xlsx` (summary, `vision_misses`, `edde_misses`) and `compare_vs_<run>.xlsx`;
`<uid>_extract/` has each sheet's `audit.jsonl` and the images the model was shown. A `_reclean`
folder is the same answers cleaned again with later rules.

### Extract: the whole labelled set, every Echo column

167 sheets (uhn 78, mbs 44, cn_tower 45), scored by `extract/score_echo.py` against Echo's own row,
beside EDDE's cleaned rows for the same sheets (EDDE's run of 2026-11-04, before its Site and
Revision Status rules). Run `runs/20261117-190457_extract_c85d8c`, CA$5.30 (CA$0.032 a sheet); the
afternoon run before the cost cut (`runs/20261117-145211_extract_b4d159_reclean`, CA$7.69) in brackets.

| Column | Vision | EDDE |
| --- | --- | --- |
| Document # | 158 (161) | 141 |
| Description | 159 (159) | 130 |
| Discipline | 143 (143) | 143 |
| Site | 155 (156) | 36 |
| Project number | 150 (148) | 137 |
| Revision Number / Date / Status | 133 / 126 / 117 (136 / 122 / 115) | 106 / 86 / 0 |
| Quality | 163 (162) | 163 |
| Document Type | 167 (166) | 167 |
| Buildings | 30 (26) | 41 |
| Authors, exact list | 85 (84) | 12 |

The cost cut (14 §10): the tools + system + task prefix is now cached across sheets, the answer no
longer carries an `evidence` map the code never used, and the summary is written without extra
tiles of the drawing area. −31 % on the 167, −35 % on the hold-out; every column within the
run-to-run variance; 4 summaries lose a sentence to the grounding check.

On EDDE's 35-drawing hold-out (no rule tuned on it), against EDDE's final run with every rule
(`runs/20261117-193429_extract_fda0ff`, CA$1.04): Document # 31 vs 24, title 30 vs 24, discipline
28 vs 22, Revision Number 32 vs 24; Revision Date / Status 20 / 21 vs 21 / 22. Run-to-run variance is a few sheets per column (14 §5).

### OCR bench, 10 UHN sheets (`runs/20261117-142106_ocr_821f5d`)

| Reader | Document # | Title | CA$ / sheet |
| --- | --- | --- | --- |
| `vision_agent` (tiles + PDF text) | 9 / 10 | 10 / 10 | 0.019 |
| `vision_page` (one image) | 9 / 10 | 9 / 10 | 0.0095 |
| Document Intelligence custom model, raw fields | 9 / 10 | 10 / 10 | ~0.05 |
| EDDE cleaned workbook | 9 / 10 | 6 / 10 | 0 |

UHN-000014's Document # (`PMH_fs14_620-17`) is wrong for every reader.

### Takeoff, UHN-000026 sprinklers

Hand count 7. `candidates` (code only, one example box) 7 / 7 at CA$0; `vision_agent` 7 / 7 in
6 steps, CA$0.051.

### 2D → 3D

2026-12-18 (`learning/36`): `build_sheet.py` over the eight UHN test sheets found 22 views and built
every floor plan drawn to scale, six, into `drawings_2d_3d/` (its README has the table): one scale
measured in the view, five from the view's printed scale; 48 door leaves (8 the small leaf of a
double door), 22 glass runs cut into their walls, 123 fixture blocks; walls 120–150 mm thick (the project's ICB1 partition is
124 mm). The other sheets hold no floor plan to build (specifications, elevations, a cover sheet, a
flattened not-to-scale plan); the two scans have no vector views. A live AI test (CA$0.0055) labelled
every view's kind but read view 7's scale as 1:50 (printed 1:100), so scales come from the text layer.

2026-12-19 (`learning/37`): every model has a quality grade (one High, five Medium: printed scales),
rooms (UHN-000026 view 1: Procedure Room 2NU293 47.1 m², Washroom 2NU294, Soiled Utility 2NU297A)
and the 2D plan on its floor; two before / after models came out of the sheets by themselves. The
first run over the four SO jobs (645 PDFs) built **no** floor plan: their scales are imperial
(`1/4"=1'-0"`). With those read, the view kinds fixed and views with no frame found from their
drawing, 76 build (all but one in SO-20260400), 72 of them beside their own DWG; 38 more floor
plans are in PDFs with no CAD layers, which the wall finder cannot read yet.

Earlier, by hand (2026-11-17):

| Sheet | Calibration | Result |
| --- | --- | --- |
| UHN-000015 | 1:50.0, 15 / 15 agree, leave-one-out error 0.22 % | 20 wall polygons, 36.0 m², median 345 mm thick |
| UHN-000026, view D1:F5 | measured in the view, leave-one-out error 0.04 % | 15 polygons, 19.8 m², 120 mm |
| UHN-000026, view D6:F9 | no dimensions in the view; sheet's 1:50.1 (4 agree) used because the view prints 1:50 | 6 polygons, 12.4 m², 120 mm |
| UHN-000016, 000017 | no printed dimensions | refused |
| UHN-000014, 000018, 000019, 000025 | dimensions disagree | refused |

Earlier checks failed when grid cells pulled neighbouring views and pairs added casework
(`learning/12`). As of 2026-11-18 (`learning/16`): `--auto-view` + pair gate; cell crops and
auto UHN-000026 pass metrics with vision skipped; cover/hoarding UHN-000015 still needs a
better view-title filter.

Outside the UHN test sheets (2026-11-20, `learning/12`, `17`): nine floor-plan-like sheets of MBS,
CN Tower and UHN gave no model. Four print no dimension line, two only on one axis, two are
flattened PDFs with no CAD layers (they crashed; now exit 4, `"status": "no_walls"`), one gives
fills only. The path needs CAD layers named like `WALL` and dimensions on both axes, and nothing
measures its walls against truth yet.

### Azure spend

About CA$4 in the morning and CA$17 in the afternoon (14 §7); Document Intelligence about $0.36.
Azure billed CA$25.18 for Foundry models up to 2026-11-18 (Cost Management, by meter). On
2026-11-19 / 20, CA$18.66 at list prices over 17 live runs (learning/17), about CA$44 in all.

## Next steps

1. Before the trial credit ends (Dec 1, 2026): a repeat of luna on the full route, and terra on
   the full route over the 167, to see whether terra still earns its 10× price anywhere.
2. 3D: run `accuracy.py` on the 72 HPHA plans that have their DWG (convert the DWGs to DXF first),
   then a wall finder for PDFs without CAD layers (38 floor plans) (`learning/37` §8).
3. 3D: IFC export for Revit, demolished items in before / after, a wall finder for PDFs without
   layers, and scans (`learning/36` §7, `37`).
4. More takeoff labels (one symbol on one sheet is a smoke test).
5. Effort `medium` on responses; overview short side 512 px (`learning/14` §10).
