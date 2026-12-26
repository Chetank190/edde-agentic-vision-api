# EDDE server API: curl examples

Every command and response below comes from the live run of 2026-11-11: a real server, the real
EDDE script, Azure **S0**, and `edde_api_test/`, which holds 10 labelled UHN drawings (8 PDFs with
a text layer at the top level and 2 scans in `Scans/`). The batch ids are from that run. Long
responses are shortened with `…`.

`scripts/edde_server_curl_test.sh` runs the same flows end to end, with curl and jq only. Use it
to re-test a droplet:

```bash
# repo root, Git Bash or Linux; every page sent is billed on S0
EDDE_URL=http://127.0.0.1:8001 EDDE_TOKEN=$TOKEN scripts/edde_server_curl_test.sh folder edde_api_test uhn
EDDE_URL=http://127.0.0.1:8001 EDDE_TOKEN=$TOKEN scripts/edde_server_curl_test.sh single edde_api_test/UHN-000015.pdf edde_api_test uhn
```

It prints each row as EDDE writes it. Its output goes to `edde_api_test_out/<mode>-<time>/`:
`created.json`, `follow.txt`, `rows.json` and the three downloads.

## Setup

```bash
BASE=http://127.0.0.1:8001          # droplet: https://…
TOKEN=…                             # [EDDE_SERVER] api_token or EDDE_API_TOKEN, ≥ 16 characters (required)
# Start the server (repo root):
#   EDDE_API_TOKEN=$TOKEN veede-api/Scripts/python.exe -m uvicorn edde_server.app:get_app --factory --port 8001
```

- **Auth:** every call except `GET /` needs `-H "Authorization: Bearer $TOKEN"` or
  `-H "X-API-Key: $TOKEN"`. `GET /` without the token is a bare health check
  (`{"status":"running","service":"edde-server","version":"1.0.3"}`); with it, you get the details
  below. The server refuses to start without a token (≥ 16 characters). For local development
  only, `EDDE_ALLOW_NO_AUTH=1` starts it without one and logs a warning.
- **Uploads** are raw bodies (`--data-binary @file`), not multipart.
- **PowerShell:** call `curl.exe`, not the `curl` alias.
- **Paths:** in `?path=` and `?filename=`, encode spaces (`%20`) and `&` (`%26`); `/` may stay
  as it is. The script encodes everything with `jq -rn --arg v "$p" '$v|@uri'`, for example
  `Scans%2FUHN-000032.pdf`.
- **Letter case:** `A.pdf` and `a.pdf` (or `Sub/` and `SUB/`) are two different files on a
  server whose disk keeps them apart: the Linux droplet, where `GET /` shows
  `"case_sensitive_paths": true`. Both are then processed as separate drawings.
  On a disk that folds case (Windows, macOS, Docker Desktop mounts; `"case_sensitive_paths": false`)
  they would be one file. There, the server refuses the second with 409 `PATH_CASE_CONFLICT`,
  checked both in the file list and on upload:
  ```
  {"error":{"code":"PATH_CASE_CONFLICT","message":"'a.pdf' differs from 'A.pdf' only in letter case; …",
            "details":{"conflicts":[{"existing":"A.pdf","path":"a.pdf"}]}}}
  ```

```bash
curl -sS "$BASE/batches"
# 401 {"error":{"code":"UNAUTHORIZED","message":"Missing or invalid API token","details":{"hint":"Send Authorization: Bearer <token> or X-API-Key: <token>"}}}

curl -sS "$BASE/" -H "Authorization: Bearer $TOKEN"
# {"status":"running","service":"edde-server","version":"1.0.3","orientation_share":false,"queue_depth":0,
#  "running_batch":null,"paused_until":null,
#  "last_models_line":"enabled=True loaded=True version=2026-08-25-041248 engine=ready vision=gpt-5.6-luna+responses>…",
#  "models":{"ok":true,"folders":{}},"case_sensitive_paths":false}
```

`models` lists the model folders the runs will load. This app's runs load none: vision gives the
document type and the Summary, so edde-api's DiT and transformer summary models are not used, and their
settings were deleted from config.ini (2026-12-24). `folders` is therefore empty and `"ok"` true. (Were
`use_dit_for_document_type = 1` or `summary_backend = transformer` put back, the folder would be listed
and a missing one reported, though the runs would still not load it.) `last_models_line` is the run's
`Discipline model:` line: the discipline model in `lib/` and the vision deployment.

`case_sensitive_paths` is probed at startup on `edde_jobs/` and `resized_images/`. It is `false`
on this Windows dev machine and should be `true` on the droplet (see "Letter case" above).

## Cleaned rows (the booklet source)

`GET /batches/{id}/cleaned-rows` returns EDDE's own cleaned file (`<Folder>_combined_dataclean.xlsx`,
Echo field names) as JSON. Each row carries its `source_file`. It is a snapshot taken at each wave
end: replace, don't append. `final` turns true when the batch is finished.

```bash
curl -sS -D - "$BASE/batches/$BID/cleaned-rows" -H "Authorization: Bearer $TOKEN" | head -12
# HTTP/1.1 200 OK
# etag: "1794481676045126400-1"
# {"batch_id":"024c8f…","batch_status":"completed","final":true,"wave":1,"made_at":"…",
#  "columns":["Unique ID","Description","Available Files","Document #",…],
#  "rows":[{"source_file":"UHN-000014.pdf","row":{"Unique ID":"UHN-000014","Document #":"620-17th",…}},
#          {"source_file":"Scans/UHN-000032.pdf",…}, …]}

# Unchanged since the last poll:
curl -sS -o /dev/null -w '%{http_code}\n' "$BASE/batches/$BID/cleaned-rows" \
  -H "Authorization: Bearer $TOKEN" -H 'If-None-Match: "1794481676045126400-1"'
# 304
```

For the booklet, take `Available Files` from `source_file`. The cleaned value is the cleaned
Unique ID + `.pdf`, which is not the uploaded name for a TIFF or a dash-corrected ID. Before the
first wave ends, the answer is 404 `NOT_READY`.

## One drawing

```bash
curl -sS -X POST "$BASE/process?folder_name=edde_api_test&filename=UHN-000015.pdf&org_db_claim=uhn&client_ref=live-single" \
  -H "Authorization: Bearer $TOKEN" --data-binary @edde_api_test/UHN-000015.pdf
# 202 {"batch_id":"0ee1d97e079b41a9ac594592a3aeb653","status":"sealed",
#      "org_check":{"status":"confirmed","org_db":"uhn","claim":"uhn","detected":{"edde_api_test":{"org_db":"uhn","source":"detected","detail":""}}},
#      "org_db":"uhn","needs_org_confirmation":false}
```

- `folder_name` is the wizard project's folder name. EDDE uses it to settle org prefixes that
  several orgs share.
- Live: 82 s from the start of the run to `completed`, including about 30 s of model loading.

## A folder

```bash
# 1. Create the batch with the full file list. The org is checked here.
BID=$(curl -sS -X POST "$BASE/batches" -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
  -d '{"folder_name":"edde_api_test","files":["Scans/UHN-000032.pdf","Scans/UHN-000090.pdf","UHN-000014.pdf","…"],"org_db_claim":"uhn","client_ref":"live-folder"}' \
  | tee created.json | jq -r .batch_id)
# 201 {"batch_id":"ef948a7a68fd425eab44a660fc09249c","status":"open",
#      "org_check":{"status":"confirmed","org_db":"uhn","claim":"uhn",
#        "detected":{"edde_api_test/Scans":{"org_db":"uhn",…},"edde_api_test":{"org_db":"uhn",…}}},
#      "org_db":"uhn","needs_org_confirmation":false}
# Each sub-folder is detected on its own, from its own file names.

# 2. Upload each file under its relative path. Sub-folders are kept.
curl -sS -X PUT "$BASE/batches/$BID/files?path=Scans%2FUHN-000032.pdf" \
  -H "Authorization: Bearer $TOKEN" --data-binary @edde_api_test/Scans/UHN-000032.pdf
# 201 {"path":"Scans/UHN-000032.pdf","state":"received","bytes":79602}

#    …or, on the orientation droplet, take the oriented file without uploading it again:
curl -sS -X POST "$BASE/batches/$BID/files/from-orientation" \
  -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
  -d '{"path":"UHN-000014.pdf","orientation_request_id":"<orientation request_id>"}'

# 3. Seal: no more files. From here on the client can close.
curl -sS -X POST "$BASE/batches/$BID/seal" -H "Authorization: Bearer $TOKEN"
# 200 {…"status":"sealed",…"counts":{"received":10,"queued":0,"processing":0,"done":0,"retrying":0,"failed":0,"missing":0}…}
```

- `missing` counts declared files that haven't been uploaded yet.
- An open batch waits for `wave_size` files, or until its oldest file has waited
  `wave_max_wait_s` (60 s). Add `"immediate": true` to the `POST /batches` body to start a wave
  as soon as one file is in. That is for files sent one by one as they become ready (the
  wizard's streaming batches, fed by orientation). Every wave loads the models again (about
  25–30 s), so a folder uploaded all at once doesn't need it: seal it instead.
- Live, with `wave_size = 4`: three EDDE runs (4 + 4 + 2 files) in 10.5 min, all 10 `done`.
  Later runs resume: "Already processed: 2", and the finished `Scans/` folder takes 0.00 s.

## Org mismatch

```bash
curl -sS -X POST "$BASE/process?folder_name=edde_api_test&filename=UHN-000032.pdf&org_db_claim=ckha&client_ref=live-mismatch" \
  -H "Authorization: Bearer $TOKEN" --data-binary @edde_api_test/Scans/UHN-000032.pdf
# 202 {"batch_id":"f2247d4eea724371aa4b400e63cd35fa","status":"sealed",
#      "org_check":{"status":"mismatch","org_db":null,"claim":"ckha","detected":{"edde_api_test":{"org_db":"uhn",…}}},
#      "org_db":null,"needs_org_confirmation":true}
```

The batch waits, with no Azure call, until someone picks an org:

```bash
curl -sS -X POST "$BASE/batches/$BID/org" -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" -d '{"org_db":"uhn"}'
```

## Progress, live rows, results

```bash
curl -sS "$BASE/batches/$BID" -H "Authorization: Bearer $TOKEN"                 # status, counts, waves
curl -sS "$BASE/batches/$BID/files" -H "Authorization: Bearer $TOKEN" | jq -r '.files[] | "\(.state)\t\(.path)"'
curl -sS "$BASE/batches/$BID/files?state=failed" -H "Authorization: Bearer $TOKEN"
```

Mid-run, a file reads `done` as soon as its row is written, before the run ends. The others read
`processing` (EDDE is on it), `queued` (in the running wave) or `received` (waiting for a later
wave).

While a run of the batch is going, `GET /batches/{id}` also carries `current` (`null` otherwise).
Not from the live run of 2026-11-11: added 2026-11-15, shape taken from the tests.

```bash
curl -sS "$BASE/batches/$BID" -H "Authorization: Bearer $TOKEN" | jq .current
# {"file":"UHN-000015.pdf","file_started_at":"2026-11-15T14:02:11.482913+00:00",
#  "silent_for_s":41.5,"limit_s":600.0,"solo":false}
```

- `file`: the drawing EDDE is reading (`null` between drawings and while models load).
- `silent_for_s`: seconds since the run last showed a sign of life (an output line, a new row, a
  new line in the pipeline log). At `limit_s` the server stops the run.
- A stopped or crashed run charges an attempt only to the drawing it was reading. That file
  reads `retrying` with `"solo": true` in `/files`, waits in `held/`, and is tried once more
  alone (`"solo": true` here, `limit_s` 1800) after the rest of its batch. Every other file of the
  run goes back to `queued` with no attempt and no error.
- Its `error` says what happened: `stopped: no progress for 600 s while reading this drawing`,
  or `the run ended (exit code N) while reading this drawing: <last line>`.

```bash
curl -sS "$BASE/batches/$BID/rows?after=0" -H "Authorization: Bearer $TOKEN"
# {"rows":[{"seq":1,"source_file":"UHN-000014.pdf","row":{…73 EDDE columns…}},…],"next_after":4,"last_seq":4,"batch_status":"sealed"}
```

- Keep `next_after` and ask again with `?after=<next_after>`. Live, the first row arrived 43 s
  after the first run started, and one row followed per drawing.
- One row in the JSON is about 15 KB.
- Several rows can share a `source_file` (a re-run after a crash, multi-page PDFs). The latest
  `seq` wins.
- Match results on `source_file`, never on the cleaned `Unique ID`: data cleaning can insert a
  `-` into IDs (learning/16 L6).

The fields the wizard shows:

```bash
curl -sS "$BASE/batches/$BID/rows?after=0" -H "Authorization: Bearer $TOKEN" \
  | jq -r '.rows[] | "\(.seq) | \(.source_file) | \(.row["Document #"]) | \(.row.Discipline)"'
# 1 | UHN-000014.pdf | 620-17th | Site
# 2 | UHN-000015.pdf | A-001 | Architectural
# 3 | Scans/UHN-000032.pdf | M-101 | Mechanical
```

Downloads:

```bash
curl -sS -OJ "$BASE/batches/$BID/download/cleaned"  -H "Authorization: Bearer $TOKEN"  # edde_api_test_combined_dataclean.xlsx (Echo file)
curl -sS -OJ "$BASE/batches/$BID/download/combined" -H "Authorization: Bearer $TOKEN"  # edde_api_test_combined.xlsx (raw + audit columns)
curl -sS -OJ "$BASE/batches/$BID/download/box"      -H "Authorization: Bearer $TOKEN"  # edde_api_test_box.zip (every *_box.xlsx)
```

Header `X-EDDE-Final: true` means the batch has finished. Until then, a download covers only the
rows so far.

## Housekeeping

```bash
curl -sS "$BASE/batches?client_ref=live-folder" -H "Authorization: Bearer $TOKEN"
curl -sS -X DELETE "$BASE/batches/$BID" -H "Authorization: Bearer $TOKEN"   # cancel + delete
# 200 {"deleted":"d674e6ed28b7433bad5f6b645c38785a"}
```

## Errors

Every error is `{"error": {"code", "message", "details"}}`.

| HTTP | code | when |
|---|---|---|
| 400 | `BAD_PATH` | the path escapes the batch or holds `:` or control characters |
| 400 | `EMPTY_FILE` | empty body |
| 400 | `UPLOAD_INTERRUPTED` | the client dropped mid-upload |
| 401 | `UNAUTHORIZED` | missing or wrong token |
| 404 | `NOT_FOUND` | unknown or expired batch |
| 404 | `NOT_READY` | the workbook isn't written yet |
| 404 | `UNKNOWN_DOWNLOAD` | the download kind is not `combined`, `cleaned` or `box` |
| 404 | `ORIENTATION_SHARE_OFF` | orientation sharing is off on this server |
| 404 | `ORIENTATION_JOB_NOT_FOUND` | unknown orientation job |
| 409 | `BATCH_NOT_OPEN` | the batch is sealed |
| 409 | `FILE_ALREADY_TAKEN` | the file was already given to EDDE |
| 409 | `BATCH_FINISHED` | the batch has already finished |
| 409 | `ORIENTATION_JOB_NOT_DONE` | orientation hasn't finished |
| 409 | `EXTENSION_MISMATCH` | the oriented file's type differs from the path's |
| 404 | `NOT_READY` (cleaned-rows) | no wave has ended yet, so EDDE has not written cleaned rows |
| 409 | `PATH_CASE_CONFLICT` | a path differs from another path of the batch only in letter case (file list or upload) |
| 413 | `FILE_TOO_LARGE` | over `max_file_mb` |
| 415 | `UNSUPPORTED_FILE_TYPE` | not `.tif .tiff .jpg .jpeg .pdf` (also checked against the list at `POST /batches`) |
| 422 | `VALIDATION_ERROR` | malformed JSON body or query |
| 500 | `INTERNAL_ERROR` | an unexpected server error (`details.type` names it; the server log has the traceback) |
| 507 | `INSUFFICIENT_STORAGE` | the upload would leave less than `min_free_mb` free on the jobs disk, or the disk filled up during a request; nothing is kept, so try again later |

## Server log

The server log (uvicorn's console) shows one line per run, with timestamps. For example:

```
… INFO edde_server.worker | Wave <batch>/1 started | files=4
… INFO edde_server.worker | Wave <batch>/1 ended | exit=0 rows=0->4 done=4
```

Each run's own EDDE output is in `edde_jobs/<batch>/runs/<n>/stdout.txt`.
