"""edde-vision behind the EDDE server: the script a wave runs in place of EDDE's pipeline.

    EDDE_SERVER_SCRIPT=edde_server_entry.py      (the default; or [EDDE_SERVER] script_path)

The server (``edde_server/``, copied from edde-api by scripts/port_edde.py) and echo-data-wizard stay as they
are: this script speaks the subprocess contract of EDDE's Engineering-Drawing-Data-Extraction.py under the server
(tests/fixtures/fake_edde.py is the reference; learning/20 here):

- reads ``EDDE_INPUT_DIR`` (the wave's work folder), ``EDDE_CONFIG_INI`` (the run's config: ``org_db``,
  ``manual_multipage_first_page_only``, the discipline model's paths) and ``EDDE_ROW_SINK`` (the
  batch's rows.jsonl), relative to the working directory (the app root);
- prints ``[i/N] Processing: <name>`` before a drawing and ``Completed in X seconds`` after it,
  ``Error processing image: ...`` for a drawing that gets no row, and ``PROGRAM TERMINATED: Azure ...``
  when Azure refuses the key (the server then pauses its waves instead of charging the files);
- appends each drawing's raw row to the sink as one JSON line (its ``Image Path`` names the file);
- resumes: a drawing read in an earlier wave is never sent to Azure again. ``.edde_vision/`` in the
  work folder keeps each read (``reads.jsonl``), the rows built from it (``rows/``), the agent's
  audit per sheet (``sheets/``), the Buildings-pass text (``docintel_cache/``) and one cost line per
  run (``ledger.jsonl``);
- ends by writing ``<Folder>_combined.xlsx`` and ``<Folder>_combined_dataclean.xlsx`` with every row
  so far (EDDE's cleaned Echo columns, 30: what ``GET /batches/{id}/cleaned-rows`` gives the wizard), and
  ``<Folder>_box.xlsx``: each read drawing's text lines in EDDE's OCR columns (``GET …/download/box``), from the
  PDF's text layer or the Document Intelligence reads the run made anyway (extract/ocr_lines.py, no new call);
- queues EDDE's documents for baseline-cad-api when ``[CLOUD_SYNC_SETTINGS] enable_cloud_sync = 1``, with
  edde-api's own builders (mongodb_utils, ported): ``ocr_data`` per drawing, ``final_output`` (the run's raw
  rows, then every cleaned row), pipeline states, errors, a config snapshot and a log; then drains the queue
  once, as EDDE does (extract/cloud_docs.py, learning/51).

Not done (EDDE does): org detection per sub-folder (the batch's confirmed org is used for every drawing); pages
after the first of a multi-page PDF.

Environment (edde-vision/.env or the container's): the AZURE_VISION_* deployment and the
EDDE_VISION_MAX_CAD_* caps as for run_extract, and
    EDDE_VISION_DOCINTEL=0         no Buildings pass (no Document Intelligence page on no-text sheets)
    EDDE_VISION_SUMMARY_OCR=0      no Read page for a scan's summary check alone (on by default, learning/44)
    EDDE_VISION_OCR_HINT=1         give scans their Document Intelligence text as a hint (default off: it pulled
                                   hand-lettered numbers toward Read's misreads; learning/35)
    EDDE_VISION_CLASSIFY=0         Disciplines / Buildings left None Assigned (no model, no org fetch)
    EDDE_VISION_KEEP_IMAGES=1      keep the images the agent was shown (default: audit.jsonl only)
    EDDE_VISION_ROUTE              extract route (default always_agent)
    EDDE_VISION_SERVER_MAX_STEPS   step cap per sheet (default 10, as run_extract)
    EDDE_VISION_ESCALATE_DEPLOYMENT, EDDE_VISION_ESCALATE_API   second deployment for the escalate pass
                                   (default gpt-5.6-terra, only where luna left a gap; off / none / 0 = none)
"""

import configparser
import datetime as dt
import hashlib
import json
import math
import os
import re
import shutil
import sys
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Mapping, Optional

VISION_ROOT = os.path.dirname(os.path.abspath(__file__))
if VISION_ROOT not in sys.path:
    sys.path.insert(0, VISION_ROOT)

import config  # noqa: E402  (.env; this folder on sys.path)
from extract import box_workbook  # noqa: E402
from extract import classification as cls_mod  # noqa: E402
from extract import cloud_docs  # noqa: E402
from extract import jobwide  # noqa: E402
from extract import ocr_lines  # noqa: E402
from extract import run_extract as rx  # noqa: E402
from extract import workbooks as wb  # noqa: E402
from extract.clean import load_org_context  # noqa: E402
from extract.schema import CLEANED_COLUMNS  # noqa: E402
from model3d import pipeline as model3d  # noqa: E402  (stdlib only here; each build runs in its own process)
from page_source import open_page  # noqa: E402

ACCEPTED = (".tif", ".tiff", ".jpg", ".jpeg", ".pdf")  # = edde_server.settings.ACCEPTED_EXTENSIONS
STATE_DIR = ".edde_vision"
CONTRACT_VARS = ("EDDE_INPUT_DIR", "EDDE_CONFIG_INI", "EDDE_ROW_SINK")
AZURE_TERMINATED = "PROGRAM TERMINATED: Azure"  # edde_server.progress: the server pauses, no attempt charged
_AUTH_ERRORS = ("AuthenticationError", "PermissionDeniedError")
_AUTH_CODES = re.compile(r"Error code: (401|403)\b")
ROWS_PROGRESS_EVERY = 50  # a long workbook rebuild prints now and then, so the server sees it is alive


class VisionNotConfigured(RuntimeError):
    pass


@dataclass
class Reader:
    """What reads a sheet. ``read(path, page_no, org, uid, sheet_dir, org_ctx, org_cls)`` returns
    ``run_extract.read_of``'s dict; ``ledger()`` the run's vision totals so far."""
    read: Callable
    model_label: str
    ledger: Callable[[], dict]


def _flag(environ: Mapping[str, str], name: str, default: bool) -> bool:
    raw = str(environ.get(name, "") or "").strip().lower()
    return default if not raw else raw not in ("0", "false", "no", "off")


def _jsonable(value):
    """JSON-safe copy: NaN / inf -> None, numpy scalars -> Python, anything else unknown -> str."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return None if math.isnan(value) or math.isinf(value) else value
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(v) for v in value]
    if hasattr(value, "item"):
        try:
            return _jsonable(value.item())
        except (TypeError, ValueError):
            pass
    return str(value)


def drawings(input_dir: str) -> List[str]:
    """The drawings in the work folder: posix paths relative to it, sorted; never the state folder."""
    out = []
    for root, dirs, files in os.walk(input_dir):
        dirs[:] = sorted(d for d in dirs if d != STATE_DIR)
        for name in files:
            if name.lower().endswith(ACCEPTED):
                out.append(os.path.relpath(os.path.join(root, name), input_dir).replace(os.sep, "/"))
    return sorted(out)


def read_run_config(path: str) -> dict:
    """What a wave's config.ini says that this script uses (EDDE's defaults when a key is missing)."""
    cp = configparser.ConfigParser(interpolation=None)
    try:
        with open(path) as fh:  # the server writes it in the default encoding, as EDDE reads it
            cp.read_file(fh)
    except UnicodeDecodeError:
        cp = configparser.ConfigParser(interpolation=None)
        cp.read(path, encoding="utf-8")
    first_only = cp.get("DOCUMENT_TYPE_SETTINGS", "manual_multipage_first_page_only", fallback="0").strip()
    return {"org": cp.get("TRANSFORMER_EXTRACTION_SETTINGS", "org_db", fallback="").strip(),
            "multipage_is_manual": first_only == "1"}


def page_count(path: str) -> int:
    try:
        if path.lower().endswith(".pdf"):
            import fitz

            with fitz.open(path) as doc:
                return len(doc)
        from PIL import Image

        with Image.open(path) as img:
            return int(getattr(img, "n_frames", 1) or 1)
    except Exception:  # noqa: BLE001 - the read itself reports a broken file
        return 1


def is_auth_error(error: Optional[str]) -> bool:
    text = str(error or "")
    return text.startswith(_AUTH_ERRORS) or bool(_AUTH_CODES.search(text))


def _key(rel: str) -> str:
    return hashlib.sha1(rel.encode("utf-8")).hexdigest()[:12]


def _norm(path: str) -> str:
    return os.path.normcase(os.path.abspath(path))


class State:
    """``.edde_vision/`` in the work folder: what survives from one wave (process) to the next."""

    def __init__(self, input_dir: str):
        self.root = os.path.join(input_dir, STATE_DIR)
        os.makedirs(os.path.join(self.root, "rows"), exist_ok=True)

    def _append(self, name: str, record: dict) -> None:
        with open(os.path.join(self.root, name), "a", encoding="utf-8") as fh:
            fh.write(json.dumps(_jsonable(record), ensure_ascii=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())

    def reads(self) -> Dict[str, dict]:
        """The last stored read of each drawing (a line cut by a killed run is skipped)."""
        out: Dict[str, dict] = {}
        try:
            with open(os.path.join(self.root, "reads.jsonl"), encoding="utf-8") as fh:
                for line in fh:
                    try:
                        rec = json.loads(line)
                    except ValueError:
                        continue
                    if isinstance(rec, dict) and rec.get("rel") and rec.get("answer") is not None:
                        out[rec["rel"]] = rec
        except FileNotFoundError:
            pass
        return out

    def add_read(self, record: dict) -> None:
        self._append("reads.jsonl", record)

    def add_ledger(self, record: dict) -> None:
        self._append("ledger.jsonl", record)

    def rows(self, rel: str) -> Optional[dict]:
        try:
            with open(os.path.join(self.root, "rows", _key(rel) + ".json"), encoding="utf-8") as fh:
                return json.load(fh)
        except (FileNotFoundError, ValueError):
            return None

    def save_rows(self, rel: str, entry: dict) -> None:
        target = os.path.join(self.root, "rows", _key(rel) + ".json")
        tmp = target + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(_jsonable(entry), fh, ensure_ascii=False)
        os.replace(tmp, target)

    def ocr(self, rel: str) -> Optional[dict]:
        try:
            with open(os.path.join(self.root, "ocr", _key(rel) + ".json"), encoding="utf-8") as fh:
                return json.load(fh)
        except (FileNotFoundError, ValueError):
            return None

    def save_ocr(self, rel: str, entry: dict) -> None:
        os.makedirs(os.path.join(self.root, "ocr"), exist_ok=True)
        target = os.path.join(self.root, "ocr", _key(rel) + ".json")
        tmp = target + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(_jsonable(entry), fh, ensure_ascii=False)
        os.replace(tmp, target)

    def sheet_dir(self, rel: str) -> str:
        stem = os.path.splitext(os.path.basename(rel))[0][:60]
        return os.path.join(self.root, "sheets", f"{_key(rel)}_{stem}")


@dataclass
class Context:
    """The run's org contexts, classification engine and multi-page rule, loaded once per org."""
    config_ini: str
    engine: object = None
    multipage_is_manual: bool = False
    orgs: Dict[str, object] = field(default_factory=dict)
    org_cls: Dict[str, object] = field(default_factory=dict)

    def ensure_org(self, org: str) -> None:
        if org in self.orgs:
            return
        self.orgs[org] = load_org_context(org, self.config_ini)
        print("org context:", self.orgs[org].summary)
        if self.engine is not None:
            self.org_cls[org] = cls_mod.load_org_classify(org, self.engine)
            print("org classification:", self.org_cls[org].summary)


def record_of(rel: str, read: dict, pages: int, model_label: str, run_id: str) -> dict:
    """What is kept of a read: enough to rebuild its rows from the file alone, with no new Azure call."""
    return _jsonable({
        "rel": rel, "page_no": read["page_no"], "org": read["org"], "uid": read["uid"], "answer": read["answer"],
        "status": read["status"], "error": read["error"], "steps": read["steps"], "seconds": read["seconds"],
        "usage": read["usage"], "sheet_kind": read.get("sheet_kind") or {}, "plan_label": read.get("plan_label") or "",
        "escalated": bool(read.get("escalated")), "pages": pages, "model": model_label, "run_id": run_id,
        "read_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
    })


def restore(input_dir: str, rec: dict) -> dict:
    """A stored read back as ``read_of``'s dict (page facts, text and evidence from the file again)."""
    path = os.path.join(input_dir, *rec["rel"].split("/"))
    with open_page(path, rec["page_no"]) as page:
        text = page.pdf_page.get_text("text") if page.kind == "pdf" else ""
        return rx.read_of(page, path, rec["page_no"], rec["org"], rec["uid"], rec["answer"], rec["status"],
                          rec["error"], rec["steps"], rec["seconds"], rec["usage"], text,
                          sheet_kind=rec.get("sheet_kind"), plan_label=rec.get("plan_label") or "",
                          escalated=bool(rec.get("escalated")))


def build_rows(rec: dict, read: dict, ctx: Context, orders: dict, job: Optional[str] = None) -> dict:
    """The raw and cleaned row of one read, cleaned with its org's date order as learned so far. ``job``: the work
    folder's name (the wizard project's), Echo's Jobs when it is a job number."""
    order = rx.order_of(orders, rec)
    raw, clean, cleaned = rx.row_pair(read, ctx.orgs[rec["org"]], order, rec["run_id"], rec["model"], ctx.engine,
                                      ctx.org_cls.get(rec["org"]), job=job)
    if ctx.multipage_is_manual and int(rec.get("pages") or 1) > 1:
        # EDDE on the server (manual_multipage_first_page_only = 1): a multi-page PDF is a Manual,
        # read on its first page, one row for the whole file
        raw["Document Type"] = clean["Document Type"] = "Manual"
    # what the job-wide checks need when the workbooks are written (extract/jobwide.py)
    values = {k: cleaned.values.get(k) for k in ("project_number", "project_name")}
    values["scan"] = rx.is_scan(read.get("evidence"))
    return {"order": order or "", "raw": raw, "clean": clean, "job": values}


# Rows cleaned by older rules are built again from their stored read (no Azure call) when this changes: raise it with
# every change to the cleaning or the cleaned columns (2026-12-08: revision table, QC's fixed values, learning/34)
ROWS_VERSION = "2026-12-22b"  # 2026-12-22b: lower-case claims checked, a summary from the fields when nothing can be; a: a scan's summary checked against its OCR text, vision_summary_proof; 2026-12-08b: project names, sites, buildings, folder dates; c: printed site line first, slash numbers, phrase marks; d: no placeholder site; e: lone I/O marks; f: org author one typo off, inch summaries; g: revision name that is an author; h: printed authors kept beside the org's; i: their job support; j: one firm in several org spellings; k: short exact firm names (learning/35)


def rows_for(rel: str, rec: dict, input_dir: str, state: State, ctx: Context, orders: dict,
             read: Optional[dict] = None) -> dict:
    """The stored rows of a read when they were cleaned by these rules with today's date order, else rebuilt and
    stored."""
    entry = state.rows(rel)
    if (entry is not None and read is None and entry.get("order", "") == (rx.order_of(orders, rec) or "")
            and entry.get("version") == ROWS_VERSION):
        return entry
    ctx.ensure_org(rec["org"])
    entry = _jsonable(build_rows(rec, read or restore(input_dir, rec), ctx, orders,
                                 job=os.path.basename(os.path.normpath(input_dir))))
    entry["version"] = ROWS_VERSION
    state.save_rows(rel, entry)
    return entry


def sunk_paths(sink: str) -> set:
    """The files the sink already has a row for (their ``Image Path``)."""
    out = set()
    try:
        with open(sink, encoding="utf-8") as fh:
            for line in fh:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                for col in ("Image Path", "Resized Image Path"):
                    if isinstance(row, dict) and isinstance(row.get(col), str) and row[col].strip():
                        out.add(_norm(row[col]))
    except FileNotFoundError:
        pass
    return out


def append_sink(sink: str, row: dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(sink)), exist_ok=True)
    with open(sink, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(_jsonable(row), ensure_ascii=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def _write_xlsx(frame, target: str, state: State) -> None:
    tmp = os.path.join(state.root, "tmp_" + os.path.basename(target))
    frame.to_excel(tmp, index=False)
    os.replace(tmp, target)  # never a half-written workbook where the server reads it


@dataclass
class Written:
    """What write_workbooks wrote: the row count and the two tables (for the cloud documents)."""
    rows: int
    raw: object = None
    clean: object = None


def write_workbooks(input_dir: str, state: State, ctx: Context, records: Dict[str, dict],
                    present: List[str]) -> Written:
    """``<Folder>_combined.xlsx`` and ``<Folder>_combined_dataclean.xlsx``: every row so far, as EDDE
    leaves them at the end of a run."""
    rels = [rel for rel in present if rel in records]
    orders = rx.date_orders([records[rel] for rel in rels])
    raws, cleans, job_rows = [], [], []
    listings: Dict[str, List[str]] = {}
    for n, rel in enumerate(rels, 1):
        try:
            entry = rows_for(rel, records[rel], input_dir, state, ctx, orders)
        except Exception as exc:  # noqa: BLE001 - one unreadable file must not cost the batch its workbook
            print(f"  workbook: {rel} left out ({type(exc).__name__}: {exc})")
            continue
        # the drawing's own DWGs beside it (none on the server, where only drawings are uploaded): added when the
        # workbooks are written, never stored with the rows, so a DWG put there later shows on the next write
        folder_of = os.path.join(input_dir, os.path.dirname(rel))
        if folder_of not in listings:
            listings[folder_of] = sorted(os.listdir(folder_of)) if os.path.isdir(folder_of) else []
        companions = wb.companion_files(rel, listings[folder_of])
        raw, clean = dict(wb.with_companions(entry["raw"], companions)), dict(wb.with_companions(entry["clean"],
                                                                                                    companions))
        raws.append(raw)
        cleans.append(clean)
        job = entry.get("job") or {}
        job_rows.append(jobwide.JobRow(folder=os.path.dirname(rel), number=job.get("project_number"),
                                       name=job.get("project_name"), scan=bool(job.get("scan")), raw=raw, clean=clean))
        if n % ROWS_PROGRESS_EVERY == 0:
            print(f"  workbook rows: {n}/{len(rels)}")
    # the job's sheets checked against each other: project numbers and names (never stored with the rows)
    counts = jobwide.apply(job_rows, jobwide.org_project_names(ctx.orgs))
    if any(counts.values()):
        print(f"  job-wide checks: {counts}")
    folder = os.path.basename(os.path.normpath(input_dir))
    raw = wb.frame(raws, wb.RAW_COLUMNS)
    _write_xlsx(raw, os.path.join(input_dir, f"{folder}_combined.xlsx"), state)
    clean = wb.frame(cleans, CLEANED_COLUMNS).sort_values("Unique ID", kind="stable")  # EDDE sorts by Unique ID
    _write_xlsx(clean, os.path.join(input_dir, f"{folder}_combined_dataclean.xlsx"), state)
    return Written(len(cleans), raw, clean)


def ocr_for(rel: str, input_dir: str, state: State):
    """A read drawing's OCR lines (extract/ocr_lines.py) and where they came from. Kept in ``.edde_vision/ocr/``
    once they have boxes; a scan with none yet, or with text but no boxes, is looked at again (a later pass may
    have read it). No Azure call."""
    entry = state.ocr(rel)
    if entry is not None and (entry.get("meta") or {}).get("text_source") in ("pdf_text_layer", "document_intelligence"):
        return entry["rows"], entry["meta"]
    rows, meta = ocr_lines.table(os.path.join(input_dir, *rel.split("/")))
    if meta.get("text_source") in ("pdf_text_layer", "document_intelligence"):
        state.save_ocr(rel, {"rows": rows, "meta": meta})
    return rows, meta


def write_box(input_dir: str, state: State, records: Dict[str, dict], present: List[str]) -> None:
    """``<Folder>_box.xlsx``: every read drawing's lines (extract/box_workbook.py). Never fails the wave."""
    tables = []
    for rel in present:
        if rel not in records:
            continue
        try:
            tables.append(ocr_for(rel, input_dir, state)[0])
        except Exception as exc:  # noqa: BLE001
            print(f"  box workbook: {rel} left out ({type(exc).__name__}: {exc})")
    try:
        paths = box_workbook.write(input_dir, tables, state.root)
        print(f"box workbook: {sum(len(t) for t in tables)} line(s) of {len(tables)} drawing(s) -> "
              f"{', '.join(os.path.basename(p) for p in paths)}")
    except Exception as exc:  # noqa: BLE001
        print(f"box workbook: not written ({type(exc).__name__}: {exc})")


ESCALATE_DEFAULT = "gpt-5.6-terra"
_OFF = {"off", "none", "0", "false", "no"}


def escalate_deployment(environ: Mapping[str, str]) -> str:
    """The second model for the escalate pass: gpt-5.6-terra unless ``EDDE_VISION_ESCALATE_DEPLOYMENT`` names
    another, or ``off`` / ``none`` / ``0``. It reads only where luna left Document # / title blank or a revision
    row without its mark (``cascade.should_escalate``); the user's call, 2026-12-02: "use terra where necessary"
    (learning/30)."""
    raw = str(environ.get("EDDE_VISION_ESCALATE_DEPLOYMENT", "") or "").strip()
    if raw.lower() in _OFF:
        return ""
    return raw or ESCALATE_DEFAULT


def live_reader(environ: Mapping[str, str], run_id: str, state_root: str) -> Reader:
    """The Azure OpenAI reader (LIVE, billed): run_extract's per-sheet read with the .env deployment."""
    settings = config.load_settings()
    if not settings.vision.configured:
        raise VisionNotConfigured("fill AZURE_VISION_ENDPOINT, AZURE_VISION_KEY, AZURE_VISION_DEPLOYMENT "
                                  "(edde-vision/.env or the container's environment)")
    from agent.client import VisionClient

    try:
        client = VisionClient(settings, run_id=run_id)
    except RuntimeError as exc:
        raise VisionNotConfigured(str(exc)) from None
    v = settings.vision
    label = v.deployment if v.api == "chat" else f"{v.deployment}+{v.api}"
    print(f"vision: deployment={v.deployment} model={v.model} api={v.api} "
          f"reasoning={v.reasoning_effort or 'default'} CAD/1M cached/uncached/output="
          f"{v.rates.cached_input}/{v.rates.uncached_input}/{v.rates.output}")
    esc_client = None
    esc = escalate_deployment(environ)
    if esc:
        esc_settings = config.with_deployment(settings, esc, api=str(environ.get("EDDE_VISION_ESCALATE_API", "") or ""))
        esc_client = VisionClient(esc_settings, ledger=client.ledger, run_id=run_id)
        e = esc_settings.vision
        label = f"{label}>{e.deployment if e.api == 'chat' else f'{e.deployment}+{e.api}'}"
    route = str(environ.get("EDDE_VISION_ROUTE", "") or "").strip() or "always_agent"
    steps = int(str(environ.get("EDDE_VISION_SERVER_MAX_STEPS", "") or "").strip() or 10)

    def read(path, page_no, org, uid, sheet_dir, org_ctx, org_cls_one):
        got, _res = rx.read_sheet(client, settings, path, page_no, org, uid, org_ctx, org_cls_one, sheet_dir,
                                  route=route, max_steps=steps, esc_client=esc_client)
        return got

    return Reader(read=read, model_label=label, ledger=client.ledger.summary)


def main(environ: Mapping[str, str] = os.environ, *, reader_factory=None) -> int:
    """One wave. ``reader_factory(environ, run_id, state_root) -> Reader`` (default: ``live_reader``)."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    missing = [k for k in CONTRACT_VARS if not str(environ.get(k, "") or "").strip()]
    if missing:
        print(f"edde-vision server entry: {', '.join(missing)} not set (the EDDE server sets them for each wave)")
        return 2
    input_dir, config_ini, sink = (str(environ[k]).strip() for k in CONTRACT_VARS)
    if not os.path.isdir(input_dir):
        print(f"input folder missing: {input_dir!r}")
        return 2
    if not os.path.isfile(config_ini):
        print(f"config missing: {config_ini!r}")
        return 2
    run_cfg = read_run_config(config_ini)
    run_id = "server-" + dt.datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + os.urandom(3).hex()
    state = State(input_dir)
    keep_images = _flag(environ, "EDDE_VISION_KEEP_IMAGES", False)
    # the Buildings pass: each file at most once, its text kept for the next waves' rebuilds
    cls_mod.configure_docintel(os.path.join(state.root, rx.DOCINTEL_CACHE),
                               live=_flag(environ, "EDDE_VISION_DOCINTEL", True))
    try:
        reader = (reader_factory or live_reader)(environ, run_id, state.root)
    except VisionNotConfigured as exc:
        print(f"{AZURE_TERMINATED} OpenAI vision deployment not configured: {exc}")
        return 1
    classify = _flag(environ, "EDDE_VISION_CLASSIFY", True)
    engine = cls_mod.load_engine(os.path.abspath(config_ini)) if classify else None
    summary = engine.summary if engine is not None else {}
    ctx = Context(config_ini=os.path.abspath(config_ini), engine=engine,
                  multipage_is_manual=run_cfg["multipage_is_manual"])
    # the server shows the text after "Discipline model:" in GET / (models)
    print(f"  Discipline model: enabled={classify} loaded={bool(summary.get('model_loaded'))} "
          f"version={summary.get('model_version') or 'none'} engine={summary.get('engine', 'off')} "
          f"vision={reader.model_label}", flush=True)

    org = run_cfg["org"]
    # edde-api's documents for baseline-cad-api (extract/cloud_docs.py): nothing when cloud sync is off
    cloud = cloud_docs.CloudDocs(config_ini, run_id)
    try:
        from __version__ import __version__ as app_version
    except ImportError:
        app_version = "unknown"
    cloud.snapshot({"version": app_version, "app": "edde-agentic-vision-api", "script": "edde_server_entry.py",
                    "run_id": run_id, "org_db": org or None, "input_directory": input_dir,
                    "vision_model": reader.model_label,
                    "route": str(environ.get("EDDE_VISION_ROUTE", "") or "").strip() or "always_agent",
                    "classify": classify, "docintel": _flag(environ, "EDDE_VISION_DOCINTEL", True),
                    "multipage_is_manual": run_cfg["multipage_is_manual"], "rows_version": ROWS_VERSION,
                    "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")})
    records = state.reads()
    present = drawings(input_dir)
    # read in an earlier run whose row never reached the sink (the run was cut between the two):
    # the row again, no new read
    sunk = sunk_paths(sink)
    lost = [rel for rel in present if rel in records and _norm(os.path.join(input_dir, rel)) not in sunk]
    if lost:
        orders = rx.date_orders(list(records.values()))
        for rel in lost:
            try:
                append_sink(sink, rows_for(rel, records[rel], input_dir, state, ctx, orders)["raw"])
                print(f"  row given back without a new read: {rel}")
            except Exception as exc:  # noqa: BLE001
                print(f"  could not give back the row of {rel}: {type(exc).__name__}: {exc}")
    todo = [rel for rel in present if rel not in records]
    print(f"edde-vision: {len(todo)} drawing(s) to read, {len(present) - len(todo)} read in earlier runs; "
          f"org={org or 'none'} run={run_id}")
    terminated, read_n, failed_n = False, 0, 0
    for i, rel in enumerate(todo, 1):
        path = os.path.join(input_dir, *rel.split("/"))
        uid = os.path.splitext(os.path.basename(rel))[0]
        print(f"\n[{i}/{len(todo)}] Processing: {os.path.basename(rel)}", flush=True)
        start = time.time()
        sheet_dir = state.sheet_dir(rel)
        try:
            ctx.ensure_org(org)
            got = reader.read(path, 0, org, uid, sheet_dir, ctx.orgs[org], ctx.org_cls.get(org))
        except Exception as exc:  # noqa: BLE001 - one drawing never stops the run
            failed_n += 1
            print(f"  Error processing image: {type(exc).__name__}: {exc}", flush=True)
            cloud.failed(path, f"{type(exc).__name__}: {exc}")
            continue
        finally:
            if not keep_images:
                for images in (os.path.join(sheet_dir, "images"), os.path.join(sheet_dir, "escalate", "images")):
                    shutil.rmtree(images, ignore_errors=True)
        if got.get("answer") is None:
            if is_auth_error(got.get("error")):
                print(f"{AZURE_TERMINATED} OpenAI authentication failed: {got.get('error')}", flush=True)
                terminated = True
                break
            failed_n += 1
            print(f"  Error processing image: vision read {got.get('status')}: {got.get('error') or 'no answer'}",
                  flush=True)
            cloud.failed(path, f"vision read {got.get('status')}: {got.get('error') or 'no answer'}",
                         {"status": got.get("status")})
            continue
        rec = record_of(rel, got, page_count(path), reader.model_label, run_id)
        state.add_read(rec)
        records[rel] = rec
        entry = rows_for(rel, rec, input_dir, state, ctx, rx.date_orders(list(records.values())), read=got)
        read_n += 1
        took = time.time() - start
        print(f"  Completed in {took:.2f} seconds", flush=True)
        append_sink(sink, entry["raw"])
        clean = entry["clean"]
        print(f"  {uid}: {got.get('status')} steps={got.get('steps')} CA${float(got['usage'].get('cad') or 0):.4f} "
              f"doc#={clean.get('Document #')!r} disc={clean.get('Disciplines')!r} bldg={clean.get('Buildings')!r}",
              flush=True)
        if cloud.enabled:
            try:  # after the row: a scan's Document Intelligence read (if the run made one) is cached by now
                ocr_rows, ocr_meta = ocr_for(rel, input_dir, state)
            except Exception as exc:  # noqa: BLE001
                ocr_rows, ocr_meta = [], {"text_source": "none", "unit": None, "error": f"{type(exc).__name__}: {exc}"}
            cloud.drawing(path, ocr_rows, ocr_meta, seconds=round(took, 2), document_type=clean.get("Document Type"),
                          read={"status": got.get("status"), "steps": got.get("steps"),
                                "escalated": bool(got.get("escalated")), "model": reader.model_label,
                                "cad": float(got["usage"].get("cad") or 0), "document_number": clean.get("Document #"),
                                "sheet_kind": (rec.get("sheet_kind") or {}).get("kind")})

    written = write_workbooks(input_dir, state, ctx, records, drawings(input_dir))
    rows_n = written.rows
    write_box(input_dir, state, records, drawings(input_dir))
    vision = reader.ledger()
    pages = cls_mod.docintel_pages_sent()
    state.add_ledger({"run_id": run_id, "at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                      "model": reader.model_label, "read": read_n, "failed": failed_n, "rows": rows_n,
                      "vision": vision, "docintel_pages": pages,
                      "docintel_cad": round(pages * config.DOCINTEL_CAD_PER_PAGE, 5),
                      "docintel_model": config.DOCINTEL_MODEL,
                      "source_user_id": environ.get("EDDE_SOURCE_USER_ID") or None, "terminated": terminated})
    print("vision ledger:", vision)
    print(rx.docintel_line())
    print(f"edde-vision: {read_n} read, {failed_n} without a row, {rows_n} row(s) in the workbooks")
    if cloud.enabled:
        folder = os.path.basename(os.path.normpath(input_dir))
        raw_run = written.raw
        if raw_run is not None and "vision_run_id" in getattr(raw_run, "columns", []):
            raw_run = raw_run[raw_run["vision_run_id"] == run_id]  # this run's reads, as EDDE's directory document
        cloud.folder(input_dir, raw_run, written.clean, {
            "excel_file_path": os.path.join(input_dir, f"{folder}_combined.xlsx"),
            "cleaned_file": os.path.join(input_dir, f"{folder}_combined_dataclean.xlsx"),
            "total_images_processed": read_n, "already_processed_count": len(present) - len(todo),
            "total_images_in_directory": len(present)})
        cloud.close({"input_directory": input_dir, "read": read_n, "failed": failed_n, "rows": rows_n,
                     "org_db": org or None, "terminated": terminated})
    build_3d(input_dir, config_ini, state, terminated)
    return 1 if terminated else 0


def build_3d(input_dir: str, config_ini: str, state: "State", terminated: bool) -> None:
    """2D -> 3D for the wave's drawings when the run's config.ini says ``[MODEL3D] enabled = 1``: after the
    rows and workbooks, so they come at today's speed; models in the state folder (never read as drawings),
    or under ``output_dir``. A failure here never fails the wave."""
    settings = model3d.read_settings(config_ini)
    if not settings.enabled or terminated:
        return
    try:
        out = model3d.output_root(settings, os.path.join(state.root, "3d"), os.path.basename(os.path.normpath(input_dir)))
        model3d.build_drawings([(os.path.join(input_dir, *rel.split("/")), rel) for rel in drawings(input_dir)], out, settings)
    except Exception as exc:  # noqa: BLE001
        print(f"3D: stopped ({type(exc).__name__}: {exc}); the rows and workbooks are complete", flush=True)


if __name__ == "__main__":
    sys.exit(main())
