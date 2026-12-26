"""
EDDE server API (learning/16-edde-server-api-plan.md §5.3).

Run:  EDDE_API_TOKEN=<16+ chars> uvicorn edde_server.app:get_app --factory --port 8001
"""
from __future__ import annotations

import asyncio
import errno
import logging
import os
import shutil
import time
import uuid
import zipfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Callable, List, Optional

from fastapi import FastAPI, Query, Request, Security
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.security import APIKeyHeader
from pydantic import BaseModel
from starlette.background import BackgroundTask
from starlette.requests import ClientDisconnect

from . import cleaned
from .attribution import echo_user_id
from .auth import ApiTokenMiddleware, require_token, token_matches
from .maintenance import drain_cloud_sync, maintenance_loop, recover
from .orientation import orientation_output
from .org_check import check_org, resolve_org
from .rows import read_rows, source_file_for
from .runconfig import model_folders
from .settings import ServerSettings, load_settings, resized_dir_for
from .store import (
    PENDING_FILE_STATES,
    TERMINAL_BATCH_STATES,
    BadPath,
    BatchStore,
    Conflict,
    NotFound,
    UnsupportedFileType,
    case_conflicts,
    case_sensitive_fs,
    check_extension,
    safe_relative_path,
    utc_now,
)
from .worker import Worker

_logger = logging.getLogger(__name__)
# A file in one of these states is (or was) already given to EDDE: not replaceable.
_TAKEN_STATES = ("queued", "processing", "done", "retrying")
_DOWNLOADS = {
    "combined": "{folder}_combined.xlsx",
    "cleaned": "{folder}_combined_dataclean.xlsx",
}


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str, details: Optional[dict] = None):
        super().__init__(message)
        self.status, self.code, self.message, self.details = status, code, message, details or {}


def _error(status: int, code: str, message: str, details: Optional[dict] = None) -> JSONResponse:
    return JSONResponse(
        status_code=status,
        content={"error": {"code": code, "message": message, "details": details or {}}},
    )


class BatchCreate(BaseModel):
    folder_name: str
    files: List[str] = []
    org_db_claim: str = ""
    client_ref: str = ""
    sealed: bool = False
    # Start a wave as soon as one file is in, instead of waiting for wave_size or wave_max_wait_s.
    immediate: bool = False
    # The wizard user's Echo id (24 hex): becomes source_user_id on every MongoDB document.
    user_id: str = ""


class OrgPick(BaseModel):
    org_db: str


class FromOrientation(BaseModel):
    path: str
    orientation_request_id: str


def _free_bytes(path: Path) -> int:
    return shutil.disk_usage(path).free


_DISK_FULL = "the server's disk is full; try again later"


def _version() -> Optional[str]:
    try:
        from __version__ import __version__  # app root module

        return str(__version__)
    except Exception:  # noqa: BLE001
        return None


def _check_model_folders(settings: ServerSettings) -> dict:
    """Model folders the runs will load (as their run config holds the paths). EDDE only
    logs a missing one to its own log file and carries on degraded, so say it here."""
    try:
        folders = model_folders(settings.base_config, settings.app_root)
    except Exception as exc:  # noqa: BLE001 - a config the check can't read is EDDE's to report
        _logger.warning("Model folder check skipped: %s", exc)
        return {"ok": None, "folders": {}}
    for key, info in folders.items():
        if not info["found"]:
            _logger.warning(
                "Model folder missing: %s = %s (under %s); EDDE runs will fall back without it",
                key, info["path"], settings.app_root,
            )
    return {"ok": all(info["found"] for info in folders.values()), "folders": folders}


def _case_sensitive(settings: ServerSettings) -> bool:
    """Whether the disks holding uploads and EDDE's working copies keep A.pdf and a.pdf
    apart. Both are probed: in Docker they are separate mounts."""
    folders = [settings.jobs_root, settings.app_root / "resized_images"]
    try:
        return all(case_sensitive_fs(f) for f in folders if f.is_dir())
    except OSError as exc:  # can't tell: refusing case variants is the safe side
        _logger.warning("Letter-case probe failed (%s); paths differing only in case are refused", exc)
        return False


def create_app(
    settings: Optional[ServerSettings] = None,
    *,
    start_background: bool = True,
    org_checker: Optional[Callable] = None,
) -> FastAPI:
    settings = settings or load_settings()
    store = BatchStore(settings.jobs_root)
    checker = org_checker or check_org
    worker = Worker(settings, store, org_checker=checker)
    models = _check_model_folders(settings)
    case_sensitive = _case_sensitive(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        stop = asyncio.Event()
        tasks = []
        if start_background:
            # A missing script / Python would otherwise make every file "fail" its attempts.
            if not Path(settings.script_path).is_file():
                raise RuntimeError(f"EDDE script not found: {settings.script_path}")
            if not (shutil.which(settings.python_exe) or Path(settings.python_exe).is_file()):
                raise RuntimeError(f"Python for EDDE runs not found: {settings.python_exe}")
        await asyncio.to_thread(recover, store)
        if start_background:
            # The startup drain runs beside the worker: a slow network never delays serving.
            tasks.append(asyncio.create_task(asyncio.to_thread(drain_cloud_sync, settings)))
            tasks.append(asyncio.create_task(worker.run_forever(stop)))
            tasks.append(asyncio.create_task(maintenance_loop(settings, store, stop)))
        try:
            yield
        finally:
            stop.set()
            await asyncio.to_thread(worker.stop_current)
            for task in tasks:
                try:
                    await asyncio.wait_for(task, timeout=10)
                except (asyncio.TimeoutError, asyncio.CancelledError):
                    task.cancel()

    app = FastAPI(
        title="EDDE Server API",
        version=_version() or "0",
        lifespan=lifespan,
        dependencies=[Security(APIKeyHeader(name="X-API-Key", auto_error=False))],
    )
    app.state.settings, app.state.store, app.state.worker = settings, store, worker
    app.add_middleware(ApiTokenMiddleware, token=settings.api_token)

    # -- errors --------------------------------------------------------------
    @app.exception_handler(ApiError)
    async def _api_error(_req, exc: ApiError):
        return _error(exc.status, exc.code, exc.message, exc.details)

    @app.exception_handler(BadPath)
    async def _bad_path(_req, exc):
        return _error(400, "BAD_PATH", str(exc))

    @app.exception_handler(UnsupportedFileType)
    async def _bad_type(_req, exc):
        return _error(415, "UNSUPPORTED_FILE_TYPE", str(exc))

    @app.exception_handler(NotFound)
    async def _not_found(_req, exc):
        return _error(404, "NOT_FOUND", f"batch {exc.args[0] if exc.args else ''} not found")

    @app.exception_handler(Conflict)
    async def _conflict(_req, exc):
        return _error(409, "CONFLICT", str(exc))

    @app.exception_handler(RequestValidationError)
    async def _invalid(_req, exc):
        return _error(422, "VALIDATION_ERROR", "invalid request", {"errors": exc.errors()})

    @app.exception_handler(OSError)
    async def _os_error(req, exc: OSError):
        if exc.errno == errno.ENOSPC:
            _logger.error("Disk full | %s %s", req.method, req.url.path)
            return _error(507, "INSUFFICIENT_STORAGE", _DISK_FULL)
        _logger.exception("I/O error | %s %s", req.method, req.url.path, exc_info=exc)
        return _error(500, "INTERNAL_ERROR", "internal server error", {"type": type(exc).__name__})

    @app.exception_handler(Exception)
    async def _unexpected(req, exc: Exception):
        # Starlette still re-raises after sending this, so uvicorn logs the traceback.
        return _error(500, "INTERNAL_ERROR", "internal server error", {"type": type(exc).__name__})

    # -- helpers -------------------------------------------------------------
    def paused_until() -> Optional[float]:
        return worker.paused_until if worker.paused_until > time.time() else None

    def summary(batch: dict) -> dict:
        out = {k: v for k, v in batch.items() if k not in ("files", "declared_files")}
        out["counts"] = store.counts(batch)
        out["running"] = worker.busy_batch == batch["batch_id"]
        # While a run is going: the drawing being read, seconds since the run last showed
        # a sign of life, and the silence limit after which it is stopped. Else null.
        out["current"] = worker.activity(batch["batch_id"])
        out["paused_until"] = paused_until()
        return out

    def refuse_case_conflicts(known: List[str], new_paths: List[str]) -> None:
        """409 when a new path differs from another path of the batch only in letter case
        and this server's disk can't keep the two apart. On a case-sensitive disk (the
        droplet) they are two files: EDDE compares names exactly."""
        if case_sensitive:
            return
        new = set(new_paths)
        found = [(first, path) for first, path in case_conflicts([*known, *new_paths]) if path in new]
        if found:
            first, path = found[0]
            raise ApiError(
                409, "PATH_CASE_CONFLICT",
                f"{path!r} differs from {first!r} only in letter case; on this server's disk they "
                "are the same file or folder. Rename one.",
                {"conflicts": [{"existing": a, "path": b} for a, b in found[:50]]},
            )

    def can_receive(batch: dict, rel: str) -> None:
        if batch["status"] != "open":
            raise ApiError(409, "BATCH_NOT_OPEN", f"batch is {batch['status']}; no more files")
        info = (batch.get("files") or {}).get(rel)
        if info and info.get("state") in _TAKEN_STATES:
            raise ApiError(
                409, "FILE_ALREADY_TAKEN", f"{rel} is already {info['state']}", {"state": info["state"]}
            )
        refuse_case_conflicts(
            list(dict.fromkeys([*(batch.get("declared_files") or []), *(batch.get("files") or {})])), [rel]
        )

    def mark_received(batch_id: str, rel: str, source: str, dest: Path, extra: Optional[dict] = None):
        failed_copy = store.failed_dir(batch_id) / rel

        def fn(b):
            can_receive(b, rel)
            b["files"][rel] = {
                "state": "received",
                "attempts": 0,
                "received_at": utc_now(),
                "received_ts": time.time(),
                "source": source,
                "error": None,
                **(extra or {}),
            }

        try:
            store.update(batch_id, fn)
        except ApiError:
            dest.unlink(missing_ok=True)
            raise
        failed_copy.unlink(missing_ok=True)

    def ensure_space(incoming_bytes: int) -> None:
        """Refuse a file that would leave less than min_free_mb on the jobs disk (EDDE's
        working copies and workbooks need room too)."""
        free = _free_bytes(settings.jobs_root)
        floor = settings.min_free_mb * 1024 * 1024
        if free - max(0, incoming_bytes) < floor:
            raise ApiError(507, "INSUFFICIENT_STORAGE", _DISK_FULL,
                           {"free_mb": free // (1024 * 1024), "min_free_mb": settings.min_free_mb})

    def declared_length(request: Request) -> int:
        try:
            return int(request.headers.get("content-length") or 0)
        except ValueError:
            return 0

    async def receive_body(request: Request, dest: Path) -> int:
        limit = settings.max_file_mb * 1024 * 1024
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_name(f"{dest.name}.{uuid.uuid4().hex}.part")
        size = 0
        try:
            with open(part, "wb") as fh:
                async for chunk in request.stream():
                    size += len(chunk)
                    if size > limit:
                        raise ApiError(413, "FILE_TOO_LARGE", f"file is over {settings.max_file_mb} MB")
                    fh.write(chunk)
            if size == 0:
                raise ApiError(400, "EMPTY_FILE", "empty upload")
            os.replace(part, dest)
        except ClientDisconnect:
            part.unlink(missing_ok=True)
            raise ApiError(400, "UPLOAD_INTERRUPTED", "client disconnected during upload") from None
        except OSError as exc:
            part.unlink(missing_ok=True)
            if exc.errno == errno.ENOSPC:
                raise ApiError(507, "INSUFFICIENT_STORAGE", _DISK_FULL) from None
            raise
        except BaseException:
            part.unlink(missing_ok=True)
            raise
        return size

    def run_org_check(batch: dict) -> dict:
        claim = batch.get("org_db_claim") or ""
        files = batch.get("declared_files") or list(batch.get("files") or {})
        try:
            result = checker(batch["folder_name"], files, claim)
        except Exception as exc:  # noqa: BLE001 - detection trouble never blocks a batch
            _logger.warning("Org check failed | batch=%s error=%s", batch["batch_id"], exc)
            result = {"status": "unverified", "org_db": claim or None, "claim": claim or None,
                      "detected": {}, "error": str(exc)}

        def apply(b):
            b["org_check"] = result
            b["org_db"] = result.get("org_db")
            b["needs_org_confirmation"] = result.get("status") == "mismatch"

        return store.update(batch["batch_id"], apply)

    def created_body(batch: dict) -> dict:
        return {
            "batch_id": batch["batch_id"],
            "status": batch["status"],
            "org_check": batch["org_check"],
            "org_db": batch["org_db"],
            "needs_org_confirmation": batch["needs_org_confirmation"],
        }

    def check_declared(files: List[str]) -> None:
        bad = []
        for name in files:
            try:
                check_extension(name)
            except UnsupportedFileType:
                bad.append(name)
        if bad:
            raise ApiError(415, "UNSUPPORTED_FILE_TYPE", "some files are not accepted types", {"files": bad[:50]})

    # -- routes --------------------------------------------------------------
    @app.get("/")
    def root(request: Request):
        if settings.api_token and not token_matches(request.headers, settings.api_token):
            # Public health check: no batch ids, queue or paths without the token.
            return {"status": "running", "service": "edde-server", "version": _version()}
        share = settings.orientation_jobs_dir
        depth = sum(
            1
            for b in store.list()
            if b.get("status") not in TERMINAL_BATCH_STATES
            and any(f.get("state") in PENDING_FILE_STATES for f in (b.get("files") or {}).values())
        )
        return {
            "status": "running",
            "service": "edde-server",
            "version": _version(),
            "orientation_share": bool(share and Path(share).is_dir()),
            "queue_depth": depth,
            "running_batch": worker.busy_batch,
            "paused_until": paused_until(),
            "last_models_line": worker.last_models_line,
            "models": models,
            "case_sensitive_paths": case_sensitive,
        }

    @app.post("/batches", status_code=201)
    def create_batch(body: BatchCreate):
        check_declared(body.files)
        refuse_case_conflicts([], list(dict.fromkeys(safe_relative_path(f) for f in body.files)))
        user_id = echo_user_id(body.user_id)
        if body.user_id and not user_id:
            _logger.warning("Batch user_id ignored: not a 24-hex Echo user id")
        batch = store.create(
            body.folder_name, body.files, body.org_db_claim, body.client_ref, body.sealed, body.immediate,
            user_id=user_id,
        )
        return created_body(run_org_check(batch))

    @app.get("/batches")
    def list_batches(client_ref: Optional[str] = None):
        return {"batches": [summary(b) for b in store.list(client_ref)]}

    @app.get("/batches/{batch_id}")
    def get_batch(batch_id: str):
        return summary(store.get(batch_id))

    @app.put("/batches/{batch_id}/files", status_code=201)
    async def upload_file(batch_id: str, request: Request, path: str = Query(...)):
        rel = safe_relative_path(path)
        check_extension(rel)
        can_receive(store.get(batch_id), rel)
        ensure_space(declared_length(request))
        dest = store.incoming_dir(batch_id) / rel
        size = await receive_body(request, dest)
        mark_received(batch_id, rel, "upload", dest)
        return {"path": rel, "state": "received", "bytes": size}

    @app.post("/batches/{batch_id}/files/from-orientation", status_code=201)
    def from_orientation(batch_id: str, body: FromOrientation):
        share = settings.orientation_jobs_dir
        if not share or not Path(share).is_dir():
            raise ApiError(404, "ORIENTATION_SHARE_OFF", "orientation storage is not shared here; upload the file")
        rel = safe_relative_path(body.path)
        check_extension(rel)
        can_receive(store.get(batch_id), rel)
        try:
            src = orientation_output(Path(share), body.orientation_request_id)
        except LookupError as exc:
            raise ApiError(404, "ORIENTATION_JOB_NOT_FOUND", str(exc)) from None
        except RuntimeError as exc:
            raise ApiError(409, "ORIENTATION_JOB_NOT_DONE", str(exc)) from None
        if src.suffix.lower() != Path(rel).suffix.lower():
            raise ApiError(
                409, "EXTENSION_MISMATCH",
                f"orientation output is {src.suffix}, but the path names {Path(rel).suffix}",
                {"orientation_output": src.name},
            )
        ensure_space(src.stat().st_size)
        dest = store.incoming_dir(batch_id) / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_name(f"{dest.name}.{uuid.uuid4().hex}.part")
        try:
            shutil.copyfile(src, part)
            os.replace(part, dest)
        except BaseException:
            part.unlink(missing_ok=True)
            raise
        mark_received(batch_id, rel, "orientation", dest,
                      {"orientation_request_id": body.orientation_request_id})
        return {"path": rel, "state": "received", "bytes": dest.stat().st_size}

    @app.post("/batches/{batch_id}/seal")
    def seal_batch(batch_id: str):
        def fn(b):
            if b["status"] in TERMINAL_BATCH_STATES:
                raise ApiError(409, "BATCH_FINISHED", f"batch is {b['status']}")
            if b["status"] == "open":
                b["status"], b["sealed_at"] = "sealed", utc_now()

        return summary(store.update(batch_id, fn))

    @app.post("/batches/{batch_id}/org")
    def pick_org(batch_id: str, body: OrgPick):
        return summary(store.update(batch_id, lambda b: resolve_org(b, body.org_db)))

    @app.get("/batches/{batch_id}/files")
    def list_files(batch_id: str, state: Optional[str] = None,
                   offset: int = Query(0, ge=0), limit: int = Query(1000, ge=1, le=10000)):
        files = [
            {"path": rel, **info}
            for rel, info in sorted((store.get(batch_id).get("files") or {}).items())
            if state is None or info.get("state") == state
        ]
        return {"files": files[offset: offset + limit], "total": len(files)}

    @app.get("/batches/{batch_id}/rows")
    def get_rows(batch_id: str, after: int = Query(0, ge=0), limit: int = Query(500, ge=1, le=5000)):
        batch = store.get(batch_id)
        items, last = read_rows(store.rows_path(batch_id), after=after, limit=limit)
        rows = [{"seq": seq, "source_file": source_file_for(row, batch), "row": row} for seq, row in items]
        return {
            "rows": rows,
            "next_after": rows[-1]["seq"] if rows else after,
            "last_seq": last,
            "batch_status": batch["status"],
        }

    @app.get("/batches/{batch_id}/cleaned-rows")
    def get_cleaned_rows(batch_id: str, request: Request):
        """EDDE's own cleaned rows (Echo field names) with source_file: the booklet source.
        A snapshot, refreshed at each wave end: replace, don't append. Final when the batch
        is finished. ETag / If-None-Match makes an unchanged poll a 304."""
        batch = store.get(batch_id)
        running = worker.busy_batch == batch_id
        if not running and cleaned.is_stale(store, batch):  # e.g. after a restart
            cleaned.refresh(store, batch, ((batch.get("waves") or [{}])[-1]).get("n", 0))
        snap = cleaned.read(store, batch_id)
        if snap is None:
            raise ApiError(404, "NOT_READY", "no cleaned rows yet: EDDE writes them at the end of each wave")
        final = (batch["status"] in TERMINAL_BATCH_STATES and not running
                 and not cleaned.is_stale(store, batch))
        etag = f'"{snap["source_mtime_ns"]}-{int(final)}"'
        if request.headers.get("if-none-match") == etag:
            return Response(status_code=304, headers={"ETag": etag})
        body = {
            "batch_id": batch_id,
            "batch_status": batch["status"],
            "final": final,
            "wave": snap["wave"],
            "made_at": snap["made_at"],
            "columns": snap["columns"],
            "rows": snap["rows"],
        }
        return JSONResponse(body, headers={"ETag": etag})

    @app.get("/batches/{batch_id}/download/{kind}")
    def download(batch_id: str, kind: str):
        batch = store.get(batch_id)
        folder = batch["folder_name"]
        work = store.work_dir(batch_id, folder)
        final = "true" if (batch["status"] in TERMINAL_BATCH_STATES and worker.busy_batch != batch_id) else "false"
        headers = {"X-EDDE-Final": final}
        if kind in _DOWNLOADS:
            path = work / _DOWNLOADS[kind].format(folder=folder)
            if not path.is_file():
                raise ApiError(404, "NOT_READY", f"{path.name} does not exist yet")
            return FileResponse(path, filename=path.name, headers=headers)
        if kind == "box":
            boxes = sorted(work.rglob("*_box.xlsx"))
            if not boxes:
                raise ApiError(404, "NOT_READY", "no _box.xlsx yet")
            tmp = store.batch_dir(batch_id) / f"download-{uuid.uuid4().hex}.zip"
            with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zf:
                for box in boxes:
                    zf.write(box, box.relative_to(work).as_posix())
            return FileResponse(tmp, filename=f"{folder}_box.zip", headers=headers,
                                background=BackgroundTask(tmp.unlink, missing_ok=True))
        if kind == "3d":
            # the 3D models a wave built ([MODEL3D] enabled = 1 in config.ini), without the drawings'
            # own copies (the client has them)
            root3d = work / ".edde_vision" / "3d"
            files = [p for p in sorted(root3d.rglob("*")) if p.is_file() and p.suffix.lower() != ".pdf"] \
                if root3d.is_dir() else []
            if not files:
                raise ApiError(404, "NOT_READY", "no 3D models yet ([MODEL3D] enabled = 1 in config.ini builds them)")
            tmp = store.batch_dir(batch_id) / f"download-{uuid.uuid4().hex}.zip"
            with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zf:
                for p in files:
                    zf.write(p, p.relative_to(root3d).as_posix())
            return FileResponse(tmp, filename=f"{folder}_3d.zip", headers=headers,
                                background=BackgroundTask(tmp.unlink, missing_ok=True))
        raise ApiError(404, "UNKNOWN_DOWNLOAD", "kind must be combined, cleaned, box or 3d")

    @app.delete("/batches/{batch_id}")
    def delete_batch(batch_id: str):
        store.update(batch_id, lambda b: b.update(cancel_requested=True, status="cancelled"))
        worker.cancel(batch_id)
        store.delete(batch_id, [resized_dir_for(settings, batch_id)])
        return {"deleted": batch_id}

    @app.post("/process", status_code=202)
    async def process_one(
        request: Request,
        folder_name: str = Query(...),
        filename: str = Query(...),
        org_db_claim: str = "",
        client_ref: str = "",
    ):
        rel = safe_relative_path(filename)
        check_extension(rel)
        ensure_space(declared_length(request))
        batch = store.create(folder_name, [rel], org_db_claim, client_ref)
        batch_id = batch["batch_id"]
        try:
            dest = store.incoming_dir(batch_id) / rel
            await receive_body(request, dest)
            mark_received(batch_id, rel, "upload", dest)
            batch = await asyncio.to_thread(run_org_check, store.get(batch_id))
            batch = store.update(batch_id, lambda b: b.update(status="sealed", sealed_at=utc_now()))
        except BaseException:
            store.delete(batch_id)
            raise
        return created_body(batch)

    return app


def configure_logging() -> None:
    """Send edde_server's own log lines (waves, org checks, drains) to the console.

    uvicorn configures only its loggers, so without this "Wave … started/ended" is lost.
    Idempotent: a second call (uvicorn reload) adds no second handler.
    """
    logger = logging.getLogger("edde_server")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s | %(message)s"))
        logger.addHandler(handler)


def get_app() -> FastAPI:
    """uvicorn factory: real settings from config.ini / environment. Refuses to start
    without an API token (auth.require_token)."""
    configure_logging()
    settings = load_settings()
    require_token(settings.api_token, os.environ)
    return create_app(settings)
