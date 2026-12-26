"""
The wave worker (learning/16 §5.4): one EDDE subprocess at a time.

A wave moves up to wave_size received files into the batch's work folder,
writes that run's config.ini, and runs the unchanged EDDE script on the folder.
EDDE's own resume skips files already done, so later waves (and re-runs after
a crash) only process what is new.
"""

from __future__ import annotations

import asyncio
import logging
import os
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional

from . import cleaned
from .attribution import ENV_SOURCE_USER_ID, attribution_env
from .progress import parse_line
from .rows import read_rows, source_file_for
from .runconfig import incremental_every, write_run_config
from .settings import ServerSettings
from .store import (
    PENDING_FILE_STATES,
    TERMINAL_BATCH_STATES,
    BatchStore,
    NotFound,
    utc_now,
)

_logger = logging.getLogger(__name__)
# Files already in work/ that the next wave must (re)run: they were queued when a
# run stopped early (Azure auth pause, server restart) or failed once.
_IN_WORK_PENDING = ("queued", "retrying")
_ALL_ROWS = 10**12
# How often a run is checked for signs of life (sooner when the limit is short).
_WATCH_INTERVAL_S = 5.0


def _waits_alone(info: dict) -> bool:
    """A drawing that stopped a run ("solo") and still owes its try alone. It is kept
    in held/, out of every other run, so one bad drawing cannot stop the rest twice."""
    return bool(info.get("solo")) and info.get("state") in _IN_WORK_PENDING


def _log_bytes(logs_dir: Path, since: float) -> int:
    """Bytes in the pipeline log files written since the run began. EDDE logs every
    step of a drawing (each page before and after its Azure call) to
    logs/logs_<start>.txt while printing nothing, so growth here is a sign of life."""
    total = 0
    try:
        with os.scandir(logs_dir) as entries:
            for entry in entries:
                try:
                    # os.stat, not entry.stat(): a directory listing can lag behind a
                    # file another process still holds open (Windows).
                    info = os.stat(entry.path)
                except OSError:
                    continue
                if max(info.st_mtime, info.st_ctime) >= since - 2:
                    total += info.st_size
    except OSError:
        return 0
    return total


def restore_broken_workbooks(backup_dir: Path, work_dir: Path) -> List[str]:
    """Copy back each backed-up workbook whose current copy no longer opens (L12)."""
    import openpyxl

    restored = []
    backup_dir = Path(backup_dir)
    for saved in sorted(backup_dir.rglob("*.xlsx")):
        rel = saved.relative_to(backup_dir)
        target = Path(work_dir) / rel
        try:
            openpyxl.load_workbook(target, read_only=True).close()
            continue
        except Exception:  # noqa: BLE001 - any failure to open means broken
            pass
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(saved, target)
        restored.append(rel.as_posix())
        _logger.warning("Restored workbook from wave backup | %s", target)
    return restored


def _rel(path: Path, root: Path) -> str:
    return os.path.relpath(Path(path).resolve(), root)


def _says_something(line: Optional[str]) -> bool:
    """False for blank lines and the script's banner lines of '=' or '─'."""
    return bool(line) and any(ch.isalnum() for ch in line)


def _is_error_line(line: str) -> bool:
    """An output line worth keeping as a drawing's error ("Error processing image: …",
    a traceback), not torch's NNPACK warnings, which print on every drawing."""
    text = line.strip().lower()
    return (
        _says_something(text)
        and ("error" in text or "traceback" in text)
        and "nnpack" not in text
    )


def queue_base_dir(settings: ServerSettings) -> Path:
    """The folder holding sync_queue/ for the base config, as cloud_sync resolves it.

    Every run config pins this, so EDDE runs queue where the server's drain looks
    (cloud_sync.config.resolved_queue_root: sync_queue_dir, else the config's folder).
    """
    import configparser

    cp = configparser.ConfigParser(interpolation=None)
    try:
        cp.read(settings.base_config, encoding="utf-8")
    except (configparser.Error, OSError, UnicodeDecodeError):
        pass
    base = Path(settings.base_config).parent
    raw = cp.get("CLOUD_SYNC_SETTINGS", "sync_queue_dir", fallback="").strip()
    if raw:
        path = Path(raw).expanduser()
        return (path if path.is_absolute() else base / path).resolve()
    return base.resolve()


class Worker:
    def __init__(
        self,
        settings: ServerSettings,
        store: BatchStore,
        *,
        clock: Callable[[], float] = time.time,
        org_checker: Optional[Callable] = None,
    ):
        self.settings = settings
        self.store = store
        self.clock = clock
        self.org_checker = org_checker
        self.paused_until = 0.0
        self.last_models_line: Optional[str] = None
        self._stopping = False  # server shutdown: no new waves, cut wave re-queued
        self._skip_until: Dict[str, float] = (
            {}
        )  # batch -> time its failed wave may be retried
        self._proc: Optional[subprocess.Popen] = None
        self._proc_batch: Optional[str] = None
        self._activity: Optional[dict] = (
            None  # the running wave's drawing and last sign of life
        )
        self._proc_lock = threading.Lock()
        self._idle = threading.Event()
        self._idle.set()

    # -- choosing ------------------------------------------------------------
    def pick_next_batch(self) -> Optional[str]:
        now = self.clock()
        if self.paused_until > now:
            return None
        best = None
        alone = None  # a batch left with only drawings to try alone: after every other batch
        for batch in self.store.list():
            if (
                batch.get("status") in TERMINAL_BATCH_STATES
                or batch.get("needs_org_confirmation")
                or batch.get("cancel_requested")
                or self._skip_until.get(batch["batch_id"], 0) > now
            ):
                continue
            files = list((batch.get("files") or {}).values())
            received = [f for f in files if f.get("state") == "received"]
            held = [f for f in files if _waits_alone(f)]
            in_work = [
                f
                for f in files
                if f.get("state") in _IN_WORK_PENDING and not f.get("solo")
            ]
            sealed = batch.get("status") == "sealed"
            pending = received + in_work
            if not pending:
                if (
                    sealed and not held
                ):  # nothing left to run: the wave just closes the batch
                    return batch["batch_id"]
                if sealed:
                    waited = min(float(f.get("received_ts") or 0) for f in held)
                    if alone is None or waited < alone[0]:
                        alone = (waited, batch["batch_id"])
                continue
            oldest = min(float(f.get("received_ts") or 0) for f in pending)
            ready = (
                bool(in_work)
                or sealed
                or bool(batch.get("immediate"))
                or len(received) >= self.settings.wave_size
                or now - oldest >= self.settings.wave_max_wait_s
            )
            if ready and (best is None or oldest < best[0]):
                best = (oldest, batch["batch_id"])
        if best:
            return best[1]
        return alone[1] if alone else None

    # -- one wave ------------------------------------------------------------
    def run_wave(self, batch_id: str) -> Optional[dict]:
        self._idle.clear()
        try:
            return self._run_wave(batch_id)
        except NotFound:
            _logger.info("Batch %s disappeared during its wave (cancelled)", batch_id)
            return None
        finally:
            self._idle.set()

    def _recheck_org(self, batch: dict) -> bool:
        """True when the wave may go ahead (learning/16 §5.5, 'unverified')."""
        check = batch.get("org_check") or {}
        if check.get("status") != "unverified" or batch.get("waves"):
            return True
        checker = self.org_checker
        if checker is None:
            from .org_check import check_org as checker
        files = list(batch.get("files") or {}) or list(
            batch.get("declared_files") or []
        )
        result = checker(batch["folder_name"], files, batch.get("org_db_claim") or "")

        def apply(b):
            b["org_check"] = result
            b["org_db"] = result.get("org_db")
            b["needs_org_confirmation"] = result.get("status") == "mismatch"

        updated = self.store.update(batch["batch_id"], apply)
        return not updated["needs_org_confirmation"]

    def _run_wave(self, batch_id: str) -> Optional[dict]:
        settings, store = self.settings, self.store
        if self._stopping:
            return None
        batch = store.get(batch_id)
        if not self._recheck_org(batch):
            return None
        batch = store.get(batch_id)
        folder = batch["folder_name"]
        work = store.work_dir(batch_id, folder)
        files = batch.get("files") or {}
        received = sorted(
            (rel for rel, f in files.items() if f.get("state") == "received"),
            key=lambda rel: (float(files[rel].get("received_ts") or 0), rel),
        )[: settings.wave_size]
        in_work = [
            rel
            for rel, f in files.items()
            if f.get("state") in _IN_WORK_PENDING and not f.get("solo")
        ]
        held = sorted(
            (rel for rel, f in files.items() if _waits_alone(f)),
            key=lambda rel: (float(files[rel].get("received_ts") or 0), rel),
        )
        # A received file whose upload copy is gone (e.g. a re-upload that lost a race
        # with seal) fails on its own; it must never stop the wave, or the batch.
        missing = [
            rel
            for rel in received
            if not (store.incoming_dir(batch_id) / rel).is_file()
        ]
        if missing:

            def fail_missing(b):
                for rel in missing:
                    b["files"][rel].update(
                        state="failed",
                        error="upload missing on the server; upload it again",
                    )

            store.update(batch_id, fail_missing)
            received = [rel for rel in received if rel not in missing]
        wave_files = received + in_work
        # Everything else in the batch is through: the oldest held drawing gets its try alone.
        solo = not wave_files and bool(held) and batch.get("status") == "sealed"
        if solo:
            wave_files = held[:1]
        if not wave_files:
            store.update(batch_id, self._close_if_finished)
            return None
        # EDDE reads whatever is in the work folder, so a held drawing is in it only
        # for its own run (it can be left there by a restart or an Azure pause).
        for rel in held:
            here, aside = work / rel, store.held_dir(batch_id) / rel
            src, dst = (aside, here) if solo and rel == wave_files[0] else (here, aside)
            if src.is_file():
                dst.parent.mkdir(parents=True, exist_ok=True)
                os.replace(src, dst)

        n = len(batch.get("waves") or []) + 1
        run_dir = store.runs_dir(batch_id) / str(n)
        backup = run_dir / "backup"
        for saved in work.rglob("*.xlsx"):
            target = backup / saved.relative_to(work)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(saved, target)
        for rel in received:
            src, dst = store.incoming_dir(batch_id) / rel, work / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            os.replace(src, dst)

        def queue(b):
            for rel in received:
                b["files"][rel]["state"] = "queued"

        batch = store.update(batch_id, queue)
        rows_path = store.rows_path(batch_id)
        rows_before = read_rows(rows_path, after=_ALL_ROWS)[1]
        config = write_run_config(
            settings.base_config,
            run_dir / "config.ini",
            org_db=batch.get("org_db"),
            incremental_every=incremental_every(
                batch.get("rows_count") or 0, settings.wave_size
            ),
            sync_queue_dir=queue_base_dir(settings),
        )
        wave = {
            "n": n,
            "started_at": utc_now(),
            "ended_at": None,
            "files": wave_files,
            "exit_code": None,
            "models_line": None,
            "azure_auth_failed": False,
            "rows_before": rows_before,
            "rows_after": rows_before,
            "interrupted": False,
            "solo": solo,
            # Longest silence allowed before the run is stopped.
            "limit_s": (
                settings.solo_timeout_s if solo else settings.per_drawing_timeout_s
            ),
            "stop_reason": None,  # "stalled" | "time limit" when the server stopped the run
            "culprit": None,  # the drawing being read when the run stopped or crashed
            "read": [],  # drawings EDDE finished reading in this run, in order
            "file_errors": {},  # a drawing's own last error line, by file (not persisted)
        }
        store.update(batch_id, lambda b: b["waves"].append(dict(wave)))
        _logger.info(
            "Wave %s/%d started | files=%d%s",
            batch_id,
            n,
            len(wave_files),
            " (alone)" if solo else "",
        )
        exit_code, last_line = self._run_process(
            batch_id, work, config, rows_path, run_dir, wave
        )
        wave["exit_code"] = exit_code
        wave["ended_at"] = utc_now()
        if wave["interrupted"] or exit_code != 0:
            restore_broken_workbooks(backup, work)
        return self._finish_wave(batch_id, wave, last_line)

    def _run_process(self, batch_id, work, config, rows_path, run_dir, wave):
        settings = self.settings
        root = settings.app_root.resolve()
        env = dict(os.environ)
        env.update(
            EDDE_INPUT_DIR=_rel(work, root),
            EDDE_CONFIG_INI=_rel(config, root),
            EDDE_ROW_SINK=_rel(rows_path, root),
            PYTHONIOENCODING="utf-8",
            PYTHONUNBUFFERED="1",
        )
        # The wizard user who submitted the batch (source_user_id), never one inherited from the server.
        env.pop(ENV_SOURCE_USER_ID, None)
        env.update(attribution_env(self.store.get(batch_id)))
        by_name: Dict[str, str] = {}
        for rel in wave["files"]:
            by_name.setdefault(os.path.basename(rel), rel)
        last_line = ""
        current = None  # the wave file EDDE's output is about now
        rows_size = self._size(rows_path)
        limit = float(wave["limit_s"])
        started = time.time()
        # "at": the last sign of life (monotonic clock). The reader below moves it on
        # every output line, the watcher on a new row or a new pipeline log line.
        activity = {
            "at": time.monotonic(),
            "file": None,
            "since": None,
            "limit_s": limit,
            "solo": bool(wave.get("solo")),
        }
        with open(run_dir / "stdout.txt", "w", encoding="utf-8") as log:
            try:
                proc = subprocess.Popen(
                    [settings.python_exe, str(settings.script_path)],
                    cwd=root,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                )
            except OSError as exc:  # the server's install, not the files
                wave["start_error"] = f"could not start EDDE: {exc}"
                log.write(wave["start_error"] + "\n")
                return None, wave["start_error"]
            with self._proc_lock:
                self._proc, self._proc_batch, self._activity = proc, batch_id, activity
            # Total limit for the run, however alive it looks: the backstop. In a small
            # wave it is never shorter than a try alone would get, so a long drawing that
            # keeps logging is not cut short just because few files ran with it.
            total = limit * max(1, len(wave["files"]))
            if not wave.get("solo"):
                total = max(total, settings.solo_timeout_s)
            timer = threading.Timer(
                total, self._stop_run, args=(proc, wave, "time limit")
            )
            timer.start()
            watching = threading.Event()
            logs_dir = root / "logs"

            def watch() -> None:
                """Stop the run once it has shown no sign of life for `limit` seconds."""
                signs = None
                while not watching.wait(min(_WATCH_INTERVAL_S, limit / 4)):
                    now, seen = time.monotonic(), (
                        self._size(rows_path),
                        _log_bytes(logs_dir, started),
                    )
                    if seen != signs:
                        signs, activity["at"] = seen, now
                    elif now - activity["at"] > limit:
                        self._stop_run(proc, wave, "stalled")
                        return

            watcher = threading.Thread(
                target=watch, name="edde-wave-watch", daemon=True
            )
            watcher.start()
            try:
                for raw in proc.stdout:  # type: ignore[union-attr]
                    line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
                    activity["at"] = time.monotonic()
                    log.write(line + "\n")
                    log.flush()
                    if line.strip():
                        last_line = line.strip()
                    # EDDE appends a drawing's row before its next line: the file is done
                    # now, not when the whole wave ends (states and counts follow the rows).
                    size = self._size(rows_path)
                    if size != rows_size:
                        rows_size = size
                        self._mark_done_from_rows(
                            batch_id, rows_path, wave["rows_before"]
                        )
                    kind, value = parse_line(line)
                    if kind == "processing":
                        # The drawing EDDE is on now. An unknown name (not a wave file)
                        # still ends the previous drawing's turn.
                        activity["file"] = current = by_name.get(value)
                        activity["since"] = utc_now()
                        if value in by_name:
                            self._mark(batch_id, by_name[value], "processing")
                    elif current and _is_error_line(line):
                        # Kept for this drawing: if it ends without a row, this says why.
                        wave["file_errors"][current] = line.strip()
                    elif kind == "completed":
                        # Read, but its row is written after this line (see _finish_wave).
                        if activity["file"]:
                            wave["read"].append(activity["file"])
                        activity["file"] = activity["since"] = None
                    elif kind == "model":
                        wave["models_line"] = self.last_models_line = value
                    elif kind == "azure_auth":
                        wave["azure_auth_failed"] = True
                exit_code = proc.wait()
            finally:
                timer.cancel()
                watching.set()
                watcher.join(timeout=5)
                # Named here, used by _finish_wave only when the run stopped or crashed.
                wave["culprit"] = activity["file"]
                with self._proc_lock:
                    self._proc = self._proc_batch = self._activity = None
        return exit_code, last_line

    def _stop_run(self, proc: subprocess.Popen, wave: dict, reason: str) -> None:
        if wave.get("stop_reason"):
            return
        wave["interrupted"] = True
        wave["stop_reason"] = reason
        _logger.warning("Wave %s stopped (%s); killing EDDE", wave.get("n"), reason)
        proc.kill()

    def activity(self, batch_id: str) -> Optional[dict]:
        """What the running wave of this batch is doing, for GET /batches/{id}: the
        drawing being read and how long the run has shown no sign of life. None when
        this batch has no run going."""
        with self._proc_lock:
            current = self._activity if self._proc_batch == batch_id else None
            if current is None:
                return None
            return {
                "file": current["file"],
                "file_started_at": current["since"],
                "silent_for_s": round(max(0.0, time.monotonic() - current["at"]), 1),
                "limit_s": current["limit_s"],
                "solo": current["solo"],
            }

    @staticmethod
    def _size(path: Path) -> int:
        try:
            return os.stat(path).st_size
        except OSError:
            return 0

    def _mark_done_from_rows(
        self, batch_id: str, rows_path: Path, rows_before: int
    ) -> None:
        rows, last_seq = read_rows(rows_path, after=rows_before, limit=_ALL_ROWS)

        def fn(b):
            b["rows_count"] = last_seq
            files = b["files"]
            for _, row in rows:
                rel = source_file_for(row, b)
                if rel in files:
                    files[rel].update(state="done", error=None)

        try:
            self.store.update(batch_id, fn)
        except NotFound:
            pass

    def _mark(self, batch_id: str, rel: str, state: str) -> None:
        def fn(b):
            info = b["files"].get(rel)
            if info and info.get("state") not in ("done", "failed"):
                info["state"] = state

        try:
            self.store.update(batch_id, fn)
        except NotFound:
            pass

    def _finish_wave(self, batch_id: str, wave: dict, last_line: str) -> dict:
        settings, store = self.settings, self.store
        batch = store.get(batch_id)
        rows, rows_after = read_rows(
            store.rows_path(batch_id), after=wave["rows_before"], limit=_ALL_ROWS
        )
        wave["rows_after"] = rows_after
        done = {source_file_for(row, batch) for _, row in rows} - {None}
        # Azure refusing our key, or EDDE not starting at all, is the server's problem:
        # pause every batch and count no attempt against the files.
        azure = wave["azure_auth_failed"] or bool(wave.get("start_error"))
        # Stopped for a server shutdown: not the files' fault, so no attempt counts.
        stopped = self._stopping and (wave["interrupted"] or wave["exit_code"] != 0)
        if stopped:
            wave["interrupted"] = True
        if azure:
            self.paused_until = self.clock() + settings.azure_pause_s
            _logger.error(
                "%s; waves paused for %ss",
                wave.get("start_error") or "Azure authentication failed",
                settings.azure_pause_s,
            )
        # A run that was stopped or crashed did not get to the drawings after the one it
        # was on, so only that one (the culprit) is charged an attempt; the rest go back
        # to the queue untouched. A run that ended on its own went through every file:
        # a file without a row then really failed, as before.
        cut = wave["interrupted"] or wave["exit_code"] != 0
        culprit = (
            wave.get("culprit") if cut and wave.get("culprit") not in done else None
        )
        # Between drawings: EDDE writes a drawing's row after its "Completed in" line. If
        # exactly one drawing was read and has no row, the run was still on that one.
        read = list(dict.fromkeys(wave.pop("read", [])))
        file_errors = wave.pop("file_errors", {}) or {}
        unsaved = [rel for rel in read if rel not in done]
        if cut and culprit is None and len(unsaved) == 1:
            culprit = unsaved[0]
        wave["culprit"] = culprit
        # Cut with nobody to blame: if the run still read something, trying again gets
        # further. If it read nothing (it died before any drawing), every file is charged,
        # so a server that cannot run EDDE ends in "failed" instead of retrying for ever.
        spare_others = cut and (culprit is not None or rows_after > wave["rows_before"])
        failed_moves, held_moves = [], []

        def fn(b):
            files = b["files"]
            for rel in done:
                if rel in files:
                    files[rel].update(state="done", error=None)
            b["rows_count"] = rows_after
            for rel in wave["files"]:
                info = files.get(rel)
                if not info or info["state"] == "done":
                    continue
                if azure or stopped or (spare_others and rel != culprit):
                    info["state"] = "queued"
                    continue
                info["attempts"] = int(info.get("attempts") or 0) + 1
                info["error"] = (
                    self._cut_error(wave, last_line)
                    if rel == culprit
                    else self._no_row_error(
                        wave, file_errors.get(rel), last_line, rel in read
                    )
                )
                if info["attempts"] >= settings.max_attempts:
                    info["state"] = "failed"
                    failed_moves.append(rel)
                else:
                    info["state"] = "retrying"
                    if (
                        rel == culprit
                    ):  # its next try is alone, after the rest of the batch
                        info["solo"] = True
                        held_moves.append(rel)
            if azure:
                b["last_error"] = (
                    wave.get("start_error") or "Azure authentication failed"
                )
            b["waves"][-1] = dict(wave)
            self._close_if_finished(b)

        store.update(batch_id, fn)
        work = store.work_dir(batch_id, batch["folder_name"])
        moves = [(rel, store.failed_dir(batch_id)) for rel in failed_moves]
        moves += [(rel, store.held_dir(batch_id)) for rel in held_moves]
        for rel, folder in moves:
            src, dst = work / rel, folder / rel
            if src.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                os.replace(src, dst)
        # EDDE has rewritten <Folder>_combined_dataclean.xlsx; the process is gone, so the
        # file is complete. Snapshot it for GET /cleaned-rows (the wizard's booklet).
        try:
            cleaned.refresh(store, store.get(batch_id), wave["n"])
        except Exception:  # noqa: BLE001 - a snapshot problem must never fail the wave
            _logger.exception("Cleaned rows snapshot failed for %s", batch_id)
        _logger.info(
            "Wave %s/%d ended | exit=%s rows=%d->%d done=%d",
            batch_id,
            wave["n"],
            wave["exit_code"],
            wave["rows_before"],
            rows_after,
            len(done),
        )
        return wave

    @staticmethod
    def _cut_error(wave: dict, last_line: str) -> str:
        """Why the drawing a cut run was on is charged an attempt, in plain words."""
        if wave.get("stop_reason") == "stalled":
            return f"stopped: no progress for {float(wave['limit_s']):.0f} s while reading this drawing"
        if wave.get("stop_reason") == "time limit":
            return "stopped: the run passed its time limit while reading this drawing"
        detail = f": {last_line}" if _says_something(last_line) else ""
        return f"the run ended (exit code {wave['exit_code']}) while reading this drawing{detail}"

    @staticmethod
    def _no_row_error(
        wave: dict, own_line: Optional[str], last_line: str, was_read: bool
    ) -> str:
        """Why a file ended its run without a row, in plain words: the drawing's own error
        line when EDDE printed one. The run's last line helps only when the run failed, and
        never when it is the script's closing line of '=' (it used to be stored as the error).
        """
        if own_line:
            return own_line
        if not (wave["interrupted"] or wave["exit_code"] != 0):
            if was_read:
                return (
                    "no row: EDDE read this drawing to the end but wrote no row for it"
                )
            return "no row: EDDE finished the run without reading this drawing"
        if _says_something(last_line):
            return last_line
        return f"no row (exit code {wave['exit_code']})"

    @staticmethod
    def _close_if_finished(batch: dict) -> None:
        if batch.get("status") != "sealed":
            return
        states = [f.get("state") for f in (batch.get("files") or {}).values()]
        if any(s in PENDING_FILE_STATES for s in states):
            return
        batch["status"] = "completed" if (not states or "done" in states) else "failed"
        batch["completed_at"] = utc_now()

    # -- control -------------------------------------------------------------
    WAVE_ERROR_BACKOFF_S = 60.0

    def wave_failed(self, batch_id: str, exc: BaseException) -> None:
        """A wave raised: record it and leave the batch alone for a while, so one
        broken batch never starves the others."""
        self._skip_until[batch_id] = self.clock() + self.WAVE_ERROR_BACKOFF_S
        _logger.error("Wave for batch %s raised: %s", batch_id, exc, exc_info=exc)

        def fn(b):
            b["last_error"] = f"wave error: {exc}"
            if b.get("waves") and not b["waves"][-1].get("ended_at"):
                b["waves"][-1].update(
                    ended_at=utc_now(), interrupted=True, error=str(exc)
                )
            for info in (b.get("files") or {}).values():
                if info.get("state") == "processing":
                    info["state"] = "queued"

        try:
            self.store.update(batch_id, fn)
        except NotFound:
            pass

    def cancel(self, batch_id: str, wait_s: float = 30.0) -> None:
        """Stop the running wave if it belongs to this batch; wait until it has wound down."""
        with self._proc_lock:
            proc = self._proc if self._proc_batch == batch_id else None
        if proc is None:
            return
        proc.kill()
        self._idle.wait(wait_s)

    def stop_current(self, wait_s: float = 30.0) -> None:
        """Server shutdown: start no new wave; kill the running one, its files go back to queued."""
        self._stopping = True
        with self._proc_lock:
            proc = self._proc
        if proc is not None:
            proc.kill()
            self._idle.wait(wait_s)

    @property
    def busy_batch(self) -> Optional[str]:
        with self._proc_lock:
            return self._proc_batch

    async def run_forever(self, stop: asyncio.Event, poll_s: float = 2.0) -> None:
        while not stop.is_set():
            batch_id = None
            try:
                batch_id = await asyncio.to_thread(self.pick_next_batch)
                if batch_id:
                    await asyncio.to_thread(self.run_wave, batch_id)
                    continue
            except (
                Exception
            ) as exc:  # noqa: BLE001 - the loop must survive any one batch
                if batch_id:
                    self.wave_failed(batch_id, exc)
                    continue
                _logger.exception("Worker loop error")
            try:
                await asyncio.wait_for(stop.wait(), timeout=poll_s)
            except asyncio.TimeoutError:
                pass
