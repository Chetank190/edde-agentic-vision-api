"""Batches on disk: <jobs_root>/<batch_id>/batch.json (atomic writes) and its folders."""
from __future__ import annotations

import json
import os
import re
import shutil
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Tuple

from .attribution import echo_user_id
from .settings import ACCEPTED_EXTENSIONS

FILE_STATES = ("received", "queued", "processing", "done", "retrying", "failed")
BATCH_STATES = ("open", "sealed", "completed", "failed", "cancelled")
TERMINAL_BATCH_STATES = ("completed", "failed", "cancelled")
PENDING_FILE_STATES = ("received", "queued", "processing", "retrying")


class BadPath(ValueError):
    pass


class UnsupportedFileType(ValueError):
    pass


class NotFound(KeyError):
    pass


class Conflict(RuntimeError):
    pass


_DRIVE = re.compile(r"^[A-Za-z]:")
_BATCH_ID = re.compile(r"^[0-9a-f]{32}$")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def safe_relative_path(path: str) -> str:
    """A client path as a safe posix path below a batch folder, else BadPath."""
    text = str(path or "").strip().replace("\\", "/")
    if not text or text.startswith("/") or _DRIVE.match(text):
        raise BadPath(f"not a relative file path: {path!r}")
    # ':' names an NTFS alternate data stream on Windows hosts; control characters
    # (NUL above all) make open() fail.
    if ":" in text or any(ord(c) < 32 or ord(c) == 127 for c in text):
        raise BadPath(f"file path holds ':' or a control character: {path!r}")
    parts = text.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise BadPath(f"not a relative file path: {path!r}")
    return "/".join(parts)


def case_conflicts(paths: Iterable[str]) -> List[Tuple[str, str]]:
    """(earlier spelling, path) for each path whose name, or one of whose folders,
    differs from an earlier one only in letter case. On Windows and macOS disks those
    name the same file or folder, so one upload would overwrite the other."""
    seen: Dict[str, str] = {}
    conflicts: List[Tuple[str, str]] = []
    for path in paths:
        parts = str(path).split("/")
        for i in range(1, len(parts) + 1):
            prefix = "/".join(parts[:i])
            first = seen.setdefault(prefix.casefold(), prefix)
            if first != prefix:
                conflicts.append((first, path))
                break
    return conflicts


def case_sensitive_fs(folder: Path) -> bool:
    """True when this folder's disk keeps A.pdf and a.pdf apart (ext4 on Linux, the
    droplet); False on Windows and macOS disks, where they name one file."""
    probe = Path(folder) / f".case-probe-{uuid.uuid4().hex}"
    probe.write_bytes(b"")
    try:
        return not (Path(folder) / probe.name.upper()).exists()
    finally:
        probe.unlink()


def safe_folder_name(name: str) -> str:
    text = str(name or "").strip()
    if not text or text in (".", "..") or any(c in text for c in "/\\:"):
        raise BadPath(f"not a folder name: {name!r}")
    return text


def check_extension(path: str) -> None:
    if os.path.splitext(str(path))[1].lower() not in ACCEPTED_EXTENSIONS:
        raise UnsupportedFileType(
            f"{path!r}: accepted types are {', '.join(ACCEPTED_EXTENSIONS)}"
        )


class BatchStore:
    def __init__(self, jobs_root: Path):
        self.jobs_root = Path(jobs_root)
        self.jobs_root.mkdir(parents=True, exist_ok=True)
        self._locks: Dict[str, threading.Lock] = {}
        self._locks_guard = threading.Lock()

    # -- paths ---------------------------------------------------------------
    def batch_dir(self, batch_id: str) -> Path:
        if not _BATCH_ID.match(str(batch_id)):
            raise NotFound(batch_id)
        return self.jobs_root / batch_id

    def incoming_dir(self, batch_id: str) -> Path:
        return self.batch_dir(batch_id) / "incoming"

    def work_dir(self, batch_id: str, folder_name: Optional[str] = None) -> Path:
        folder = folder_name or self.get(batch_id)["folder_name"]
        return self.batch_dir(batch_id) / "work" / folder

    def failed_dir(self, batch_id: str) -> Path:
        return self.batch_dir(batch_id) / "failed"

    def held_dir(self, batch_id: str) -> Path:
        """Drawings that stopped a run, set aside until they are tried alone."""
        return self.batch_dir(batch_id) / "held"

    def runs_dir(self, batch_id: str) -> Path:
        return self.batch_dir(batch_id) / "runs"

    def rows_path(self, batch_id: str) -> Path:
        return self.batch_dir(batch_id) / "rows.jsonl"

    def _json_path(self, batch_id: str) -> Path:
        return self.batch_dir(batch_id) / "batch.json"

    def _lock(self, batch_id: str) -> threading.Lock:
        with self._locks_guard:
            return self._locks.setdefault(batch_id, threading.Lock())

    # -- CRUD ----------------------------------------------------------------
    def create(
        self,
        folder_name: str,
        files: Iterable[str],
        org_db_claim: str,
        client_ref: str,
        sealed: bool = False,
        immediate: bool = False,
        user_id: str = "",
    ) -> dict:
        folder = safe_folder_name(folder_name)
        declared = list(dict.fromkeys(safe_relative_path(f) for f in files))
        batch_id = uuid.uuid4().hex
        now = utc_now()
        batch = {
            "batch_id": batch_id,
            "folder_name": folder,
            "client_ref": str(client_ref or ""),
            # The wizard user's Echo id, or "" (attribution.echo_user_id).
            "user_id": echo_user_id(user_id),
            "org_db_claim": str(org_db_claim or "").strip(),
            "org_check": None,
            "org_db": None,
            "status": "sealed" if sealed else "open",
            "needs_org_confirmation": False,
            "cancel_requested": False,
            "immediate": bool(immediate),
            "declared_files": declared,
            "files": {},
            "waves": [],
            "rows_count": 0,
            "last_error": None,
            "created_at": now,
            "updated_at": now,
            "sealed_at": now if sealed else None,
            "completed_at": None,
        }
        for sub in ("incoming", "failed", "runs"):
            (self.batch_dir(batch_id) / sub).mkdir(parents=True, exist_ok=True)
        self.work_dir(batch_id, folder).mkdir(parents=True, exist_ok=True)
        self._write(batch_id, batch)
        return batch

    def get(self, batch_id: str) -> dict:
        path = self._json_path(batch_id)
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            raise NotFound(batch_id) from None

    def update(self, batch_id: str, fn: Callable[[dict], None]) -> dict:
        with self._lock(batch_id):
            batch = self.get(batch_id)
            fn(batch)
            batch["updated_at"] = utc_now()
            self._write(batch_id, batch)
            return batch

    def list(self, client_ref: Optional[str] = None) -> List[dict]:
        batches = []
        for path in self.jobs_root.glob("*/batch.json"):
            try:
                batch = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if client_ref is None or batch.get("client_ref") == client_ref:
                batches.append(batch)
        return sorted(batches, key=lambda b: b.get("created_at") or "")

    def delete(self, batch_id: str, extra_dirs: Iterable[Path] = ()) -> None:
        for path in [self.batch_dir(batch_id), *extra_dirs]:
            shutil.rmtree(path, ignore_errors=True)
        with self._locks_guard:
            self._locks.pop(batch_id, None)

    @staticmethod
    def counts(batch: dict) -> Dict[str, int]:
        counts = {state: 0 for state in FILE_STATES}
        files = batch.get("files") or {}
        for info in files.values():
            counts[info.get("state", "received")] = counts.get(info.get("state"), 0) + 1
        counts["missing"] = sum(1 for p in batch.get("declared_files") or [] if p not in files)
        return counts

    def _write(self, batch_id: str, batch: dict) -> None:
        path = self._json_path(batch_id)
        tmp = path.with_name(f"batch.{uuid.uuid4().hex}.tmp")
        tmp.write_text(json.dumps(batch, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, path)
