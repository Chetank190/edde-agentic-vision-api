"""
Shared-upload mode (learning/16 §5.7, L15): when the Image-Orientation API runs on
the same droplet, its job_storage is mounted read-only and EDDE copies the
oriented result instead of the wizard uploading it again.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

_REQUEST_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def orientation_output(jobs_dir: Path, request_id: str) -> Path:
    """The finished output file of an orientation job; LookupError / RuntimeError otherwise."""
    if not _REQUEST_ID.match(str(request_id or "")):
        raise LookupError(f"unknown orientation request {request_id!r}")
    job_dir = Path(jobs_dir) / request_id
    try:
        job = json.loads((job_dir / "job.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise LookupError(f"unknown orientation request {request_id!r}") from None
    except ValueError:
        raise LookupError(f"orientation job.json unreadable for {request_id!r}") from None
    status = job.get("status")
    if status != "completed":
        raise RuntimeError(f"orientation job {request_id!r} is {status!r}, not completed")
    # output_file_path is the orientation container's own path; the file sits in
    # <job>/output/ on the share.
    name = os.path.basename(str(job.get("output_file_path") or "").replace("\\", "/"))
    path = job_dir / "output" / name
    if not name or not path.is_file():
        raise LookupError(f"orientation output for {request_id!r} is missing (expired?)")
    return path
