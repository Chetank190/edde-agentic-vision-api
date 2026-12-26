"""Who submitted a batch: the wizard user's Echo id, never a name or an email.

The wizard sends the signed-in user's Echo `_id` (24 hex) as `user_id` on POST /batches. The
batch keeps it; each wave's pipeline gets `EDDE_SOURCE_USER_ID = "wiz-<id>"`, and
`mongodb_utils.MongoDBManager._persist` stamps every document with `source_user_id`.
`source_node_id` stays the machine that processed it (cloud_sync, from config.ini).
"""
from __future__ import annotations

import re
from typing import Any, Dict

ENV_SOURCE_USER_ID = "EDDE_SOURCE_USER_ID"
_ECHO_ID = re.compile(r"[0-9a-f]{24}")


def echo_user_id(value: Any) -> str:
    """The Echo user id, lower-cased, or "" when the value is not 24 hex characters."""
    if not isinstance(value, str):
        return ""
    text = value.strip().lower()
    return text if _ECHO_ID.fullmatch(text) else ""


def source_user_id(batch: Dict[str, Any]) -> str:
    """ "wiz-<Echo id>" for a batch a wizard user submitted, else ""."""
    user = echo_user_id(batch.get("user_id"))
    return f"wiz-{user}" if user else ""


def attribution_env(batch: Dict[str, Any]) -> Dict[str, str]:
    """Environment for the batch's pipeline process: {} when the batch has no user."""
    user = source_user_id(batch)
    return {ENV_SOURCE_USER_ID: user} if user else {}
