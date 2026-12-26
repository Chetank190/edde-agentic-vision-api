# Ported from edde-api tests/test_edde_server_attribution.py (commit 808f3d7) by scripts/port_edde.py;
# see vision_engine/PORTED.md.
"""edde_server.attribution: the wizard user's Echo id on a batch, and what the pipeline gets from it.

The wizard sends the signed-in user's Echo `_id` (24 hex) as `user_id`; the pipeline stamps every
MongoDB document with `source_user_id = "wiz-<id>"` (learning/24 in echo-data-wizard). No name or email.
"""
from __future__ import annotations

import pytest

from edde_server import attribution

ECHO_ID = "6a1b2c3d4e5f60718293a4b5"


def test_a_24_hex_echo_id_is_kept_lower_case():
    assert attribution.echo_user_id(ECHO_ID) == ECHO_ID
    assert attribution.echo_user_id(ECHO_ID.upper()) == ECHO_ID
    assert attribution.echo_user_id(f"  {ECHO_ID} ") == ECHO_ID


@pytest.mark.parametrize("value", ["", None, "undefined", ECHO_ID[:-1], ECHO_ID + "0", "zz" + ECHO_ID[2:], 12345])
def test_anything_else_is_no_id(value):
    assert attribution.echo_user_id(value) == ""


def test_source_user_id_and_the_pipeline_environment():
    batch = {"batch_id": "b1", "user_id": ECHO_ID}
    assert attribution.source_user_id(batch) == f"wiz-{ECHO_ID}"
    assert attribution.attribution_env(batch) == {"EDDE_SOURCE_USER_ID": f"wiz-{ECHO_ID}"}
    assert attribution.ENV_SOURCE_USER_ID == "EDDE_SOURCE_USER_ID"


@pytest.mark.parametrize("batch", [{}, {"user_id": ""}, {"user_id": None}, {"user_id": "not-an-id"}])
def test_a_batch_without_a_valid_user_adds_nothing(batch):
    assert attribution.source_user_id(batch) == ""
    assert attribution.attribution_env(batch) == {}
