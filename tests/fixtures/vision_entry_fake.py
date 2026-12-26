"""A vision reader with no Azure behind it, for the edde-vision server entry (``edde_server_entry``).

Imported, it gives ``fake_reader()`` to tests/test_vision_server_entry.py. Run as a script, it is
the server entry itself with that reader: what the test hands the ``edde_server`` Worker in place of
EDDE's Engineering-Drawing-Data-Extraction.py (as the server's own tests hand it fake_edde.py).

File names steer it, like fake_edde.py: a name containing FAIL gets no answer (the read errors),
AUTH an Azure 401. Every other drawing gets the same answer: Document # A-101 (printed on the
test sheets of tests/conftest.make_sheet), title GENERAL NOTES.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
VISION_ROOT = os.path.dirname(os.path.dirname(HERE))
if VISION_ROOT not in sys.path:
    sys.path.insert(0, VISION_ROOT)

import edde_server_entry as entry  # noqa: E402
from extract.run_extract import read_of  # noqa: E402
from page_source import open_page  # noqa: E402

USAGE = {"cad": 0.0032, "input_tokens": 16000, "cached_tokens": 9000, "output_tokens": 800}
AUTH_ERROR = "AuthenticationError: Error code: 401 - {'error': {'code': '401', 'message': 'Access denied'}}"


def answer() -> dict:
    return {"document_number": "A-101", "title": "GENERAL NOTES", "issue_date_printed": None, "issue_date_iso": None,
            "project_number": None, "project_name": None, "client": None, "site": None, "building_address": None,
            "authors": [], "revision_number": None, "revision_date_printed": None, "revision_date_iso": None,
            "revision_name": None, "revision_status": None, "scale": "1:50", "drawn_by": None, "checked_by": None,
            "discipline_printed": None, "document_type": "drawing", "summary": "A test sheet.", "notes": None,
            "evidence": {"document_number": "pdf_text"}}


def fake_reader(calls=None) -> "entry.Reader":
    """``calls`` (a list) collects the file name of every read, so a test sees what was sent."""
    calls = [] if calls is None else calls

    def read(path, page_no, org, uid, sheet_dir, org_ctx, org_cls):
        name = os.path.basename(path)
        calls.append(name)
        if "AUTH" in name:
            status, error, got = "error", AUTH_ERROR, None
        elif "FAIL" in name:
            status, error, got = "error", "BadRequestError: fake refusal", None
        else:
            status, error, got = "submitted", None, answer()
        with open_page(path, page_no) as page:
            text = page.pdf_page.get_text("text") if page.kind == "pdf" else ""
            return read_of(page, path, page_no, org, uid, got, status, error, 2, 0.1, dict(USAGE), text)

    return entry.Reader(read=read, model_label="fake-vision",
                        ledger=lambda: {"calls": len(calls), "cad": round(USAGE["cad"] * len(calls), 5)})


if __name__ == "__main__":
    env = {**os.environ, "EDDE_VISION_CLASSIFY": "0", "EDDE_VISION_DOCINTEL": "0"}
    sys.exit(entry.main(env, reader_factory=lambda *a: fake_reader()))
