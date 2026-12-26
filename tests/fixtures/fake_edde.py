"""Stand-in for Engineering-Drawing-Data-Extraction.py in edde_server tests.

Speaks the same contract as the real script under the server: reads
EDDE_INPUT_DIR / EDDE_CONFIG_INI / EDDE_ROW_SINK, prints the progress lines the
worker parses, appends one row per processed file to the sink, resumes (skips files it
already did), and ends like EDDE: <folder>_combined_dataclean.xlsx holds every row so far.
No Azure, no models.

Knobs: a file whose name contains FAIL gets no row; FAKE_EDDE_AZURE_AUTH=1 prints
the Azure termination line and exits 1; FAKE_EDDE_SLEEP = seconds per file.
A name containing HANG goes silent for FAKE_EDDE_HANG seconds (default: an hour)
before it finishes; CRASH ends the run with exit code 3 on that file; SLOW takes
FAKE_EDDE_SLOW seconds (default 3) and prints nothing, but keeps writing to
logs/logs_fake.txt the way the real pipeline logs each step of a drawing.
FAKE_EDDE_DIE=1 ends the run with exit code 4 before any drawing is read. BADROW
reads the drawing ("Completed in ...") and then ends the run with exit code 3 before
its row is written, like an error in EDDE's post-OCR step. NOROW reads the drawing
("Completed in ...") and writes no row and no error line, like a page EDDE leaves out.
FAKE_EDDE_BANNER=1 ends a run with the real script's closing line of '='.
Prints "fake: source user <EDDE_SOURCE_USER_ID or none>" so tests see the batch's user.
"""
import json
import os
import sys
import time
from pathlib import Path

EXTS = (".tif", ".tiff", ".jpg", ".jpeg", ".pdf")


def main() -> int:
    input_dir = os.environ["EDDE_INPUT_DIR"]
    sink = os.environ["EDDE_ROW_SINK"]
    config = os.environ.get("EDDE_CONFIG_INI", "")
    if not config or not Path(config).is_file():
        print(f"config missing: {config!r}", flush=True)
        return 2
    print("Loading ML models for discipline classification...", flush=True)
    print("  Discipline model: enabled=True loaded=True version=fake", flush=True)
    print(f"fake: source user {os.environ.get('EDDE_SOURCE_USER_ID') or 'none'}", flush=True)
    if os.environ.get("FAKE_EDDE_AZURE_AUTH") == "1":
        print("PROGRAM TERMINATED: Azure Cloud authentication failed.", flush=True)
        return 1
    if os.environ.get("FAKE_EDDE_DIE") == "1":
        print("fake: could not load a model", flush=True)
        return 4
    done_path = Path(input_dir) / ".fake_done.json"
    done = set(json.loads(done_path.read_text(encoding="utf-8"))) if done_path.exists() else set()
    files = sorted(
        p for p in Path(input_dir).rglob("*") if p.is_file() and p.suffix.lower() in EXTS
    )
    todo = [p for p in files if str(p) not in done]
    for i, path in enumerate(todo, 1):
        print(f"\n[{i}/{len(todo)}] Processing: {path.name}", flush=True)
        time.sleep(float(os.environ.get("FAKE_EDDE_SLEEP", "0")))
        if "CRASH" in path.name:
            print("Traceback (most recent call last): fake crash", flush=True)
            return 3
        if "HANG" in path.name:
            time.sleep(float(os.environ.get("FAKE_EDDE_HANG", "3600")))
        if "SLOW" in path.name:
            work_silently_but_log(float(os.environ.get("FAKE_EDDE_SLOW", "3")))
        if "BADROW" in path.name:
            print("  Completed in 0.01 seconds", flush=True)
            print("Traceback (most recent call last): fake error writing the row", flush=True)
            return 3
        if "FAIL" in path.name:
            print(f"  Error processing image: boom {path.name}", flush=True)
            continue
        if "NOROW" in path.name:
            print("  Completed in 0.01 seconds", flush=True)
            continue
        row = {"Resized Image Path": str(path), "Page": 1, "Unique ID": path.stem}
        with open(sink, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        done.add(str(path))
        done_path.write_text(json.dumps(sorted(done)), encoding="utf-8")
        print("  Completed in 0.01 seconds", flush=True)
    write_cleaned(Path(input_dir), sorted(done))
    if os.environ.get("FAKE_EDDE_BANNER") == "1":
        print("=" * 80, flush=True)
    return 0


def work_silently_but_log(seconds: float) -> None:
    """A long drawing: nothing on stdout, a log line every 0.25 s. The handle stays
    open and is flushed per line, as logging.FileHandler does in the real script."""
    logs = Path("logs")
    logs.mkdir(exist_ok=True)
    end = time.monotonic() + seconds
    with open(logs / "logs_fake.txt", "a", encoding="utf-8") as log:
        while time.monotonic() < end:
            log.write("Processing resized image: step\n")
            log.flush()
            time.sleep(0.25)


def write_cleaned(input_dir: Path, done) -> None:
    """EDDE's end-of-run data cleaning: one workbook of all rows so far, Echo columns."""
    import openpyxl

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(["Unique ID", "Description", "Available Files", "Image Path"])
    for path in map(Path, done):
        ws.append([path.stem, None, f"{path.stem}.pdf", str(path)])
    wb.save(input_dir / f"{input_dir.name}_combined_dataclean.xlsx")


if __name__ == "__main__":
    sys.exit(main())
