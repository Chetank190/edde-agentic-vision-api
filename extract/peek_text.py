"""Print the PDF text lines of a sheet that look like dates, addresses or revision rows.

    veede-api\\Scripts\\python.exe edde-vision\\extract\\peek_text.py edde_api_test\\UHN-000017.pdf [PATTERN]
"""

import re
import sys

import fitz

DEFAULT = r"\d{1,4}[-/.]\d{1,2}[-/.]\d{2,4}|\b(19|20)\d{2}\b|issued|revision|DY MM|street|st\. w"


def main() -> int:
    path = sys.argv[1]
    pat = re.compile(sys.argv[2] if len(sys.argv) > 2 else DEFAULT, re.I)
    with fitz.open(path) as doc:
        page = doc[0]
        for block in page.get_text("dict")["blocks"]:
            for line in block.get("lines", []):
                text = "".join(s["text"] for s in line["spans"]).strip()
                if text and pat.search(text):
                    x0, y0, x1, y1 = line["bbox"]
                    print(f"({x0:6.0f},{y0:6.0f}) {text}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
