"""One image call to check the Azure vision deployment before any batch (costs < CA$0.01).

    veede-api\\Scripts\\python.exe edde-vision\\scripts\\smoke_azure.py

Draws "EDDE A-101 REV 3" on a small image, asks the model to read it back, and prints the
answer, token usage (cached, reasoning), price in CAD (rates in config.py) and latency.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from agent.client import VisionClient, image_part  # noqa: E402
from tools.tiling import Tile, _font  # noqa: E402


def main() -> int:
    settings = config.load_settings()
    v = settings.vision
    if not v.configured:
        print("Not configured: copy edde-vision/.env.example to edde-vision/.env and fill "
              "AZURE_VISION_ENDPOINT, AZURE_VISION_KEY, AZURE_VISION_DEPLOYMENT.")
        return 2
    print(f"endpoint={v.endpoint} deployment={v.deployment} model={v.model} api={v.api} "
          f"api_version={v.api_version or 'v1'} reasoning_effort={v.reasoning_effort or 'default'} "
          f"CAD/1M cached/uncached/output={v.rates.cached_input}/{v.rates.uncached_input}/{v.rates.output}")
    img = Image.new("RGB", (640, 200), "white")
    ImageDraw.Draw(img).text((30, 70), "EDDE A-101 REV 3", fill="black", font=_font(48))
    client = VisionClient(settings, run_id="smoke")
    msg = client.complete(page_key="smoke", messages=[
        {"role": "user", "content": [
            {"type": "text", "text": "Read the text in this image exactly. Answer with the text only."},
            image_part(Tile(image=img, region=[0, 0, 1, 1], dpi=None, scale=1).to_data_url(), v.image_detail),
        ]},
    ])
    print("answer:", repr(msg["content"]))
    print("usage:", msg["usage"])
    print("ledger:", client.ledger.summary())
    ok = "A-101" in (msg["content"] or "").upper()
    print("OK" if ok else "UNEXPECTED ANSWER")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
