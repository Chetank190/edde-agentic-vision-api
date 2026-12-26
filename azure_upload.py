"""
Keep the file posted to Azure Document Intelligence under its size limit.

Azure rejects a request body above the limit of the resource's tier with
``InvalidContentLength`` ("The input image is too large"):

    F0 (free)      4 MB
    S0 (standard)  500 MB

Pixels are a separate limit (10,000 x 10,000, handled by ``utils.resize_image``).
A drawing under the pixel limit can still be far over the byte limit: a 10,000 px
scan saved uncompressed is ~235 MB, and a noisy scan is ~5 MB even as a JPEG at
quality 60.

What shrinks the file without hurting OCR? Measured on a 10,000 x 7,826 px
noisy scan with the Azure custom model of this pipeline (cap 4 MB):

    * 3.6 MB  8-level grey PNG, every pixel kept   -> 1,352 words read
    * 3.6 MB  0.7x downscale, JPEG q75              ->   865 words read

Resolution is what OCR needs; tone is not. So the search below tries the
gentlest encoding first, keeps every pixel as long as it can, and only
downscales as a last resort, by the smallest step that fits:

    1. colour JPEG, quality 85-95         (skipped for near-grey scans)
    2. grey JPEG, quality 75-95
    3. grey PNG at 64 ... 8 tone levels   (line art compresses far better than as JPEG)
    4. grey JPEG, quality 60-74
    5. the same steps on a downscaled copy, never below ``MIN_LONG_SIDE_PX``

The first encoding that fits wins, and within a JPEG step the highest quality that
fits. Aspect ratio is preserved (``utils.compute_scale_original_to_ocr`` relies on
a uniform scale). A file already under the limit is posted untouched.

The limit comes from ``[PIPELINE_SETTINGS] azure_tier`` (or an explicit
``azure_max_upload_mb``). If Azure still answers ``InvalidContentLength`` the run
steps down ``LIMIT_LADDER`` and remembers it, so one rejection does not repeat for
every drawing.
"""
from __future__ import annotations

import io
import logging
import math
import os
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple

import numpy as np
from PIL import Image

_logger = logging.getLogger(__name__)

F0_LIMIT_BYTES = 4_000_000
S0_LIMIT_BYTES = 490_000_000
# Largest first. 48 MB was the limit of the v3.0 service; ~10 MB is where S0 users
# report rejections in practice; 4 MB is the free tier.
LIMIT_LADDER: Tuple[int, ...] = (S0_LIMIT_BYTES, 48_000_000, 9_500_000, F0_LIMIT_BYTES)

DEFAULT_TIER = "F0"

# Never shrink the long side below this: past it, drawing text is no longer readable.
MIN_LONG_SIDE_PX = 3000
# Below this long side the upload is legible but OCR is likely to suffer: warn.
WARN_LONG_SIDE_PX = 5000
SCALE_STEP = 0.92
# 256-px thumbnail: mean spread between colour channels under this = a grey scan.
NEAR_GREY_SPREAD = 6.0

JPEG_COLOR_QUALITY = (85, 95)
JPEG_GREY_QUALITY = (75, 95)
JPEG_GREY_LOW_QUALITY = (60, 74)
PNG_LEVELS = (64, 48, 32, 24, 16, 12, 8)

PDF_RENDER_DPI = 300
RASTER_MAX_DIMENSION_PX = 10000


class UploadTooLarge(Exception):
    """No encoding within the quality floor fits the limit."""


@dataclass
class UploadFile:
    """The file to post, and how it was made (stored on the OCR geometry metadata)."""

    path: str
    bytes: int
    method: str
    limit_bytes: int
    source_bytes: int = 0
    width: Optional[int] = None
    height: Optional[int] = None
    scale: float = 1.0
    quality: Optional[int] = None
    levels: Optional[int] = None
    grayscale: bool = False
    tried: List[str] = field(default_factory=list)

    @property
    def compressed(self) -> bool:
        return self.method != "as_is"

    def as_metadata(self) -> dict:
        return {
            "method": self.method,
            "bytes": self.bytes,
            "limit_bytes": self.limit_bytes,
            "source_bytes": self.source_bytes,
            "width": self.width,
            "height": self.height,
            "scale": round(self.scale, 4),
            "jpeg_quality": self.quality,
            "grey_levels": self.levels,
            "grayscale": self.grayscale,
        }


# --- limit ------------------------------------------------------------------

_configured_limit = F0_LIMIT_BYTES
_ceiling: Optional[int] = None


def limit_for_tier(tier: Optional[str], max_mb: Optional[float] = None) -> int:
    """Byte limit for a tier name; ``max_mb`` (> 0) overrides the tier."""
    if max_mb:
        try:
            if float(max_mb) > 0:
                return int(float(max_mb) * 1_000_000)
        except (TypeError, ValueError):
            pass
    name = str(tier or DEFAULT_TIER).strip().upper()
    if name == "S0":
        return S0_LIMIT_BYTES
    if name != "F0":
        _logger.warning("Unknown azure_tier %r; using %s", tier, DEFAULT_TIER)
    return F0_LIMIT_BYTES


def configure(tier: Optional[str] = None, max_mb: Optional[float] = None) -> int:
    """Set the run's limit (call once at startup). Forgets earlier rejections."""
    global _configured_limit, _ceiling
    _configured_limit = limit_for_tier(tier, max_mb)
    _ceiling = None
    return _configured_limit


def current_limit_bytes() -> int:
    """The configured limit, lowered by any rejection seen in this run."""
    return min(_configured_limit, _ceiling) if _ceiling else _configured_limit


def next_lower_limit(limit: int) -> Optional[int]:
    """The next rung of ``LIMIT_LADDER`` below ``limit`` (None at the bottom)."""
    lower = [rung for rung in LIMIT_LADDER if rung < limit]
    return max(lower) if lower else None


def note_size_rejection(rejected_bytes: int) -> Optional[int]:
    """
    Azure refused a body of ``rejected_bytes``: the real limit is below that. Lower
    the run's limit to the largest rung under it (None when already at the bottom).
    """
    global _ceiling
    lower = next_lower_limit(rejected_bytes)
    if lower is not None:
        _ceiling = lower if _ceiling is None else min(_ceiling, lower)
    return lower


def is_size_rejection(exc: BaseException) -> bool:
    """True for Azure's file-size answer (InvalidContentLength / HTTP 413)."""
    if getattr(exc, "status_code", None) == 413:
        return True
    return "InvalidContentLength" in str(exc)


# --- loading ----------------------------------------------------------------


def _near_grey(im: Image.Image) -> bool:
    if im.mode in ("L", "1", "I;16"):
        return True
    thumb = im.convert("RGB")
    thumb.thumbnail((256, 256))
    pixels = np.asarray(thumb, dtype=np.int16)
    if pixels.size == 0:
        return True
    spread = float((pixels.max(axis=2) - pixels.min(axis=2)).mean())
    return spread < NEAR_GREY_SPREAD


def render_pdf_page(pdf_path: str, dpi: int = PDF_RENDER_DPI,
                    max_dim: int = RASTER_MAX_DIMENSION_PX) -> Image.Image:
    """Page 1 of a PDF as a lossless RGB image, long side capped at ``max_dim``."""
    import fitz

    try:
        doc = fitz.open(pdf_path)
    except Exception:
        # MuPDF may not take a Windows extended-length path (\\?\ prefix).
        if not str(pdf_path).startswith("\\\\?\\"):
            raise
        doc = fitz.open(str(pdf_path)[4:])
    with doc:
        page = doc[0]
        zoom = dpi / 72.0
        long_pt = max(page.rect.width, page.rect.height)
        if long_pt * zoom > max_dim:
            zoom = max_dim / long_pt
        pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
        return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)


def _open_image(path: str) -> Image.Image:
    previous = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = None  # the pipeline already caps the long side
    try:
        with Image.open(path) as im:
            im.load()
            return im.copy()
    finally:
        Image.MAX_IMAGE_PIXELS = previous


# --- encoders ---------------------------------------------------------------


def _jpeg(im: Image.Image, quality: int) -> bytes:
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality, optimize=True)
    return buf.getvalue()


def _posterize_table(levels: int) -> List[int]:
    top = levels - 1
    return [int(round(round(i * top / 255.0) * 255.0 / top)) for i in range(256)]


def _png(gray: Image.Image, levels: int) -> bytes:
    buf = io.BytesIO()
    gray.point(_posterize_table(levels)).save(buf, format="PNG")
    return buf.getvalue()


def _best_jpeg(im: Image.Image, cap: int, low: int, high: int) -> Optional[Tuple[int, bytes]]:
    """Highest JPEG quality in [low, high] whose output fits ``cap``."""
    data = _jpeg(im, low)
    if len(data) > cap:
        return None
    best = (low, data)
    lo, hi = low + 1, high
    while lo <= hi:
        mid = (lo + hi) // 2
        data = _jpeg(im, mid)
        if len(data) <= cap:
            best = (mid, data)
            lo = mid + 1
        else:
            hi = mid - 1
    return best


# --- search -----------------------------------------------------------------


@dataclass
class _Hit:
    data: bytes
    ext: str
    method: str
    quality: Optional[int] = None
    levels: Optional[int] = None
    grayscale: bool = True


def _grey_steps(gray: Image.Image, cap: int, tried: List[str], tag: str,
                smallest: List[int]) -> Optional[_Hit]:
    """Steps 2-4 on one grey image; ``smallest`` collects the smallest size seen."""
    hit = _best_jpeg(gray, cap, *JPEG_GREY_QUALITY)
    if hit:
        return _Hit(hit[1], ".jpg", "jpeg_gray", quality=hit[0])
    tried.append(f"{tag}jpeg_gray_q{JPEG_GREY_QUALITY[0]}")
    for levels in PNG_LEVELS:
        data = _png(gray, levels)
        smallest.append(len(data))
        if len(data) <= cap:
            return _Hit(data, ".png", "png_gray_levels", levels=levels)
        tried.append(f"{tag}png_{levels}levels")
    hit = _best_jpeg(gray, cap, *JPEG_GREY_LOW_QUALITY)
    if hit:
        return _Hit(hit[1], ".jpg", "jpeg_gray_low_quality", quality=hit[0])
    tried.append(f"{tag}jpeg_gray_q{JPEG_GREY_LOW_QUALITY[0]}")
    smallest.append(len(_jpeg(gray, JPEG_GREY_LOW_QUALITY[0])))
    return None


def _scaled(im: Image.Image, scale: float) -> Image.Image:
    size = (max(1, int(round(im.width * scale))), max(1, int(round(im.height * scale))))
    return im.resize(size, Image.LANCZOS)


def _search(src: Image.Image, cap: int, tried: List[str]) -> Tuple[_Hit, float, Tuple[int, int]]:
    """(hit, scale, (width, height)) of the gentlest encoding that fits ``cap``."""
    grey_source = _near_grey(src)
    gray = src if src.mode == "L" else src.convert("L")

    if not grey_source:
        color = src if src.mode == "RGB" else src.convert("RGB")
        hit = _best_jpeg(color, cap, *JPEG_COLOR_QUALITY)
        if hit:
            return _Hit(hit[1], ".jpg", "jpeg_color", quality=hit[0], grayscale=False), 1.0, src.size
        tried.append(f"jpeg_color_q{JPEG_COLOR_QUALITY[0]}")

    smallest: List[int] = []
    hit = _grey_steps(gray, cap, tried, "", smallest)
    if hit:
        return hit, 1.0, gray.size

    # Last resort: downscale. Start where the smallest full-size encoding says it
    # should fit (size follows pixel count), then shrink by SCALE_STEP.
    long_side = max(gray.size)
    floor_scale = MIN_LONG_SIDE_PX / float(long_side)
    scale = min(0.97, math.sqrt(cap / float(min(smallest))) * 0.97) if smallest else 0.9
    while scale >= floor_scale:
        small = _scaled(gray, scale)
        tag = f"x{scale:.2f}_"
        hit = _grey_steps(small, cap, tried, tag, [])
        if hit:
            return hit, scale, small.size
        scale *= SCALE_STEP
    raise UploadTooLarge(
        f"no encoding of a {gray.width}x{gray.height} image fits {cap} bytes "
        f"above {MIN_LONG_SIDE_PX}px (tried {', '.join(tried)})"
    )


def prepare_upload(
    path: str,
    max_bytes: int,
    out_stem: Optional[str] = None,
    pdf_path: Optional[str] = None,
    load_image: Optional[Callable[[], Image.Image]] = None,
) -> UploadFile:
    """
    The file to post for ``path``: ``path`` itself when it is already within
    ``max_bytes``, else a new file next to ``out_stem`` that fits.

    ``pdf_path`` names a PDF to render lossless as the source (so a JPEG made
    earlier is not compressed twice). ``load_image`` overrides loading (tests).
    Raises ``UploadTooLarge`` when nothing fits within the quality floor.
    """
    source_bytes = os.path.getsize(path)
    if source_bytes <= max_bytes:
        return UploadFile(path=path, bytes=source_bytes, method="as_is",
                          limit_bytes=max_bytes, source_bytes=source_bytes)

    if load_image is not None:
        src = load_image()
    elif pdf_path:
        src = render_pdf_page(pdf_path)
    elif path.lower().endswith(".pdf"):
        src = render_pdf_page(path)
    else:
        src = _open_image(path)

    tried: List[str] = []
    hit, scale, size = _search(src, max_bytes, tried)
    # Keep the source's extension in the name: "Sheet.pdf" and "Sheet.tif" are two
    # drawings of one base name and must not share an upload file.
    stem = out_stem or path
    out_path = f"{stem}__azure_upload{hit.ext}"
    with open(out_path, "wb") as fh:
        fh.write(hit.data)

    upload = UploadFile(
        path=out_path, bytes=len(hit.data), method=hit.method, limit_bytes=max_bytes,
        source_bytes=source_bytes, width=size[0], height=size[1], scale=scale,
        quality=hit.quality, levels=hit.levels, grayscale=hit.grayscale, tried=tried,
    )
    long_side = max(size)
    msg = (
        "Azure upload %s -> %s (%.2f MB, limit %.2f MB): %s%s, %dx%d px"
        % (os.path.basename(path), os.path.basename(out_path), upload.bytes / 1e6,
           max_bytes / 1e6, hit.method,
           f" q{hit.quality}" if hit.quality else (f" {hit.levels} levels" if hit.levels else ""),
           size[0], size[1])
    )
    if scale < 1.0 and long_side < WARN_LONG_SIDE_PX:
        _logger.warning("%s; downscaled to %.0f%% (OCR may suffer)", msg, scale * 100)
    elif scale < 1.0:
        _logger.info("%s; downscaled to %.0f%%", msg, scale * 100)
    else:
        _logger.info(msg)
    return upload
