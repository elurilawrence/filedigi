"""Shared, local acquisition QA and PDF handoff (no LLM or credentials).

Checks are conservative: structural consistency, rendered blank/repeat checks,
and basic resolution/text-layer diagnostics are not a guarantee of perfect OCR.
"""
from __future__ import annotations

from newspaper_observability import (
    instrument as _telemetry_instrument, span as _telemetry_span,
    event as _telemetry_event, exception as _telemetry_exception,
    measure as _telemetry_measure, model_response as _telemetry_model_response,
)

import hashlib
import json
import math
import zlib
from pathlib import Path

try:
    import pymupdf as fitz
except ImportError:
    import fitz
from PIL import Image, ImageOps
from pypdf import PdfWriter
from pypdf.generic import (
    DecodedStreamObject, DictionaryObject, EncodedStreamObject, NameObject,
    NumberObject,
)

MAX_PAGES = 240
MAX_FILE_BYTES = 200_000_000
MAX_IMAGE_PIXELS = 50_000_000
# Nominal PDF coordinate scale, NOT a claim of actual publisher/scan DPI.
# Preserve native raster pixels so downstream can extract the original image.
RASTER_PDF_DPI = 300


class QualityError(ValueError):
    pass


def file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as s:
        for block in iter(lambda: s.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def normalized_image(im):
    if im.width * im.height > MAX_IMAGE_PIXELS:
        raise QualityError("Newspaper page exceeds the pixel limit")
    im.load()
    if "A" in im.getbands() or "transparency" in im.info:
        rgba = im.convert("RGBA")
        bg = Image.new("RGB", rgba.size, "white")
        bg.paste(rgba, mask=rgba.getchannel("A"))
        return bg
    return im.convert("RGB")


def visual_signature(image):
    """Basic blank detection and exact downsampled visual fingerprint."""
    preview = ImageOps.grayscale(image)
    preview.thumbnail((800, 800), Image.Resampling.LANCZOS)
    h = preview.histogram()
    count = preview.width * preview.height
    # Detect essentially uniform pages, not pages with a sparse headline.
    low, high = preview.getextrema()
    if high - low < 20 or max(h) / count > 0.99995:
        raise QualityError("Page appears blank or uniform")
    return hashlib.sha256(f"{preview.size}:".encode() + preview.tobytes()).hexdigest()


def image_metadata(im, *, minimum=(600,700), allow_landscape=False):
    if im.width<minimum[0] or im.height<minimum[1]:
        raise QualityError(f"Page raster too small: {im.width}x{im.height}")
    ratio=im.height/im.width
    # Generic discovery still requires portrait images. Only a publisher
    # adapter that independently verifies the selected dated newspaper
    # surface may opt into wide pages; reject banner-like extremes.
    if not (0.5<=ratio<2.6 if allow_landscape else 1.0<ratio<2.6):
        raise QualityError("Raster is not a verified newspaper page shape" if allow_landscape else "Raster is not a single portrait newspaper page")
    sig=visual_signature(im)
    result={"width_px":im.width,"height_px":im.height,"visual_sha256":sig,
            "resolution_warning":min(im.width,im.height)<1800 or max(im.width,im.height)<2400}
    if allow_landscape:
        result["orientation"]="landscape" if im.width>im.height else "portrait" if im.height>im.width else "square"
    return result



def append_lossless_image(writer: PdfWriter, image: Image.Image, *, allow_landscape=False):
    """Create one PDF page containing the original RGB raster, without JPEG
    recompression or interpolation. The extractor can read the raster directly.
    """
    im = normalized_image(image)
    info = image_metadata(im,allow_landscape=allow_landscape)
    w, h = im.size
    pw, ph = w * 72 / RASTER_PDF_DPI, h * 72 / RASTER_PDF_DPI
    page = writer.add_blank_page(width=pw, height=ph)
    xobj = EncodedStreamObject()
    xobj._data = zlib.compress(im.tobytes(), 6)
    xobj.update({
        NameObject("/Type"): NameObject("/XObject"),
        NameObject("/Subtype"): NameObject("/Image"),
        NameObject("/Width"): NumberObject(w), NameObject("/Height"): NumberObject(h),
        NameObject("/ColorSpace"): NameObject("/DeviceRGB"),
        NameObject("/BitsPerComponent"): NumberObject(8),
        NameObject("/Filter"): NameObject("/FlateDecode"),
    })
    page[NameObject("/Resources")] = DictionaryObject({
        NameObject("/XObject"): DictionaryObject({
            NameObject("/Im0"): writer._add_object(xobj)
        })
    })
    stream = DecodedStreamObject()
    stream.set_data(f"q {pw:.8f} 0 0 {ph:.8f} 0 0 cm /Im0 Do Q\n".encode("ascii"))
    page[NameObject("/Contents")] = writer._add_object(stream)
    return info


@_telemetry_instrument("pdf.inspect")
def inspect_pdf(path, expected=None):
    """Inspect the actual rendered pages, not just a nonempty PDF stream."""
    path = Path(path)
    if not path.is_file() or not 100 <= path.stat().st_size <= MAX_FILE_BYTES:
        raise QualityError("PDF missing, empty or above size limit")
    with path.open("rb") as f:
        if not f.read(5) == b"%PDF-":
            raise QualityError("Resource is not a PDF")
    pages, seen = [], set()
    try:
        with fitz.open(str(path), filetype="pdf") as doc:
            if doc.needs_pass or doc.is_encrypted:
                raise QualityError("PDF requires a password")
            count = len(doc)
            if not 1 <= count <= MAX_PAGES or expected is not None and count != expected:
                raise QualityError(f"Unexpected PDF page count ({count})")
            for i, page in enumerate(doc, 1):
                w, h = page.rect.width, page.rect.height
                if not all(math.isfinite(x) and 20 <= x <= 10000 for x in (w, h)):
                    raise QualityError(f"Invalid page dimensions at page {i}")
                scale = min(2.0, 1000.0 / max(w, h))
                pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), colorspace=fitz.csGRAY, alpha=False)
                preview = Image.frombytes("L", (pix.width, pix.height), pix.samples)
                try:
                    sig = visual_signature(preview)
                except QualityError as exc:
                    raise QualityError(f"Page {i}: {exc}") from None
                if sig in seen:
                    raise QualityError(f"Repeated rendered page at page {i}")
                seen.add(sig)
                # Presence of text is not sufficient proof of correct text,
                # especially for Telugu PDFs with custom font encoding.
                text = page.get_text("text")
                chars = [c for c in text if not c.isspace()]
                bad = sum(c == "\ufffd" or 0xE000 <= ord(c) <= 0xF8FF for c in chars)
                text_hint = ("none" if not chars else "suspect" if bad / len(chars) > 0.02
                             or len(chars) < 30 else "present_unverified")
                raster = []
                for r in page.get_image_info():
                    rect = fitz.Rect(r["bbox"]) & page.rect
                    if rect.is_empty:
                        continue
                    coverage = rect.get_area() / page.rect.get_area()
                    if coverage >= 0.80:
                        raster.append((coverage, int(r["width"]), int(r["height"])))
                best = max(raster, default=None)
                info = {"page": i, "width_pt": round(w, 3), "height_pt": round(h, 3),
                        "rotation": page.rotation, "text_layer": text_hint,
                        "text_characters": len(chars), "visual_sha256": sig}
                if best:
                    _, rw, rh = best
                    info.update({"raster_width_px": rw, "raster_height_px": rh,
                                 "resolution_warning": min(rw, rh) < 1800 or max(rw, rh) < 2400})
                pages.append(info)
    except QualityError:
        raise
    except Exception as exc:
        raise QualityError(f"Unreadable PDF ({type(exc).__name__})") from None
    return pages


def validate_pdf(path, expected=None):
    try:
        inspect_pdf(path, expected)
        return True
    except (QualityError, OSError):
        return False


@_telemetry_instrument("pdf.manifest")
def write_manifest(row, day, atomic_write):
    """Generate a sidecar next to each complete archive PDF. No OCR or secrets."""
    from publisher_registry import publisher_language
    path = Path(row["file"])
    total = int(row["pages"])
    pages = inspect_pdf(path, total)
    digest = file_sha256(path)
    methods = row.get("page_acquisition", [])
    if len(methods) == total:
        for p, method in zip(pages, methods):
            p["acquisition"] = method
    method = row.get("acquisition_method", "existing_unrecorded" if row["status"] == "already_saved" else "publisher_pdf")
    manifest_path = path.with_suffix(".json")
    # A re-run of a verified unchanged file keeps earlier capture provenance.
    if method == "existing_unrecorded" and manifest_path.is_file():
        try:
            previous = json.loads(manifest_path.read_text(encoding="utf-8"))
            if previous.get("sha256") == digest and previous.get("publication_date") == day:
                method = previous.get("acquisition_method", method)
                prior = previous.get("pages", [])
                if len(prior) == total:
                    for p, q in zip(pages, prior):
                        if "acquisition" in q:
                            p["acquisition"] = q["acquisition"]
                if "page_count_source" in previous:
                    row.setdefault("page_count_source", previous["page_count_source"])
        except (ValueError, OSError, TypeError):
            pass
    payload = {
        "schema": "newspaper-acquisition-v1", "publisher": row["publisher"],
        "language": publisher_language(row["publisher"]),
        "publication_date": day, "edition": row.get("edition", ""),
        "edition_type": row.get("kind", ""), "edition_id": row.get("edition_id", ""),
        "section": row.get("section", ""), "source": row.get("source", ""),
        "pdf": path.name, "sha256": digest, "page_count": total,
        "expected_pages": total, "page_count_source": row.get("page_count_source", "publisher_adapter"),
        "acquisition_method": method, "verification_status": "verified_basic",
        "verification_scope": "edition navigation, count, structural/rendered blank/repeated-page checks; OCR quality not guaranteed",
        "pages": pages,
        "downstream_hint": "Validate PDF text extraction; use native raster or OCR when text is absent/suspect",
    }
    atomic_write(manifest_path, lambda f: f.write(json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")))
    row.update({"manifest": str(manifest_path), "sha256": digest,
                "acquisition_method": method, "quality": "verified_basic"})
    return row
