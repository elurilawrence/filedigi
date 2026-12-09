"""Canonical Andhra Prabha regions with reversible source relationships."""

from difflib import SequenceMatcher
import re
from typing import Any, TypedDict
from unicodedata import category, normalize

Region = dict[str, Any]
HEADLINES = {"title", "section_header"}
TEXT_ROLES = HEADLINES | {"text"}
TELUGU = re.compile(r"[\u0c00-\u0c7f]")
PAGE_WORD = r"(?:పేజీ\s*లో|పేజిలో|పేజీ|పేజి|పే\.?\s*లో|లో)"
POINTER = re.compile(
    rf"^(?:[•●▪►→»*|:–—.-]+\s*|\d\s+)?"
    rf"(?:వివరాలు\s*(?P<after>\d+)\s*(?:వ\s*)?{PAGE_WORD}"
    rf"|(?P<before>\d+)\s*(?:వ\s*)?{PAGE_WORD}\s*వివరాలు)\s*[.!…»]*$"
)
BYLINE = re.compile(r"(?:^బైలైన్\b|^రచన\s*[:：]|ఆంధ్రప్రభ\s*\)?\s*[:：]|\(ఆంధ్రప్రభ\))")
CAPTION = re.compile(r"^(?:మాట్లాడుతున్న|సత్కరిస్తున్న|పరిశీలిస్తున్న|నివాళులర్పిస్తున్న)(?:\s|$)")


class Relation(TypedDict):
    source_region_id: str
    target_region_id: str
    relation: str
    evidence: str


def area(box: list[int]) -> int:
    return max(0, box[2] - box[0]) * max(0, box[3] - box[1])


def covered(box: list[int], container: list[int]) -> float:
    if not area(box):
        return 0.0
    overlap = [max(box[0], container[0]), max(box[1], container[1]),
               min(box[2], container[2]), min(box[3], container[3])]
    return area(overlap) / area(box)


def text_key(text: str) -> str:
    return "".join(c for c in normalize("NFKC", text).casefold()
                   if category(c)[0] in {"L", "M", "N"})


def page_pointer(text: str) -> int | None:
    clean = " ".join(normalize("NFC", text).translate({0x200C: None, 0x200D: None}).split())
    match = POINTER.fullmatch(clean)
    if match is None:
        return None
    page = int(match["after"] or match["before"])
    return page if page > 0 else None


def mark_alias(region: Region, target: Region, relation: str, evidence: str) -> None:
    region["canonical_region_id"] = target["id"]
    region["canonical_relation"] = relation
    region["canonical_evidence"] = evidence
    region["review_reason"] = "duplicate_detection"


def before_ocr(regions: list[Region]) -> None:
    """Share OCR only for identical same-role crops on the same page."""
    seen: dict[tuple[str, tuple[int, ...]], Region] = {}
    for region in regions:
        if region["kind"] not in TEXT_ROLES:
            continue
        key = region["kind"], tuple(region["bbox"])
        if key in seen:
            mark_alias(region, seen[key], "duplicate", "identical_same_role_crop")
        else:
            seen[key] = region


def matching_headline_line(fragment: Region, line: Region) -> bool:
    if covered(line["bbox"], fragment["bbox"]) < 0.78 or covered(fragment["bbox"], line["bbox"]) < 0.52:
        return False
    key, expected = text_key(fragment["text"]), text_key(line["text"])
    if not key or not expected:
        return False
    if key == expected:
        return True
    same_digits = re.findall(r"\d+", key) == re.findall(r"\d+", expected)
    if same_digits and SequenceMatcher(None, key, expected, autojunk=False).ratio() >= 0.85:
        return True
    # A low-confidence independent OCR pass on the same ink can look garbled.
    # Trust the complete crop only when its line is confident, the ink overlaps
    # strongly both ways, and the fragment still agrees on the Telugu opening.
    return (bool(TELUGU.search(expected)) and len(expected) >= 4
            and key[:2] == expected[:2] and not re.search(r"[0-9]", key + expected)
            and (line.get("confidence") or 0) >= 75
            and (fragment.get("ocr_confidence") or 0) < 65
            and (line.get("confidence") or 0) - (fragment.get("ocr_confidence") or 0) >= 18
            and covered(fragment["bbox"], line["bbox"]) >= 0.65)


def after_ocr(regions: list[Region]) -> dict[str, Any]:
    navigation = []
    for region in regions:
        if region.get("review_reason") or region["kind"] not in TEXT_ROLES | {"list_item"}:
            continue
        if (target := page_pointer(region.get("text", ""))) is not None:
            region["review_reason"] = "page_navigation"
            region["target_page"] = target
            navigation.append(region)

    banners = [r for r in regions if r["kind"] in HEADLINES and not r.get("review_reason")
               and len(r.get("ocr_lines", ())) >= 2]
    for fragment in regions:
        # Existing heading-to-heading grouping uses both headline pieces to
        # repair noisy title text. The ambiguity here is a body-labeled crop.
        if fragment.get("review_reason") or fragment["kind"] != "text":
            continue
        text = fragment.get("text", "").strip()
        if not text or "\n" in text or BYLINE.search(text) or CAPTION.match(text):
            continue
        fits = []
        for banner in banners:
            if (fragment is banner or area(fragment["bbox"]) > 0.55 * area(banner["bbox"])
                    or covered(fragment["bbox"], banner["bbox"]) < 0.94):
                continue
            lines = [line for line in banner["ocr_lines"] if matching_headline_line(fragment, line)]
            if len(lines) == 1:
                fits.append(banner)
        if len(fits) == 1:
            mark_alias(fragment, fits[0], "contained", "same_ocr_headline_line")

    # Preserve the raw detections and the direct source-to-canonical relationship.
    # A provenance record is not part of the validator's page-region list.
    aliases = [r for r in regions if "canonical_region_id" in r]
    relations: list[Relation] = []
    by_id = {r["id"]: r for r in regions}
    for alias in aliases:
        target = by_id[alias["canonical_region_id"]]
        # Exact pre-OCR copies can point at a fragment resolved in the second pass.
        while "canonical_region_id" in target:
            target = by_id[target["canonical_region_id"]]
        alias["canonical_region_id"] = target["id"]
        target.setdefault("source_region_ids", [target["id"]]).append(alias["id"])
        relations.append({"source_region_id": alias["id"], "target_region_id": target["id"],
                          "relation": alias["canonical_relation"], "evidence": alias["canonical_evidence"]})
    suppressed = [
        {**detection, "source_detection_id": f"{region['id']}-d{index}",
         "owner_region_id": region.get("canonical_region_id", region["id"])}
        for region in regions
        for index, detection in enumerate(region.pop("detector_suppressed", ()), 1)
    ]
    return {"aliases": aliases, "navigation": navigation, "relations": relations,
            "suppressed_detections": suppressed}


def photo_overlays(regions: list[Region]) -> list[Relation]:
    photos = [r for r in regions if r["kind"] == "picture" and r.get("article_id")
              and not r.get("review_reason")]
    overlays = []
    for text in regions:
        if (text["kind"] not in TEXT_ROLES or not text.get("article_id") or text.get("review_reason")
                or len(TELUGU.findall(text.get("text", ""))) < 6
                or (text.get("ocr_confidence") or 0) < 75):
            continue
        for photo in photos:
            if photo["article_id"] == text["article_id"] and covered(text["bbox"], photo["bbox"]) >= 0.25:
                overlays.append({"source_region_id": text["id"], "target_region_id": photo["id"],
                                 "relation": "overlay_candidate",
                                 "evidence": "same_article_readable_text_over_photo"})
    return overlays
