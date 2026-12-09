"""Evidence-based Andhra Prabha story repair, without issue-specific coordinates."""

from collections import Counter
from dataclasses import dataclass
from difflib import SequenceMatcher
import re
from typing import Any, Callable

import numpy as np

from andhra_regions import covered, text_key

VERSION = 1
HEADINGS = {"title", "section_header"}
BODY = {"text", "list_item"}
TELUGU = re.compile(r"[\u0c05-\u0c39]")
PAGE_WORD = r"పే\s*[జబ]\s*[ీి]\s*లో"
INLINE = re.compile(
    rf"(?<![\w.])(?P<marker>(?:[→►»›•●DlIల]\s*)?(?P<page>\d{{1,2}})"
    rf"\s*(?:వ|న)?\s*{PAGE_WORD}[.…!\s]*)$"
)
POINTER_ONLY = re.compile(r"^(?:వివరాలు\s*)?(?:[→►»›•●DlIల]\s*)?(\d{1,2})\s*లో[.…!\s]*$")
NEWS_BYLINE = re.compile(r"^[^\n:]{3,35}ఆంధ్రప్రభ[^\n:]{0,32}:")
PHONE = re.compile(r"(?:\+91[-\s]*)?\d{10}(?:[\s,.;/]+(?:\+91[-\s]*)?\d{10})*[.;\s]*")
FROM_FRONT = re.compile(r"మొదట[ిే]\s*పే[జబ][ీి]\s*తరువాయి|మొదటి\s*పేజీ\s*కొనసాగింపు")
STOP_WORDS = {"సమాచారం", "వివరాలు", "కొనసాగింపు", "పేజీలో"}
JSON = dict[str, Any]


@dataclass(frozen=True)
class Rule:
    y: float
    left: float
    right: float


@dataclass(frozen=True)
class Band:
    top: float
    bottom: float
    left: float
    right: float
    title_id: str

    def contains(self, box: list[float]) -> bool:
        x0, y0, x1, y1 = box
        return (x0 >= self.left - .009 and x1 <= self.right + .009
                and y0 >= self.top - .003 and y1 <= self.bottom + .003)


def horizontal_rules(image: Any) -> list[Rule]:
    """Find thin printed separators using long runs of ink and their thickness."""
    gray = np.asarray(image.convert("L"))
    height, width = gray.shape
    max_thickness = max(2, round(.0024 * height))
    segments: list[tuple[int, int, int, int]] = []
    for y, row in enumerate(gray):
        if y < .07 * height or y > .96 * height:
            continue
        edges = np.flatnonzero(np.diff(np.r_[False, row < 200, False]))
        for left, right in zip(edges[::2], edges[1::2]):
            if right - left < .30 * width:
                continue
            if (segments and y <= segments[-1][1] + 1
                    and abs(left - segments[-1][2]) < .009 * width
                    and abs(right - segments[-1][3]) < .009 * width):
                first, _, x0, x1 = segments[-1]
                segments[-1] = (first, y, max(x0, left), min(x1, right))
            else:
                segments.append((y, y, left, right))
    return [Rule((first + last) / (2 * height), int(left) / width, int(right) / width)
            for first, last, left, right in segments
            if last - first + 1 <= max_thickness]


def candidate_bands(rules: list[Rule], regions: dict[str, JSON], articles: list[JSON]) -> list[Band]:
    proposals = []
    for article in articles:
        region = regions[article["headline_region_id"]]
        x0, y0, x1, y1 = region["bbox_normalized"]
        if (y1 - y0 < .021 or len(TELUGU.findall(region.get("text", ""))) < 7
                or region.get("review_reason") or region.get("text_source") == "manual"):
            continue
        for top in reversed(rules):
            if not (-.002 <= y0 - top.y <= .026 and x0 >= top.left - .01
                    and x1 <= top.right + .01 and x1 - x0 >= .37 * (top.right - top.left)):
                continue
            lower = next((bottom for bottom in rules if bottom.y > y1
                          and bottom.left <= top.left + .012
                          and bottom.right >= top.right - .012), None)
            if lower and .08 <= lower.y - top.y <= .38:
                proposals.append(Band(top.y, lower.y, top.left, top.right, region["id"]))
                break
    # Competing headlines in the same bounded strip leave ownership to review.
    counts = Counter((b.top, b.bottom, b.left, b.right) for b in proposals)
    return [b for b in proposals if counts[b.top, b.bottom, b.left, b.right] == 1]


def rebuild(article: JSON, ordered: list[JSON]) -> None:
    article["block_ids"] = [r["id"] for r in ordered]
    article["ordered_region_ids"] = list(article["block_ids"])
    sections = []
    section = {"subheading_region_id": None, "subheading": None, "body_region_ids": []}
    for region in ordered:
        if region["kind"] in HEADINGS:
            if section["subheading_region_id"] or section["body_region_ids"]:
                sections.append(section)
            section = {"subheading_region_id": region["id"], "subheading": region["text"], "body_region_ids": []}
        else:
            section["body_region_ids"].append(region["id"])
    if section["subheading_region_id"] or section["body_region_ids"]:
        sections.append(section)
    article["sections"] = sections
    article["text"] = "\n\n".join(r["text"] for r in ordered)
    if not any(r["kind"] in BODY for r in ordered):
        article["status"] = "needs_review"
    elif not article["continuation_pages"]:
        article["status"] = "candidate"


def column_overlap(a: list[float], b: list[float]) -> bool:
    overlap = min(a[2], b[2]) - max(a[0], b[0])
    gap = max(a[1], b[1]) - min(a[3], b[3])
    return (overlap > 0 and (abs(a[0] - b[0]) <= .055
            or (gap <= .035 and overlap >= .78 * min(a[2] - a[0], b[2] - b[0]))))


def panel_order(regions: list[JSON]) -> list[JSON]:
    columns: list[list[JSON]] = []
    for region in sorted(regions, key=lambda r: (r["bbox_normalized"][0], r["bbox_normalized"][1])):
        box = region["bbox_normalized"]
        matches = [c for c in columns if column_overlap(box, c[0]["bbox_normalized"])]
        if matches:
            matches[0].append(region)
        else:
            columns.append([region])
    return [r for col in columns for r in sorted(col, key=lambda x: x["bbox_normalized"][1])]


def repair_bands(page: JSON, rules: list[Rule]) -> None:
    regions = {r["id"]: r for r in page["regions"]}
    articles = {a["id"]: a for a in page["articles"]}
    bands = candidate_bands(rules, regions, page["articles"])
    traces = page.setdefault("story_v9", {}).setdefault("ownership", [])
    active: list[tuple[Band, JSON, list[JSON], list[JSON]]] = []
    for band in bands:
        title = regions[band.title_id]
        owner = articles.get(title.get("article_id"))
        if owner is None:
            continue
        members = [r for r in page["regions"] if band.contains(r["bbox_normalized"])
                   and not r.get("review_reason") and r.get("text_source") != "manual"]
        peers = [r for r in members if r["id"] != band.title_id and r["kind"] in HEADINGS
                 and r.get("article_id") in articles
                 and articles[r["article_id"]]["headline_region_id"] == r["id"]]
        # A subordinate deck should sit close to and horizontally under the primary headline.
        other_title = [r for r in peers if r["bbox_normalized"][1] - title["bbox_normalized"][3] > .081
                       or r["bbox_normalized"][0] < title["bbox_normalized"][0] - .028
                       or r["bbox_normalized"][2] > title["bbox_normalized"][2] + .015]
        if other_title:
            continue
        body = [r for r in members if r["kind"] in BODY and len(TELUGU.findall(r.get("text", ""))) >= 18]
        if len(body) < 2:
            continue
        active.append((band, owner, members, peers))
    for band, owner, members, peers in active:
        member_ids = {r["id"] for r in members}
        if any(any(other.contains(r["bbox_normalized"]) for r in members)
               for other, other_owner, _, _ in active if other_owner is not owner):
            continue
        peer_owners = {r["id"]: r["article_id"] for r in peers}
        allowed = {owner["id"], *peer_owners.values()}
        if any(r.get("article_id") in peer_owners.values() and r["id"] not in member_ids
               and r["kind"] in BODY and r.get("text") and not r.get("review_reason")
               and not PHONE.fullmatch(" ".join(r["text"].split())) for r in page["regions"]):
            continue
        # Touch outside ownership only when a separately certified band owns the block.
        for r in members:
            if r["kind"] not in BODY | HEADINGS or r["id"] == band.title_id or not r.get("text"):
                continue
            prior = r.get("article_id")
            other = articles.get(prior)
            if r["kind"] in HEADINGS and r["id"] not in peer_owners:
                if prior != owner["id"]:
                    continue
            if r["kind"] in BODY and len(TELUGU.findall(r["text"])) < 18 and prior not in allowed:
                continue
            if other and prior not in allowed:
                other_title = regions[other["headline_region_id"]]
                if band.contains(other_title["bbox_normalized"]):
                    continue
            if prior != owner["id"]:
                traces.append({"region_id": r["id"], "prior_article_id": prior,
                               "article_id": owner["id"], "evidence": "printed_horizontal_rules"})
                r["article_id"] = owner["id"]
                if r["kind"] in HEADINGS:
                    r["kind"] = "section_header"
        captions = {r["photo_id"]: r for r in members if r["kind"] == "caption" and r.get("photo_id")}
        for photo in members:
            caption = captions.get(photo["id"])
            prior = photo.get("article_id")
            if photo["kind"] != "picture" or caption is None or prior == owner["id"]:
                continue
            if prior in articles and band.contains(regions[articles[prior]["headline_region_id"]]["bbox_normalized"]):
                continue
            if prior in articles:
                articles[prior]["photo_ids"] = [rid for rid in articles[prior]["photo_ids"] if rid != photo["id"]]
            if photo["id"] not in owner["photo_ids"]:
                owner["photo_ids"].append(photo["id"])
            for region in (photo, caption):
                traces.append({"region_id": region["id"], "prior_article_id": region.get("article_id"),
                               "article_id": owner["id"], "evidence": "photo_and_caption_inside_story_border"})
                region["article_id"] = owner["id"]
        for r in page["regions"]:
            if (r.get("article_id") in allowed and r["id"] not in member_ids
                    and r.get("text") and PHONE.fullmatch(" ".join(r["text"].split()))):
                r["review_reason"] = "publisher_contact"
                r.pop("article_id", None)
                traces.append({"region_id": r["id"], "article_id": None, "evidence": "phone_outside_story_border"})
        for peer in peers:
            peer_id = peer["id"]
            old_article = articles.get(peer_owners[peer_id])
            if old_article is None or peer.get("article_id") != owner["id"]:
                continue
            for r in page["regions"]:
                if r.get("article_id") == old_article["id"]:
                    if r["id"] in member_ids and r["kind"] in {"picture", "caption"}:
                        r["article_id"] = owner["id"]
                        if r["kind"] == "picture" and r["id"] not in owner["photo_ids"]:
                            owner["photo_ids"].append(r["id"])
                    else:
                        r.pop("article_id", None)
            articles.pop(old_article["id"])
        # A former owner's block list must reflect any transferred paragraphs.
        for article in list(articles.values()):
            if article is not owner:
                prior = [regions[rid] for rid in article["block_ids"]]
                still_owned = [r for r in prior if r.get("article_id") == article["id"]]
                if still_owned != prior:
                    rebuild(article, still_owned)
        exact = [r for r in members if r["id"] != band.title_id and r.get("article_id") == owner["id"]
                 and r["kind"] in BODY | HEADINGS and r.get("text") and not r.get("review_reason")]
        # Captions and overall decks are structurally distinct from body paragraphs.
        rebuild(owner, panel_order(exact))
        page["story_v9"].setdefault("bands", []).append({"article_id": owner["id"], "top": band.top,
                                                        "bottom": band.bottom, "left": band.left, "right": band.right})
    page["articles"][:] = articles.values()


def repair_byline_candidates(page: JSON) -> None:
    """A repeated dateline crop at the start of a body belongs to the story above."""
    regions = {r["id"]: r for r in page["regions"]}
    articles = {a["id"]: a for a in page["articles"]}
    for alias in list(articles.values()):
        head = regions[alias["headline_region_id"]]
        text = head.get("text", "")
        if not NEWS_BYLINE.match(text) or head.get("review_reason") or len(text_key(text)) < 22:
            continue
        blocks = [regions[rid] for rid in alias["block_ids"]]
        prefix_matches = [r for r in blocks if r["kind"] in BODY and not r.get("review_reason")
                          and len(r.get("text", "")) >= 180 and covered(head["bbox"], r["bbox"]) >= .60
                          and text_key(r["text"]).startswith(text_key(text))]
        if len(prefix_matches) != 1:
            continue
        body = prefix_matches[0]
        left, top, right, _ = body["bbox_normalized"]
        choices = []
        for article in articles.values():
            if article is alias:
                continue
            title = regions[article["headline_region_id"]]
            x0, _, x1, bottom = title["bbox_normalized"]
            overlap = min(x1, right) - max(x0, left)
            if (.022 < top - bottom <= .16 and overlap >= .78 * (right - left)
                    and len(TELUGU.findall(title.get("text", ""))) >= 8
                    and not title.get("review_reason")):
                choices.append(article)
        if len(choices) != 1:
            continue
        owner = choices[0]
        prior = [regions[rid] for rid in owner["block_ids"]]
        for r in page["regions"]:
            if r.get("article_id") == alias["id"]:
                r["article_id"] = owner["id"]
        head.pop("article_id", None)
        head.update(review_reason="duplicate_detection", canonical_region_id=body["id"],
                    canonical_relation="contained", canonical_evidence="byline_prefix_of_same_body")
        source_ids = body.setdefault("source_region_ids", [body["id"]])
        source_ids.extend(rid for rid in head.get("source_region_ids", [head["id"]]) if rid not in source_ids)
        provenance = page.setdefault("region_provenance", {})
        for record in [*provenance.get("aliases", []), *provenance.get("relations", [])]:
            for field in ("canonical_region_id", "target_region_id"):
                if record.get(field) == head["id"]:
                    record[field] = body["id"]
        provenance.setdefault("aliases", []).append(head)
        provenance.setdefault("relations", []).append({
            "source_region_id": head["id"], "target_region_id": body["id"],
            "relation": "contained", "evidence": "byline_prefix_of_same_body",
        })
        owner["photo_ids"] = list(dict.fromkeys([*owner["photo_ids"], *alias["photo_ids"]]))
        # A short bullet deck above the bylined opening is metadata for the story.
        for r in prior:
            if (r["kind"] in BODY and r["bbox_normalized"][3] < top - .015
                    and len(r.get("text", "")) < 260
                    and len(r.get("text", "").splitlines()) >= 3):
                r["kind"] = "section_header"
        rebuild(owner, [*prior, *blocks])
        articles.pop(alias["id"])
        page["story_v9"]["ownership"].append({"region_id": body["id"], "prior_article_id": alias["id"],
                                                "article_id": owner["id"], "evidence": "same_column_byline_prefix"})
    page["articles"][:] = articles.values()
    page["regions"][:] = [r for r in page["regions"] if r.get("canonical_evidence") != "byline_prefix_of_same_body"]


def marker_target(text: str, *, isolated: bool) -> tuple[int, int] | None:
    match = INLINE.search(text)
    if match:
        return int(match["page"]), match.start("marker")
    if isolated and (match := POINTER_ONLY.fullmatch(text.strip())):
        return int(match[1]), 0
    return None


def collect_jumps(page: JSON) -> None:
    diagnostics = page.setdefault("story_v9", {})
    diagnostics["jumps"] = []
    indexes = {r["id"]: r for r in page["regions"]}
    heading_owners = {article["headline_region_id"]: article["id"] for article in page["articles"]}
    navigation_articles = set()
    for r in page["regions"]:
        if (r["kind"] not in HEADINGS | BODY or r.get("review_reason")
                or r.get("text_source") == "manual"):
            continue
        text = r.get("text", "")
        box = r["bbox_normalized"]
        compact = box[2] - box[0] <= .12 and box[3] - box[1] <= .037
        mark = marker_target(text, isolated=compact)
        if mark is None:
            continue
        target, start = mark
        body = text[:start].rstrip()
        if text_key(body) == text_key("వివరాలు"):
            body = ""
        owner = r.get("article_id")
        if not body and r["id"] in heading_owners:
            navigation_articles.add(heading_owners[r["id"]])
            owner = None
        diagnostics["jumps"].append({"region_id": r["id"], "source_page": page["number"],
                                    "target_page": target, "article_id": owner,
                                    "marker": text[start:].strip()})
        r["raw_text_v9"] = text
        if body and TELUGU.search(body):
            r["text"] = body
        else:
            r["review_reason"] = "page_navigation"
            r.pop("article_id", None)
    for r in page.get("region_provenance", {}).get("navigation", []):
        diagnostics["jumps"].append({"region_id": r["id"], "source_page": page["number"],
                                    "target_page": r["target_page"], "article_id": None,
                                    "marker": r.get("text", "")})
    # Standalone pointers are retained as provenance but removed from article body.
    for r in page["regions"]:
        if r.get("article_id") in navigation_articles:
            r.pop("article_id", None)
    page["articles"][:] = [a for a in page["articles"] if a["id"] not in navigation_articles]
    for article in page["articles"]:
        heading = indexes[article["headline_region_id"]]
        if "raw_text_v9" in heading:
            article["headline"] = heading["text"]
        blocks = [indexes[x] for x in article["block_ids"]]
        if any("raw_text_v9" in r for r in blocks):
            rebuild(article, [r for r in blocks if r.get("review_reason") != "page_navigation"])


def apply_page(page: JSON, image: Any, retry: Callable[[JSON], tuple[str, float | None]] | None = None) -> None:
    if page.get("story_v9", {}).get("version") == VERSION:
        return
    page["story_v9"] = {"version": VERSION}
    repair_bands(page, horizontal_rules(image))
    repair_byline_candidates(page)
    if retry:
        heads = {a["headline_region_id"]: a for a in page["articles"]}
        for region in page["regions"]:
            article = heads.get(region["id"])
            old = region.get("text", "")
            confidence = region.get("ocr_confidence")
            if (article is None or confidence is None or region.get("text_source") != "tesseract"
                    or confidence >= 78 or (confidence >= 55 and not re.search(r"[A-Z]{2,}", old))):
                continue
            text, score = retry(region)
            similarity = SequenceMatcher(None, text_key(text), text_key(old), autojunk=False).ratio()
            if (score is None or score < max(60, confidence + 6) or similarity < .55
                    or len(TELUGU.findall(text)) < max(5, .82 * len(TELUGU.findall(old)))
                    or re.findall(r"\d+", old) != re.findall(r"\d+", text)):
                continue
            region["ocr_v9_previous"] = {"text": old, "confidence": confidence}
            region.update(text=text, ocr_confidence=score, ocr_retry=True)
            article["headline"] = text
    collect_jumps(page)
    navigation = [r for r in page["regions"] if r.get("review_reason") == "page_navigation"]
    if navigation:
        targets = {jump["region_id"]: jump["target_page"] for jump in page["story_v9"]["jumps"]}
        for region in navigation:
            region["target_page"] = targets.get(region["id"])
        page.setdefault("region_provenance", {}).setdefault("navigation", []).extend(navigation)
        page["regions"][:] = [r for r in page["regions"] if r.get("review_reason") != "page_navigation"]
    page["review_region_ids"] = [
        r["id"] for r in page["regions"]
        if (r["kind"] in HEADINGS | BODY | {"caption", "picture", "table"} and not r.get("article_id"))
        or (r.get("text_source") == "tesseract" and (r.get("ocr_confidence") or 0) < 55)
    ]


def headline_score(source: str, target: str) -> float:
    left, right = text_key(source), text_key(target)
    if not left or not right:
        return 0.
    return SequenceMatcher(None, left, right, autojunk=False).ratio()


def token_evidence(left: str, right: str) -> int:
    def tokens(text: str) -> set[str]:
        return {key for term in text.split() if len(key := text_key(term)) >= 5 and key not in STOP_WORDS
                and len(TELUGU.findall(term)) >= 3}
    return len(tokens(left) & tokens(right))


def plan_links(pages: list[JSON]) -> list[JSON]:
    """Only explicit page jumps and unique matching destinations can be confirmed."""
    by_number = {p["number"]: p for p in pages}
    result = []
    seen = set()
    for page in pages:
        sources = {a["id"]: a for a in page["articles"]}
        regions = {r["id"]: r for r in page["regions"]}
        for jump in page.get("story_v9", {}).get("jumps", []):
            origin, destination = jump["article_id"], jump["target_page"]
            key = (origin or jump["region_id"], destination)
            if key in seen:
                continue
            seen.add(key)
            source = sources.get(origin)
            next_page = by_number.get(destination)
            row = {**jump, "status": "needs_review", "reason": "destination_not_mapped", "matches": []}
            result.append(row)
            if source is None or regions[source["headline_region_id"]].get("review_reason"):
                row["reason"] = "source_owner_unresolved"
                continue
            if next_page is None or destination == page["number"] or not source["block_ids"]:
                continue
            nearest = []
            next_regions = {r["id"]: r for r in next_page["regions"]}
            for target in next_page["articles"]:
                intro = target.get("text", "")[:280]
                score = headline_score(source["headline"], target["headline"])
                target_heading = next_regions[target["headline_region_id"]]
                if (score >= .58 and len(target.get("text", "")) >= 120
                        and not target_heading.get("review_reason")):
                    nearest.append({"article_id": target["id"], "headline_similarity": round(score, 4),
                                    "shared_headline_terms": token_evidence(source["headline"], target["headline"]),
                                    "from_front_marker": bool(FROM_FRONT.search(intro))})
            nearest.sort(key=lambda r: (-r["headline_similarity"], -r["shared_headline_terms"], r["article_id"]))
            row["matches"] = nearest
            if not nearest:
                row["reason"] = "no_destination_headline_match"
                continue
            best = nearest[0]
            confirmed = ((best["headline_similarity"] >= .92
                          and len(text_key(source["headline"])) >= 12
                          and best["shared_headline_terms"] >= 2)
                         or (best["headline_similarity"] >= .80 and best["shared_headline_terms"] >= 2
                             and best["from_front_marker"]))
            unique = len(nearest) == 1 or best["headline_similarity"] - nearest[1]["headline_similarity"] >= .12
            if confirmed and unique:
                row.update(status="confirmed", reason="explicit_jump_unique_headline",
                           target_article_id=best["article_id"])
            else:
                row["reason"] = "ambiguous_or_weak_destination"
    links = [row for row in result if row["status"] == "confirmed"]
    sources = Counter(row["article_id"] for row in links)
    destinations = Counter(row["target_article_id"] for row in links)
    pending_sources = {row["article_id"] for row in result if row.get("article_id")}
    for row in links:
        if (sources[row["article_id"]] != 1 or destinations[row["target_article_id"]] != 1
                or row["target_article_id"] in pending_sources):
            row.update(status="needs_review", reason="conflicting_continuations")
    return result
