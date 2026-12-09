"""Conservative recovery for wide Andhra Prabha editorial panels."""

from dataclasses import dataclass, field
from difflib import SequenceMatcher
import re
from typing import Any

from andhra_regions import area, covered, mark_alias, text_key

Region = dict[str, Any]
HEADINGS = {"title", "section_header"}
BODY = {"text", "list_item"}
SCRIPT_WORD = re.compile(r"[\u0c00-\u0c63]+")
DATELINE = re.compile(r"ఆంధ్రప్రభ\s*\)?\s*[:：]")
DIGITS = re.compile(r"\d+")


@dataclass
class Panel:
    headline: Region
    ordered: list[Region]
    pictures: list[Region]
    aliases: list[tuple[Region, tuple[Region, ...]]] = field(default_factory=list)
    divider: int = 0
    deck_ids: set[str] = field(default_factory=set)

    @property
    def region_ids(self) -> set[str]:
        return {r["id"] for r in [self.headline, *self.ordered, *self.pictures,
                                 *(alias for alias, _ in self.aliases)]}

    def apply(self) -> dict[str, Any]:
        """Publish a confirmed region assignment and its duplicate relationships."""
        owner = f"a-{self.headline['id']}"
        self.headline["article_id"] = owner
        for region in [*self.ordered, *self.pictures]:
            region["article_id"] = owner
            if region["id"] in self.deck_ids and region["kind"] in HEADINGS:
                region["detected_kind"] = region["kind"]
                region["kind"] = "text"
        aliases = []
        for duplicate, retained_regions in self.aliases:
            relation = "split_into" if len(retained_regions) > 1 else "contained"
            mark_alias(duplicate, retained_regions[-1], relation, "matching_panel_text")
            for retained in retained_regions:
                retained.setdefault("source_region_ids", [retained["id"]]).append(duplicate["id"])
                aliases.append({"source_region_id": duplicate["id"], "target_region_id": retained["id"],
                                "relation": relation, "evidence": "matching_panel_text"})
        return {"headline_id": self.headline["id"], "article_id": owner,
                "ordered_region_ids": [r["id"] for r in self.ordered],
                "photo_ids": [r["id"] for r in self.pictures],
                "divider_y": self.divider, "relations": aliases}


def overlaps_x(a: list[int], b: list[int]) -> float:
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) / min(a[2]-a[0], b[2]-b[0])


def terms(text: str) -> set[str]:
    # These seven-character Telugu prefixes tolerate changes of inflection.
    return {part[:7] for part in SCRIPT_WORD.findall(text_key_by_word(text)) if len(part) >= 7}


def text_key_by_word(text: str) -> str:
    return " ".join(text_key(word) for word in text.split())


def page_divider(image: Any) -> int | None:
    """Find a near-page-width dark rule enclosing an upper editorial panel."""
    width, height = image.size
    x0, x1 = round(0.03 * width), round(0.97 * width)
    top, bottom = round(0.31 * height), round(0.77 * height)
    gray = image.crop((x0, top, x1, bottom)).convert("L")
    minimum = round(0.88 * width)
    dark = gray.point([1 if i < 150 else 0 for i in range(256)]).tobytes()
    row_width = x1 - x0
    start = None
    for offset in range(bottom - top):
        row = dark[offset * row_width:(offset + 1) * row_width]
        if row.count(1) >= minimum:
            if start is None:
                start = offset
        elif start is not None:
            if offset - start <= max(3, round(height * 0.003)):
                return top + start
            start = None
    return None


def has_large_image(image: Any, title: list[int], pictures: list[Region]) -> bool:
    width, height = image.size
    if any(-0.007 * height <= p["bbox"][1] - title[3] <= 0.032 * height
           and p["bbox"][2] - p["bbox"][0] >= 0.32 * width
           and p["bbox"][3] - p["bbox"][1] >= 0.10 * height
           and overlaps_x(title, p["bbox"]) >= 0.82 for p in pictures):
        return True
    # Some PDFs have a clearly visible picture that Heron did not box.
    crop = image.crop((title[0], title[3] + round(0.012 * height), title[2],
                       title[3] + round(0.10 * height))).convert("RGB").resize((72, 24))
    textured = 0
    for row in range(crop.height):
        colors = [crop.getpixel((x, row)) for x in range(crop.width)]
        textured += sum(max(c) - min(c) >= 25 and min(c) < 180 for c in colors) >= 0.40 * crop.width
    return textured >= 16


def duplicate_in_panel(region: Region, retained: Region) -> bool:
    if area(region["bbox"]) >= 0.86 * area(retained["bbox"]) or covered(region["bbox"], retained["bbox"]) < 0.91:
        return False
    key = text_key(region["text"])
    if len(key) < 8:
        return False
    for line in retained["text"].splitlines():
        candidate = text_key(line)
        if DIGITS.findall(key) != DIGITS.findall(candidate):
            continue
        if key == candidate or SequenceMatcher(None, key, candidate, autojunk=False).ratio() >= 0.83:
            return True
    return key in text_key(retained["text"])


def group_panel_columns(blocks: list[Region], width: int) -> list[list[Region]]:
    columns: list[list[Region]] = []
    for region in sorted(blocks, key=lambda r: (r["bbox"][0], r["bbox"][1], r["id"])):
        for column in columns:
            if abs(region["bbox"][0]-column[0]["bbox"][0]) <= 0.038*width:
                column.append(region)
                break
        else:
            columns.append([region])
    return columns


def infer_upper_panel(regions: list[Region], image: Any) -> Panel | None:
    """Accept a dominant story only when a divider, layout, and text agree."""
    width, height = image.size
    if min(width, height) < 100 or (divider := page_divider(image)) is None:
        return None
    upper = [r for r in regions if "canonical_region_id" not in r and not r.get("review_reason")
             and 0.028 * height <= r["bbox"][1] < r["bbox"][3] <= divider + 0.004 * height]
    titles = [r for r in upper if r["kind"] in HEADINGS | BODY
              and 0.04 * height <= r["bbox"][1] <= 0.16 * height
              and r["bbox"][2] - r["bbox"][0] >= 0.34 * width
              and r["bbox"][3] - r["bbox"][1] >= 0.021 * height
              and 8 <= len(text_key(r.get("text", ""))) <= 95
              and 1 <= len(r["text"].splitlines()) <= 2 and not DATELINE.search(r["text"])]
    if len(titles) != 1:
        return None
    title = titles[0]
    box = title["bbox"]
    pictures = [r for r in upper if r["kind"] == "picture"]
    if not has_large_image(image, box, pictures):
        return None
    # An independently prominent heading is a competing article, even on a shared topic.
    if any(r is not title and r["kind"] in HEADINGS and r.get("text")
           and r["bbox"][3] - r["bbox"][1] >= 0.62 * (box[3] - box[1])
           and r["bbox"][2] - r["bbox"][0] >= 0.26 * width for r in upper):
        return None
    openings = [r for r in upper if r.get("text") and
                DATELINE.search(" ".join(r["text"].splitlines()[:2]))]
    independent_openings: list[Region] = []
    for opening in sorted(openings, key=lambda r: -area(r["bbox"])):
        if all(covered(opening["bbox"], prior["bbox"]) < 0.85 for prior in independent_openings):
            independent_openings.append(opening)
    if len(independent_openings) > 1:
        return None

    # Preserve independently detected subheading + paragraph rather than their composite OCR box.
    readable = [r for r in upper if r is not title and r["kind"] in HEADINGS | BODY and r.get("text")]
    aliases: list[tuple[Region, tuple[Region, ...]]] = []
    for wrap in readable:
        if wrap["kind"] not in BODY or len(wrap["text"]) < 95:
            continue
        nested = [r for r in readable if r is not wrap and covered(r["bbox"], wrap["bbox"]) >= 0.93]
        heads = [r for r in nested if r["kind"] in HEADINGS and duplicate_in_panel(r, wrap)]
        tails = [r for r in nested if r["kind"] in BODY and len(text_key(r["text"])) >= 0.58*len(text_key(wrap["text"]))]
        if len(heads) != 1 or len(tails) != 1:
            continue
        head, tail = heads[0], tails[0]
        joined = text_key(head["text"] + " " + tail["text"])
        original = text_key(wrap["text"])
        if head["bbox"][3] <= tail["bbox"][1] and DIGITS.findall(joined) == DIGITS.findall(original):
            if SequenceMatcher(None, joined, original, autojunk=False).ratio() >= 0.81:
                aliases.append((wrap, (head, tail)))
    composite_ids = {candidate["id"] for candidate, _ in aliases}
    readable = [r for r in readable if r["id"] not in composite_ids]

    paragraphs = [r for r in readable if r["kind"] in BODY | HEADINGS
                  and len(r["text"]) >= 110 and len(r["text"].splitlines()) >= 3
                  and 0.12*width <= r["bbox"][2]-r["bbox"][0] <= 0.32*width]
    left = [r for r in paragraphs if r["bbox"][2] <= box[0]+0.040*width
            and r["bbox"][1] <= box[1]+0.037*height]
    if len(left) != 1:
        return None
    lead = left[0]
    seed = terms(lead["text"])
    if len(seed) < 10:
        return None
    supported = [r for r in paragraphs if r is lead or len(terms(r["text"]) & seed) >= 3]
    # A coverage check prevents a partial match from swallowing an independent column.
    columns = group_panel_columns(supported, width)
    if (len(columns) < 3 or columns[-1][0]["bbox"][0]-columns[0][0]["bbox"][0] < 0.55*width
            or sum(max(r["bbox"][3] for r in col) >= divider - 0.058*height for col in columns) < 3):
        return None

    retained = []
    for region in sorted(readable, key=lambda r: (-area(r["bbox"]), r["id"])):
        duplicate = next((r for r in retained if duplicate_in_panel(region, r)), None)
        if duplicate is not None:
            aliases.append((region, (duplicate,)))
        else:
            retained.append(region)
    retired = {r["id"] for r, _ in aliases}
    body = [r for r in supported if r["id"] not in retired]
    if lead not in body:
        return None
    deck = [r for r in body if r is not lead and r["kind"] in HEADINGS | {"list_item"}
            and r["bbox"][1] <= box[1] + 0.025*height and r["bbox"][3] < 0.29*height]
    # A multiline display box can be detected as ordinary text.
    deck.extend(r for r in body if r["kind"] == "text" and r is not lead
                and r["bbox"][0] >= box[2]-0.015*width
                and r["bbox"][1] <= box[1]+0.025*height and r["bbox"][3] < 0.23*height)

    additions = []
    body_ids = {r["id"] for r in body}
    for r in retained:
        if r["id"] in body_ids:
            continue
        matches = [block for block in body if overlaps_x(r["bbox"], block["bbox"]) >= 0.80
                   and -0.004*height <= block["bbox"][1]-r["bbox"][3] <= 0.012*height]
        if r["kind"] in HEADINGS and 4 <= len(r["text"]) < 110 and len(matches) == 1:
            additions.append(r)
        elif DATELINE.search(r["text"]) and len(r["text"]) < 100 and len(matches) == 1:
            additions.append(r)

    flow_columns = group_panel_columns([r for r in [*body, *additions] if r is not lead and r not in deck], width)
    order = [lead, *sorted(deck, key=lambda r: (r["bbox"][1], r["id"]))]
    order.extend(r for col in flow_columns for r in sorted(col, key=lambda r: (r["bbox"][1], r["id"])))
    order_ids = {r["id"] for r in order}
    relevant_aliases = [(original, selected) for original, selected in aliases
                        if all(r["id"] in order_ids for r in selected)]
    panel_photos = [p for p in pictures if any(overlaps_x(p["bbox"], r["bbox"]) >= 0.80
                    and -0.012*height <= r["bbox"][1] - p["bbox"][3] <= 0.045*height
                    for r in [*body, *additions])
                    or (overlaps_x(p["bbox"], box) >= 0.80
                        and -0.007*height <= p["bbox"][1]-box[3] <= 0.032*height)]
    return Panel(title, order, panel_photos, relevant_aliases, divider, {r["id"] for r in deck})


def continuation_candidates(pages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Record same-issue continuation evidence for review without joining articles."""
    by_page = {p["number"]: p for p in pages}
    results = []
    for page in pages:
        number = page["number"]
        located: dict[tuple[str | None, int], set[str]] = {}
        articles = {a["id"]: a for a in page["articles"]}
        active = [r for r in page["regions"] if r.get("article_id") in articles
                  and r["kind"] in HEADINGS | BODY]
        for article in articles.values():
            for target in article.get("continuation_pages", []):
                if target != number:
                    located.setdefault((article["id"], target), set())
        for pointer in page.get("region_provenance", {}).get("navigation", []):
            target = pointer["target_page"]
            if target == number:
                continue
            _, height = page["size"]
            box = pointer["bbox"]
            owners = {r["article_id"] for r in active
                      if -0.006*height <= box[1] - r["bbox"][3] <= 0.028*height
                      and overlaps_x(box, r["bbox"]) >= 0.70}
            owner = next(iter(owners)) if len(owners) == 1 else None
            located.setdefault((owner, target), set()).add(pointer["id"])
        for (owner, destination), markers in sorted(located.items(), key=lambda item: (item[0][1], item[0][0] or "")):
            candidates = []
            source = articles.get(owner)
            source_regions = ([source["headline_region_id"], *source.get("block_ids", [])] if source else [])
            target_page = by_page.get(destination)
            if source is not None and target_page is not None:
                key = text_key(source["headline"])
                shared_terms = terms(source["headline"])
                for other in target_page["articles"]:
                    other_key = text_key(other["headline"])
                    same_heading = len(key) >= 12 and key == other_key
                    shared = len(shared_terms & terms(other["headline"]))
                    if same_heading or shared >= 2:
                        candidates.append({
                            "article_id": other["id"], "headline_region_id": other["headline_region_id"],
                            "evidence": "same_headline" if same_heading else "shared_headline_terms",
                            "shared_terms": shared, "source_region_ids": [other["headline_region_id"],
                                                                          *other.get("block_ids", [])],
                        })
                candidates.sort(key=lambda c: (c["evidence"] != "same_headline", -c["shared_terms"], c["article_id"]))
            if source is None:
                reason = "source_owner_not_unique"
            elif target_page is None:
                reason = "destination_not_mapped"
            elif not candidates:
                reason = "no_destination_headline_match"
            else:
                reason = "confirm_destination" if len(candidates) == 1 else "competing_destinations"
            results.append({"source_page": number, "target_page": destination, "source_article_id": owner,
                            "pointer_region_ids": sorted(markers), "source_region_ids": source_regions,
                            "status": "needs_review", "reason": reason, "candidates": candidates})
    return results
