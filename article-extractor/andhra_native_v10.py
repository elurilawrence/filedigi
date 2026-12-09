"""Born-digital newspaper layout proposals from PDF typography and separator rules.

Legacy font glyph codes are used for geometry only. All published candidate text
comes from the corresponding rendered PDF crop and remains traceable to it.
"""

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from io import BytesIO
from math import ceil, floor
import os
import subprocess
from typing import Iterable

from PIL import Image, ImageOps
import fitz

Box = tuple[float, float, float, float]
VERSION = 10


@dataclass(frozen=True)
class NativeLine:
    box: Box
    font: str
    size: float
    chars: int
    block: int
    index: int


@dataclass
class Group:
    box: Box
    lines: list[NativeLine] = field(default_factory=list)
    size: float = 0.0

    @classmethod
    def first(cls, line: NativeLine) -> "Group":
        return cls(line.box, [line], line.size)

    def add(self, line: NativeLine) -> None:
        self.box = bounding([self.box, line.box])
        self.lines.append(line)
        self.size = max(self.size, line.size)


@dataclass
class PageGeometry:
    body_font: str
    body_size: float
    heads: list[Group]
    paragraphs: list[Group]
    stories: list[tuple[Group, list[Group]]]
    lines: list[NativeLine]


def bounding(boxes: Iterable[Box]) -> Box:
    values = list(boxes)
    return (min(b[0] for b in values), min(b[1] for b in values),
            max(b[2] for b in values), max(b[3] for b in values))


def width(box: Box) -> float:
    return box[2] - box[0]


def height(box: Box) -> float:
    return box[3] - box[1]


def horizontal_coverage(a: Box, b: Box) -> float:
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) / max(0.01, min(width(a), width(b)))


def center_x(box: Box) -> float:
    return (box[0] + box[2]) / 2


def group_headlines(lines: list[NativeLine]) -> list[Group]:
    groups: list[Group] = []
    for line in sorted(lines, key=lambda item: (item.box[1], item.box[0])):
        box = line.box
        fits: list[tuple[float, float, Group]] = []
        for group in groups:
            previous = group.lines[-1].box
            gap = box[1] - previous[3]
            small, large = sorted((group.size, line.size))
            if (-0.32 * small <= gap <= 0.5 * large
                    and horizontal_coverage(previous, box) > 0.65
                    and abs(center_x(previous) - center_x(box)) < 0.38 * min(width(previous), width(box))
                    and small / large >= 0.60):
                fits.append((abs(gap), abs(center_x(previous) - center_x(box)), group))
        if fits:
            min(fits, key=lambda value: value[:2])[2].add(line)
        else:
            groups.append(Group.first(line))
    return groups


def group_body(lines: list[NativeLine], base: float) -> list[Group]:
    """Retain native block boundaries and split paragraphs around photo edges."""
    blocks: dict[int, list[NativeLine]] = defaultdict(list)
    for line in lines:
        blocks[line.block].append(line)
    result: list[Group] = []
    for block in sorted(blocks):
        groups: list[Group] = []
        for line in sorted(blocks[block], key=lambda item: (item.box[1], item.box[0])):
            box = line.box
            matching = []
            for group in groups:
                a = group.box
                gap = box[1] - a[3]
                aligned = (horizontal_coverage(box, a) > 0.60
                           and (abs(box[0] - a[0]) < 1.8 * base
                                or (abs(box[2] - a[2]) < 1.5 * base and width(box) < 1.2 * width(a))))
                same_row = (abs(box[1] - group.lines[-1].box[1]) < 0.4 * base
                            and box[0] - a[2] < 2 * base and box[0] >= a[0])
                if -0.95 * base <= gap <= 1.35 * base and (aligned or same_row):
                    matching.append(group)
            if matching:
                matching[-1].add(line)
            else:
                groups.append(Group.first(line))
        result.extend(group for group in groups if sum(line.chars for line in group.lines) >= 45)
    return result


def native_groups(page: fitz.Page) -> PageGeometry | None:
    """Return geometry only where enough typeset body text is available."""
    data = page.get_text("dict", flags=fitz.TEXTFLAGS_DICT & ~fitz.TEXT_PRESERVE_IMAGES)
    frequencies: Counter = Counter()
    lines: list[NativeLine] = []
    for block_index, block in enumerate(data["blocks"]):
        for index, row in enumerate(block.get("lines", ())):
            if abs(row["dir"][0]) < 0.98:
                continue
            spans = [span for span in row["spans"] if span["text"].strip()]
            if not spans:
                continue
            main = max(spans, key=lambda span: len(span["text"].strip()))
            box = tuple(row["bbox"])
            if (width(box) <= 0 or box[1] < page.rect.height * 0.025
                    or box[3] > page.rect.height * 0.99):
                continue
            line = NativeLine(box, main["font"], main["size"],
                              sum(len(span["text"].strip()) for span in spans), block_index, index)
            lines.append(line)
            frequencies[line.font, round(line.size, 1)] += line.chars
    if not frequencies:
        return None
    (font, base), count = frequencies.most_common(1)[0]
    if count < 1800 or count / sum(frequencies.values()) < 0.45:
        return None
    body = [line for line in lines if 0.82 * base <= line.size <= 1.25 * base
            and (line.font == font or line.font.startswith("AP"))]
    titles = [line for line in lines if line.font != font and line.size >= 1.8 * base
              and line.chars >= 4 and width(line.box) >= 3 * base]
    return PageGeometry(font, base, group_headlines(titles), group_body(body, base), [], lines)


def separator_rules(page: fitz.Page, base: float) -> list[Box]:
    rules = []
    for drawing in page.get_drawings():
        if drawing.get("type") not in ("s", "fs"):
            continue
        for item in drawing["items"]:
            if item[0] != "l":
                continue
            a, b = item[1:3]
            rule = (min(a.x, b.x), min(a.y, b.y), max(a.x, b.x), max(a.y, b.y))
            if ((height(rule) < 2.5 and width(rule) > base * 6)
                    or (width(rule) < 2.5 and height(rule) > base * 5)):
                rules.append(rule)
    return rules


def separated(head: Box, body: Box, rules: list[Box], base: float) -> bool:
    for rule in rules:
        if (height(rule) < 2.5 and head[3] + base * 0.2 < rule[1] < body[1] - base * 0.2
                and max(0, min(body[2], rule[2]) - max(body[0], rule[0])) >= 0.75 * width(body)
                and max(0, min(head[2], rule[2]) - max(head[0], rule[0])) >= 0.3 * width(head)):
            return True
        if (width(rule) < 2.5 and rule[1] < body[1] + base and rule[3] > head[3] - base
                and (head[2] < rule[0] < body[0] or body[2] < rule[0] < head[0])):
            return True
    return False


def primary_heads(geometry: PageGeometry) -> list[tuple[int, Group]]:
    """Smaller adjacent display text under a larger heading is a deck candidate."""
    heads, paragraphs, base = geometry.heads, geometry.paragraphs, geometry.body_size
    decks = set()
    for i, head in enumerate(heads):
        for j, larger in enumerate(heads):
            if i == j:
                continue
            gap = head.box[1] - larger.box[3]
            if (larger.size >= head.size * 1.18 and -0.2 * larger.size <= gap <= 2 * base
                    and horizontal_coverage(head.box, larger.box) >= 0.7
                    and width(head.box) <= 1.14 * width(larger.box)):
                intervening_body = any(
                    horizontal_coverage(body.box, head.box) > 0.65
                    and larger.box[3] <= body.box[1] and body.box[3] <= head.box[1]
                    and len(body.lines) >= 2 for body in paragraphs
                )
                if not intervening_body:
                    decks.add(i)
    return [(i, head) for i, head in enumerate(heads) if i not in decks]


def panel_bounds(active: list[tuple[int, Group]], rules: list[Box],
                 base: float, page_width: float, page_height: float) -> list[tuple[int, Box]]:
    """Allow text beside a large title when a whole panel supports its ownership."""
    panels = []
    edges = [(0, 0, page_width, 0), *rules, (0, page_height, page_width, page_height)]
    for index, head in active:
        a = head.box
        if head.size < base * 3.5:
            continue
        tops = [r for r in edges if height(r) < 2.5 and a[1] - page_height * 0.05 <= r[1] <= a[1] + base * 0.3
                and r[0] <= a[0] + base and r[2] >= a[2] - base]
        bottoms = [r for r in edges if height(r) < 2.5 and a[3] + base * 2 < r[1] < a[1] + page_height * 0.48
                   and r[0] <= a[0] + base and r[2] >= a[2] - base]
        if not tops or not bottoms:
            continue
        top, bottom = max(tops, key=lambda r: r[1]), min(bottoms, key=lambda r: r[1])
        x0, x1 = max(top[0], bottom[0]), min(top[2], bottom[2])
        if x1 - x0 < width(a):
            continue
        has_competitor = any(j != index and x0 - base <= other.box[0] and other.box[2] <= x1 + base
                             and top[1] <= other.box[1] < bottom[1] - base for j, other in active)
        if not has_competitor:
            panels.append((index, (x0, top[1], x1, bottom[1])))
    # A wide upper headline can span columns beside a photo. A nearly level
    # row of new headlines across the sheet supplies its lower boundary.
    for index, head in active:
        a = head.box
        if head.size < base * 4.8 or width(a) < page_width * 0.64 or a[1] > page_height * 0.09:
            continue
        below = sorted((other.box[1], j, other) for j, other in active if other.box[1] > a[3] + base * 4)
        if not below:
            continue
        boundary = below[0][0]
        row = [other for y, _, other in below if y - boundary <= base * 1.2]
        if len(row) >= 2 and max(h.box[2] for h in row) - min(h.box[0] for h in row) >= 0.8 * page_width:
            panels.append((index, (0, a[1], page_width, boundary)))
    return panels


def within(box: Box, bounds: Box, tolerance: float) -> bool:
    return (bounds[0] - tolerance <= box[0] and box[2] <= bounds[2] + tolerance
            and bounds[1] - tolerance <= box[1] and box[3] <= bounds[3] + tolerance)


def propose(page: fitz.Page) -> PageGeometry | None:
    geometry = native_groups(page)
    if geometry is None:
        return None
    base = geometry.body_size
    rules = separator_rules(page, base)
    active = primary_heads(geometry)
    panels = panel_bounds(active, rules, base, page.rect.width, page.rect.height)
    owners = defaultdict(list)
    for body in geometry.paragraphs:
        choices = {index for index, bounds in panels if within(body.box, bounds, base * 0.4)}
        if len(choices) == 1:
            owners[choices.pop()].append(body)
            continue
        if len(choices) > 1:
            # Multiple bounded owners are ambiguous.
            continue
        options = []
        for index, head in active:
            gap = body.box[1] - head.box[3]
            overlap = horizontal_coverage(body.box, head.box)
            if (-max(base * 0.55, head.size * 0.17) <= gap <= page.rect.height * 0.31
                    and overlap >= 0.37 and not separated(head.box, body.box, rules, base)):
                options.append((max(0, gap) / page.rect.height + 0.09 * (1 - overlap), index))
        options.sort()
        if options and (len(options) == 1 or options[1][0] - options[0][0] > 0.006):
            owners[options[0][1]].append(body)
    geometry.stories = [(head, owners[index]) for index, head in active
                        if sum(len(group.lines) for group in owners[index]) >= 4]
    return geometry


def reading_order(groups: list[Group]) -> list[Group]:
    columns: list[list[Group]] = []
    for group in sorted(groups, key=lambda item: (item.box[0], item.box[1])):
        col = next((column for column in columns if horizontal_coverage(group.box, column[0].box) >= 0.65), None)
        if col is None:
            columns.append([group])
        else:
            col.append(group)
    return [group for column in columns for group in sorted(column, key=lambda item: item.box[1])]


def crop_box(box: Box, page_size: tuple[float, float], image_size: tuple[int, int]) -> list[int]:
    width_pt, height_pt = page_size
    w, h = image_size
    x0, y0, x1, y1 = box
    return [max(0, floor(x0 * w / width_pt) - 1), max(0, floor(y0 * h / height_pt) - 1),
            min(w, ceil(x1 * w / width_pt) + 1), min(h, ceil(y1 * h / height_pt) + 1)]


def recognize_crop(image: Image.Image, box: list[int], language: str) -> str:
    crop = ImageOps.expand(ImageOps.autocontrast(image.crop(box).convert("L"), cutoff=1), border=12, fill=255)
    stream = BytesIO()
    crop.save(stream, format="PNG")
    timeout = int(os.environ.get("ARTICLE_OCR_TIMEOUT", "240"))
    result = subprocess.run(["tesseract", "stdin", "stdout", "-l", language, "--psm", "6"],
                            input=stream.getvalue(), capture_output=True, timeout=timeout,
                            check=True, env={**os.environ, "OMP_THREAD_LIMIT": "1"})
    return result.stdout.decode("utf-8").strip()


def page_mapping(page: fitz.Page, image: Image.Image, number: int) -> dict:
    geometry = propose(page)
    result = {"number": number, "size": list(image.size), "regions": [], "articles": [],
              "review_region_ids": [], "native_v10": {"version": VERSION, "status": "unsupported_native_text"}}
    if geometry is None:
        return result
    page_size = (page.rect.width, page.rect.height)
    diagnostics = result["native_v10"]
    diagnostics.update(status="proposals_only", body_font=geometry.body_font, body_font_size=geometry.body_size)
    used: set[int] = set()

    def new_region(group: Group, kind: str, *, read: bool) -> dict:
        box = crop_box(group.box, page_size, image.size)
        x0, y0, x1, y1 = box
        region = {"id": f"p{number:03d}-n{len(result['regions']) + 1:04d}", "page": number,
                  "kind": kind, "bbox": box, "bbox_normalized": [x0 / image.width, y0 / image.height,
                                                                 x1 / image.width, y1 / image.height],
                  "bbox_pdf_points": list(group.box), "source_native_lines": [
                      {"block": line.block, "line": line.index, "bbox_pdf_points": list(line.box),
                       "font": line.font, "font_size": line.size} for line in group.lines]}
        used.add(id(group))
        if read:
            try:
                region.update(text=recognize_crop(image, box, "tel" if kind == "title" else "tel+eng"),
                              text_source="tesseract")
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
                region.update(text="", review_reason="native_ocr_failed")
        else:
            region.update(text="", review_reason="native_owner_unresolved")
        result["regions"].append(region)
        return region

    for head, body in sorted(geometry.stories, key=lambda pair: pair[0].box[1]):
        title = new_region(head, "title", read=True)
        paragraphs = [new_region(group, "text", read=True) for group in reading_order(body)]
        if not title["text"] or not all(region["text"] for region in paragraphs):
            for region in [title, *paragraphs]:
                region.setdefault("review_reason", "native_article_has_missing_ocr")
            continue
        article_id = "a-" + title["id"]
        for region in [title, *paragraphs]:
            region["article_id"] = article_id
        result["articles"].append({"id": article_id, "page": number, "headline": title["text"],
                                   "headline_region_id": title["id"], "block_ids": [r["id"] for r in paragraphs],
                                   "ordered_region_ids": [r["id"] for r in paragraphs], "photo_ids": [],
                                   "status": "candidate", "continuation_pages": [],
                                   "text": "\n".join(r["text"] for r in paragraphs)})
    # Source geometry for every unused proposal survives for review. OCR can
    # be retried from the source PDF rather than guessing a nearby owner.
    for group in geometry.heads:
        if id(group) not in used:
            new_region(group, "title", read=False)
    for group in geometry.paragraphs:
        if id(group) not in used:
            new_region(group, "text", read=False)
    classified = {(line.block, line.index) for group in geometry.heads + geometry.paragraphs for line in group.lines}
    diagnostics["unclassified_native_lines"] = [
        {"block": line.block, "line": line.index, "bbox_pdf_points": list(line.box),
         "font": line.font, "font_size": line.size}
        for line in geometry.lines if (line.block, line.index) not in classified
    ]
    result["review_region_ids"] = [r["id"] for r in result["regions"] if r.get("review_reason")]
    return result
