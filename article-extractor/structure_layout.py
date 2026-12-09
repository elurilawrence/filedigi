"""Page-local geometric evidence for the publisher-independent mapper."""
from difflib import SequenceMatcher
import re
from statistics import median
from unicodedata import normalize

HEADINGS = {"title", "section_header"}
BODY = {"text", "list_item"}
TEXT = HEADINGS | BODY | {"caption"}


def width(box):
    return box[2] - box[0]


def height(box):
    return box[3] - box[1]


def area(box):
    return width(box) * height(box)


def shared_x(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0]))


def shared_y(a, b):
    return max(0, min(a[3], b[3]) - max(a[1], b[1]))


def contains(outer, inner):
    return shared_x(outer, inner) * shared_y(outer, inner) / area(inner)


def line_height(region):
    lines = region.get("ocr_lines", [])
    sizes = [height(row["bbox"]) for row in lines if height(row["bbox"]) > 0]
    return median(sizes) if sizes else height(region["bbox"]) / max(1, len(region.get("text", "").splitlines()))


def body_scale(regions, page_height):
    # Multi-line bodies give a more robust scale than a single detector box.
    sizes = [line_height(r) for r in regions if r["kind"] in BODY
             and len(r.get("text", "").splitlines()) >= 3 and not r.get("review_reason")]
    return median(sizes) if sizes else page_height * 0.008


def key(text):
    text = normalize("NFC", text).casefold().replace("\u200c", "").replace("\u200d", "")
    return " ".join(text.split())


def mark_duplicate(region, canonical):
    region["review_reason"] = "duplicate_detection"
    region["duplicate_of"] = canonical["id"]


def active(regions, kinds):
    return [r for r in regions if r["kind"] in kinds and not r.get("review_reason")]


def hold_page_banners(regions, page_width, page_height, scale):
    """Hold compound edge graphics containing separate oversized display text."""
    for picture in sorted(active(regions, {"picture"}), key=lambda r: area(r["bbox"]), reverse=True):
        box = picture["bbox"]
        if picture.get("review_reason") or box[1] > 0.045 * page_height or box[3] > 0.16 * page_height or width(box) < 0.35 * page_width:
            continue
        inside = [r for r in regions if r is not picture and contains(box, r["bbox"]) >= 0.93]
        labels = [r for r in inside if r["kind"] in TEXT and r.get("text", "").strip()]
        headings = [r for r in labels if r["kind"] in HEADINGS and line_height(r) >= 2.0 * scale]
        # Independent label boxes and no paragraph-sized text inside the graphic
        # are needed together. A large photo or a headline on its own is insufficient.
        separate = any(shared_y(h["bbox"], r["bbox"]) < 0.2 * min(height(h["bbox"]), height(r["bbox"]))
                       for h in headings for r in labels if r is not h)
        paragraph = any(r["kind"] in BODY and len(r["text"].splitlines()) >= 3 for r in labels)
        if headings and separate and not paragraph:
            for r in (picture, *inside):
                if not r.get("review_reason"):
                    r["review_reason"] = "suspected_page_banner"
                    r["structure_evidence"] = {"container_region_id": picture["id"]}


def exact_text_duplicates(regions, scale):
    """Preserve one canonical copy of geometrically coincident identical text."""
    rows = active(regions, TEXT)
    def rank(r):
        heading = r["kind"] in HEADINGS and (
            (r.get("layout_score") or 0) >= 0.65 or line_height(r) >= 1.10 * scale)
        return (heading, r["kind"] in BODY, r.get("ocr_confidence") or 0,
                r.get("layout_score") or 0)
    ordered = sorted(rows, key=rank, reverse=True)
    kept = []
    for r in ordered:
        text = key(r.get("text", ""))
        if not text:
            continue
        match = next((other for other in kept if key(other.get("text", "")) == text
                      and contains(other["bbox"], r["bbox"]) >= 0.85
                      and contains(r["bbox"], other["bbox"]) >= 0.85), None)
        if match:
            mark_duplicate(r, match)
        else:
            kept.append(r)


def redundant_caption_candidates(regions):
    # A crop of the opening body line cannot serve as a second photo caption.
    bodies = active(regions, BODY)
    for caption in active(regions, {"caption"}):
        text = key(caption.get("text", ""))
        if not text:
            continue
        for body in bodies:
            line = key(body.get("text", "").split("\n", 1)[0])
            if contains(body["bbox"], caption["bbox"]) >= 0.9 and line.startswith(text) and (
                    len(line) == len(text) or line[len(text):len(text) + 1].isspace()):
                caption["review_reason"] = "caption_duplicates_body"
                caption["structure_evidence"] = {"body_region_id": body["id"]}
                break


def hold_nested_pictures(regions):
    pictures = sorted(active(regions, {"picture"}), key=lambda r: area(r["bbox"]), reverse=True)
    for i, parent in enumerate(pictures):
        if parent.get("review_reason"):
            continue
        for child in pictures[i + 1:]:
            if child.get("review_reason"):
                continue
            if (contains(parent["bbox"], child["bbox"]) >= 0.96
                    and (parent.get("layout_score") or 0) >= (child.get("layout_score") or 0) + 0.15):
                child["review_reason"] = "nested_picture_candidate"
                child["structure_evidence"] = {"container_region_id": parent["id"]}


def prepare_regions(regions, page_width, page_height):
    scale = body_scale(regions, page_height)
    hold_page_banners(regions, page_width, page_height, scale)
    exact_text_duplicates(regions, scale)
    redundant_caption_candidates(regions)
    hold_nested_pictures(regions)
    return scale


def intro_subheadings(headings, bodies, scale):
    """Find smaller adjacent heading lines before the first paragraph starts."""
    parents = {}
    ordered = sorted(headings, key=lambda r: (r["bbox"][1], r["bbox"][0], r["id"]))
    for i, child in enumerate(ordered):
        box = child["bbox"]
        options = []
        for parent in ordered[:i]:
            prior = parent["bbox"]
            gap = box[1] - prior[3]
            if not -0.15 * scale <= gap <= 2.0 * scale:
                continue
            if shared_x(box, prior) < 0.78 * min(width(box), width(prior)):
                continue
            contained = shared_x(box, prior) >= 0.9 * width(box)
            if not contained and abs(box[0] - prior[0]) > 0.16 * max(width(box), width(prior)) and abs(
                    (box[0] + box[2]) - (prior[0] + prior[2])) > 0.25 * max(width(box), width(prior)):
                continue
            ratio = 1.12 if parent["id"] in parents else 0.85
            if line_height(child) > ratio * line_height(parent):
                continue
            if any(prior[3] - 0.2 * scale <= r["bbox"][1] < box[1] - 0.2 * scale
                   and shared_x(r["bbox"], box) >= 0.5 * min(width(r["bbox"]), width(box))
                   for r in bodies):
                continue
            follows = any(-0.15 * scale <= r["bbox"][1] - box[3] <= 3.5 * scale
                          and shared_x(r["bbox"], box) >= 0.5 * min(width(r["bbox"]), width(box))
                          for r in bodies)
            if follows:
                options.append(parent)
        roots = {parents.get(parent["id"], parent["id"]) for parent in options}
        if len(roots) == 1:
            parents[child["id"]] = roots.pop()
    return parents


def nested_title_candidates(headings):
    """Keep one heading box when a second detection repeats a contained line."""
    ordered = sorted(headings, key=lambda r: (area(r["bbox"]), r.get("layout_score") or 0), reverse=True)
    for i, parent in enumerate(ordered):
        if parent.get("review_reason"):
            continue
        for child in ordered[i + 1:]:
            if child.get("review_reason") or contains(parent["bbox"], child["bbox"]) < 0.9:
                continue
            if height(child["bbox"]) > 0.85 * height(parent["bbox"]):
                continue
            a = key(child.get("text", ""))
            if not a or len(a) < 12:
                continue
            for line in parent.get("text", "").splitlines():
                b = key(line)
                if not b or re.findall(r"\d+", a) != re.findall(r"\d+", b):
                    continue
                if a == b or (min(len(a), len(b)) >= 0.8 * max(len(a), len(b))
                              and SequenceMatcher(None, a, b).ratio() >= 0.92):
                    mark_duplicate(child, parent)
                    break


def associate_photos(regions, articles, headlines, scale):
    """Assign pictures only when the article's headline and body support the placement."""
    photos = active(regions, {"picture"})
    by_id = {r["id"]: r for r in regions}
    bodies = {a["id"]: [r for r in active(regions, BODY) if r.get("article_id") == a["id"]]
              for a in articles}
    heading_by_article = {a["id"]: by_id[a["headline_region_id"]] for a in articles}
    for photo in photos:
        box = photo["bbox"]
        options = []
        for article in articles:
            title = heading_by_article[article["id"]]
            head = title["bbox"]
            members = bodies[article["id"]]
            if not members:
                continue
            support = max(shared_x(box, r["bbox"]) / width(box) for r in (title, *members))
            if support < 0.55:
                continue
            # Above-title photographs require a row of multiple pictures
            # immediately adjoining the title; single illustrations stay in review.
            if box[3] <= head[1] + scale:
                row = [p for p in photos if p is not photo
                       and shared_y(p["bbox"], box) >= 0.8 * min(height(p["bbox"]), height(box))
                       and shared_x(p["bbox"], head) >= 0.55 * width(p["bbox"])
                       and abs(p["bbox"][3] - head[1]) <= 1.5 * scale
                       and shared_x(p["bbox"], box) < 0.10 * min(width(p["bbox"]), width(box))
                       and max(0, max(p["bbox"][0], box[0]) - min(p["bbox"][2], box[2])) <= 2 * scale]
                if (abs(box[3] - head[1]) > 1.5 * scale or shared_x(box, head) < 0.55 * width(box)
                        or not row):
                    continue
                earlier_body = any(
                    (shared_x(box, r["bbox"]) >= 0.5 * width(box)
                     or max(0, max(box[0], r["bbox"][0]) - min(box[2], r["bbox"][2])) <= scale)
                    and shared_y(box, r["bbox"]) >= 0.45 * min(height(box), height(r["bbox"]))
                    for owner, blocks in bodies.items() if owner != article["id"] for r in blocks)
                if earlier_body:
                    continue
            elif box[1] < head[1] - scale:
                continue
            # A competing headline in the same horizontal space between the
            # selected title and the picture blocks ownership.
            if any(other is not title and head[3] - 0.2 * scale <= other["bbox"][1] < box[3]
                   and shared_x(other["bbox"], box) >= 0.55 * width(box)
                   for other in headlines):
                continue
            near_body = [r["id"] for r in members if (
                (shared_x(box, r["bbox"]) >= 0.5 * min(width(box), width(r["bbox"]))
                 and max(0, max(box[1], r["bbox"][1]) - min(box[3], r["bbox"][3])) <= 3.5 * scale)
                or (shared_y(box, r["bbox"]) >= 0.45 * min(height(box), height(r["bbox"]))
                    and max(0, max(box[0], r["bbox"][0]) - min(box[2], r["bbox"][2])) <= 1.5 * scale)
            )]
            # In a photo band, a subheading may separate the picture and body.
            if near_body or box[3] <= head[1] + scale:
                options.append((article, near_body))
        if len(options) == 1:
            article, body_ids = options[0]
            photo["article_id"] = article["id"]
            photo["structure_evidence"] = {
                "headline_region_id": article["headline_region_id"],
                "body_region_ids": body_ids,
                "relationship": "adjacent_body" if body_ids else "above_headline_photo_row",
            }
            article["photo_ids"].append(photo["id"])
        elif options:
            photo["review_reason"] = "ambiguous_photo_owner"
            photo["structure_evidence"] = {"candidate_article_ids": [a["id"] for a, _ in options]}
        else:
            photo["review_reason"] = "photo_ownership_unconfirmed"
