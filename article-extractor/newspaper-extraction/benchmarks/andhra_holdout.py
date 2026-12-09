"""Run a blinded Andhra Prabha V8 versus continuity comparison."""

import argparse
from contextlib import closing
from datetime import date
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile
from typing import Any


BENCHMARK_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BENCHMARK_DIR.parents[1]
EDITIONS = {"main": "Ananthapuram Main", "district": "Guntur"}
VARIANTS = {"v8": "0", "continuity": "1"}
LAST_TUNING_DATE = date(2026, 11, 28)
METRICS = ("complete_story_precision", "complete_story_recall", "matched_body_cer")


def fingerprint(path: Path) -> str:
    with path.open("rb") as handle:
        return file_digest(handle, sha256).hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as handle:
            temp = Path(handle.name)
            json.dump(data, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        temp.replace(path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def ref_path(root: Path, edition: str) -> Path:
    return root / "references" / f"{edition}.json"


def prepare(root: Path, day: date, supplied: dict[str, tuple[Path, int | None]]) -> None:
    import pypdfium2 as pdfium

    if day <= LAST_TUNING_DATE:
        raise ValueError(f"Use a fresh date after {LAST_TUNING_DATE}.")
    if (root / "locked.json").exists():
        raise ValueError("This holdout is locked. Use a new output directory for another run.")
    editions = {}
    for kind, (source, expected) in supplied.items():
        pdf = source.resolve(strict=True)
        with pdfium.PdfDocument(pdf) as doc:
            count = len(doc)
        if count < 3 or (expected is not None and count != expected):
            raise ValueError(f"{EDITIONS[kind]} has {count} PDF pages, expected {expected or 'at least 3'}.")
        editions[kind] = {"pdf": str(pdf), "pdf_sha256": fingerprint(pdf), "source_pages": count,
                          "pages": sorted({1, (count + 1) // 2, count})}
    if editions["main"]["pdf_sha256"] == editions["district"]["pdf_sha256"]:
        raise ValueError("Both edition inputs resolve to the same PDF content.")
    manifest = {"issue_date": day.isoformat(), "editions": editions}
    manifest_path = root / "manifest.json"
    if manifest_path.exists() and read_json(manifest_path) != manifest:
        raise ValueError("The output directory already belongs to different holdout inputs.")

    for kind, item in editions.items():
        path = ref_path(root, kind)
        reference = {"edition": EDITIONS[kind], "pdf_sha256": item["pdf_sha256"],
                     "pages": [{"page": n, "reviewed": False, "articles": []} for n in item["pages"]]}
        if not path.exists():
            write_json(path, reference)
        prior = read_json(path)
        if (prior.get("pdf_sha256") != item["pdf_sha256"]
                or [p["page"] for p in prior["pages"]] != item["pages"]):
            raise ValueError(f"{path} does not match the selected PDF and pages.")
        dest = root / "preview" / kind
        dest.mkdir(parents=True, exist_ok=True)
        with pdfium.PdfDocument(item["pdf"]) as doc:
            for number in item["pages"]:
                image = dest / f"page-{number:02}.png"
                if not image.exists():
                    with closing(doc[number - 1]) as page, closing(page.render(scale=2)) as bitmap:
                        bitmap.to_pil().save(image)
        print(f"{kind}: selected PDF pages {item['pages']}; reference {path}", flush=True)
    write_json(manifest_path, manifest)


def frozen_inputs(root: Path, *, lock: bool = False) -> dict[str, Any]:
    from two_edition_gate import validated_reference

    manifest_path = root / "manifest.json"
    manifest = read_json(manifest_path)
    if set(manifest["editions"]) != set(EDITIONS) or date.fromisoformat(manifest["issue_date"]) <= LAST_TUNING_DATE:
        raise ValueError("The manifest must identify both editions on a fresh date.")
    hashes = {"manifest_sha256": fingerprint(manifest_path), "references": {}}
    for kind, item in manifest["editions"].items():
        if fingerprint(Path(item["pdf"])) != item["pdf_sha256"]:
            raise ValueError(f"{kind} PDF has changed since preparation.")
        reference = ref_path(root, kind)
        # Existing gate checks whole-page review and meaningful body/anchor evidence.
        validated_reference(reference, item)
        if read_json(reference)["pdf_sha256"] != item["pdf_sha256"]:
            raise ValueError(f"{kind} reference has the wrong PDF hash.")
        hashes["references"][kind] = fingerprint(reference)
    locked = root / "locked.json"
    if locked.exists():
        if read_json(locked) != hashes:
            raise ValueError("The holdout manifest or reference changed after it was locked.")
    elif lock:
        if any(result_path(root, variant, kind).exists()
               for variant in VARIANTS for kind in EDITIONS):
            raise ValueError("Existing extractor outputs precede this reference lock. Use a fresh directory.")
        write_json(locked, hashes)
    else:
        raise ValueError("No frozen reference. Run the holdout before scoring.")
    return manifest


def result_path(root: Path, variant: str, kind: str) -> Path:
    return root / variant / kind / "extraction.json"


def checked_result(
    path: Path, kind: str, day: str, item: dict[str, Any], flag: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    report = read_json(path)
    issue = report["issue"]
    expected = {"publisher": "andhra-prabha", "kind": kind, "edition": EDITIONS[kind], "issue_date": day,
                "pdf_sha256": item["pdf_sha256"], "source_pages": item["source_pages"],
                "mapped_pages": item["source_pages"], "complete": True}
    if any(issue.get(key) != value for key, value in expected.items()):
        raise ValueError(f"{path} has a different edition, date, source PDF, or incomplete mapping.")
    map_path = Path(issue["mapping_path"])
    if not map_path.is_absolute():
        map_path = PROJECT_ROOT / map_path
    raw = map_path.read_bytes()
    if sha256(raw).hexdigest() != issue["mapping_sha256"]:
        raise ValueError(f"{path} does not match its exact mapping file.")
    mapping = json.loads(raw)
    settings = mapping["settings"]
    if settings["pdf_sha256"] != item["pdf_sha256"]:
        raise ValueError(f"{map_path} does not match the locked source PDF.")
    if settings.get("andhra_prabha_layout_version") != 8:
        raise ValueError(f"{map_path} did not use Andhra Prabha V8.")
    if settings["parameters"].get("andhra_continuity", 0) != int(flag):
        raise ValueError(f"{map_path} has the wrong setting for ARTICLE_CONTINUITY={flag}.")
    if [page["number"] for page in mapping["pages"]] != list(range(1, item["source_pages"]+1)):
        raise ValueError(f"{map_path} is missing physical PDF pages.")
    return report, mapping


def run(root: Path) -> None:
    mapper_check = ("import mapping; "
                    "assert mapping.ANDHRA_PRABHA_LAYOUT_VERSION == 8 "
                    "and getattr(mapping, 'ANDHRA_CONTINUITY_VERSION', None) == 1, "
                    "'Install the V8 continuity update first'")
    subprocess.run([sys.executable, "-c", mapper_check], cwd=PROJECT_ROOT, check=True)
    manifest = frozen_inputs(root, lock=True)
    day = manifest["issue_date"]
    for kind, item in manifest["editions"].items():
        for variant, flag in VARIANTS.items():
            report_path = result_path(root, variant, kind)
            if report_path.exists():
                checked_result(report_path, kind, day, item, flag)
                print(f"{kind} {variant}: reusing verified extraction", flush=True)
                continue
            env = {**os.environ, "ARTICLE_CONTINUITY": flag, "ARTICLE_HEADLINE_TRACE": "0"}
            dest = report_path.parent
            print(f"{kind} {variant}: {dest}", flush=True)
            subprocess.run([sys.executable, "newspaper-extraction/validate_edition.py",
                            "--date", day, "--publisher", "andhra-prabha", "--kind", kind,
                            "--edition", EDITIONS[kind], "--pdf", item["pdf"], "--overlays",
                            "--output", str(dest)], cwd=PROJECT_ROOT, env=env, check=True)
            checked_result(report_path, kind, day, item, flag)


def comparable_settings(mapping: dict[str, Any]) -> dict[str, Any]:
    settings = mapping["settings"]
    params = {k: v for k, v in settings["parameters"].items() if k != "andhra_continuity"}
    return {**settings, "parameters": params}


def format_pct(value: float | None) -> str:
    return "n/a" if value is None else f"{100*value:.1f}%"


def score(root: Path) -> None:
    import benchmark_layout
    from two_edition_gate import TARGET

    manifest = frozen_inputs(root)
    editions = {}
    for kind, item in manifest["editions"].items():
        reference = read_json(ref_path(root, kind))
        reports = {}
        mappings = {}
        for variant, flag in VARIANTS.items():
            report, mapping = checked_result(result_path(root, variant, kind), kind,
                                             manifest["issue_date"], item, flag)
            rows = benchmark_layout.source_records("extraction", report, item["pdf_sha256"])
            reports[variant] = benchmark_layout.scores(reference, rows, max_cer=0.15)
            mappings[variant] = mapping
        v8, updated = (reports[variant] for variant in VARIANTS)
        if comparable_settings(mappings["v8"]) != comparable_settings(mappings["continuity"]):
            raise ValueError(f"{kind} is not a fair comparison. Mapper settings differ beyond continuity.")
        delta = {name: round(100 * (updated[name]-v8[name]), 4)
                 if updated[name] is not None and v8[name] is not None else None for name in METRICS}
        cases = sorted(p["number"] for p in mappings["continuity"]["pages"] if p.get("editorial_panel"))
        editions[kind] = {"pdf_sha256": item["pdf_sha256"], "sample_pages": item["pages"],
                          "editorial_panel_pages": cases, "editorial_panel_sample_pages": sorted(set(cases) & set(item["pages"])),
                          "variants": reports, "delta_percentage_points": delta,
                          "continuity_meets_65_percent_gate": all(
                              updated[m] is not None and updated[m] >= TARGET for m in METRICS[:2])}
        for metric in METRICS:
            change = "n/a" if delta[metric] is None else f"{delta[metric]:+.1f} pp"
            print(f"{kind:8} {metric:26} {format_pct(v8[metric]):>6} -> {format_pct(updated[metric]):>6} ({change})")
    output = root / "holdout-score.json"
    write_json(output, {"issue_date": manifest["issue_date"], "scope": "locked full-page sample",
                        "complete_story_gate": TARGET, "editions": editions})
    print(output)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    setup = subs.add_parser("prepare")
    setup.add_argument("output", type=Path)
    setup.add_argument("--date", type=date.fromisoformat, required=True)
    for kind in EDITIONS:
        setup.add_argument(f"--{kind}-pdf", type=Path, required=True)
        setup.add_argument(f"--{kind}-pages", type=int)
    for action in ("run", "score"):
        subs.add_parser(action).add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        root = args.output.resolve()
        if args.action == "prepare":
            prepare(root, args.date, {kind: (getattr(args, f"{kind}_pdf"), getattr(args, f"{kind}_pages"))
                                     for kind in EDITIONS})
        elif args.action == "run":
            run(root)
            score(root)
        else:
            score(root)
        return 0
    except (ValueError, KeyError, TypeError, OSError, ImportError, subprocess.CalledProcessError) as exc:
        print(f"andhra holdout: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
