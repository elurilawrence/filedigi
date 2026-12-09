# Project SUPER — Mandatory Development Rules

These rules govern every future change to the newspaper collection, article extraction, OCR, storage and retrieval pipelines. They apply to all developers and coding agents working on this project. The extraction-specific requirements below are mandatory for every source, including future publishers.

## 1. Optimize before replacing

- Establish a reproducible baseline before changing an existing implementation. Measure performance on representative, independently verified data; distinguish quality, coverage, reliability, latency and resource use.
- If the existing implementation performs above 75% on the relevant, agreed quality or success metric, retain it and improve it incrementally by default.
- Replace an implementation only when there is a demonstrated material need for replacement and a tested alternative performs better than the existing implementation on the relevant metrics. A higher confidence score alone or a passing synthetic test alone is not sufficient evidence.
- A result at or below 75% permits investigation, not automatic replacement. Analyze failure causes and compare targeted repairs with replacement.
- Do not lower acceptance thresholds, silently discard difficult cases, redefine the measurement or classify unverified data as correct to inflate the score. The 75% rule is a decision threshold, not the final quality target.
- Where independent ground truth or live evidence is unavailable, label the result unverified and keep the existing production path active.

## 2. Publisher-independent extraction — non-negotiable

Do not implement any hardcoded logic, rules, selectors, assumptions, templates or extraction patterns specific to a single newspaper or publisher. The extraction system must remain fully dynamic, generic and adaptable across different newspaper websites, layouts, formats and publishing structures.

Design extraction logic to identify and interpret content based on its actual structure, metadata, layout patterns and contextual relationships rather than relying on newspaper-specific conditions.

- Never branch extraction or article reconstruction behavior on a publisher name, domain, edition label, filename or publisher identifier.
- Do not encode fixed page coordinates, column counts, masthead positions, article boundaries, fonts, field values, or hand-tuned thresholds for one publisher.
- Prefer format and capability detection; actual document metadata, text and visual structure; relative geometry; reading order; semantic roles; spatial relationships; and evidence-backed confidence and uncertainty.
- Publisher IDs may be retained as provenance and grouping metadata. Source entry URLs and authorized login/session integration belong to the acquisition boundary; they must not control extraction decisions.
- A new publisher must use the same extraction implementation without source-specific code or configuration changes to extraction. If a new layout is unsupported, extend a reusable structural capability, validate it across multiple sources and preserve original data for review.
- Existing specialized ingestion and authentication paths must not be replaced merely to impose a generic extraction architecture. Keep collection and extraction independently testable.

## 3. Backward compatibility and regression prevention

- Preserve existing successful acquisition, console login, authenticated session reuse, current-day main/district discovery, PDF output, extraction and storage behavior unless a change is explicitly necessary and justified.
- Snapshot or commit the current code before changes. Never delete existing PDFs, sessions, databases or validated results to install an improvement.
- Keep input/output schemas, paths and public interfaces compatible; use explicit migration and reversible backups when a change is unavoidable.
- Compare baseline and candidate on the same representative documents, dates, editions, languages and metrics. Include both previously supported and held-out unfamiliar layouts, born-digital and scanned inputs where relevant, and difficult failure cases.
- Measure collection completeness, correct issue/date, page integrity, character/word error rates against ground truth, article boundary and reading-order accuracy, field and photo association accuracy, and storage integrity as applicable. Acceptance counts and OCR confidence are not independently measured accuracy.
- Reject candidates that introduce known regressions in existing verified flows or decrease independently measured extraction quality/coverage. Investigate conflicts with evidence; do not hide new failures behind aggregate improvements.
- Maintain explicit review/quarantine for uncertain or incomplete output. Preserve source text, numbers, provenance and auditability.

## 4. Safe development and release

1. Analyze and measure the existing implementation.
2. Decide on the smallest reversible improvement; prefer optimization when the baseline exceeds 75%.
3. Implement generic capabilities in an isolated trial or opt-in path; do not overwrite the working production collector or extractor during experimentation.
4. Run unit, integration and cross-publisher regression tests; perform real-document and live-source verification where applicable.
5. Compare quality, coverage, resource use, reliability and backward compatibility against the unchanged baseline.
6. Promote only a proven improvement. For replacement, document necessity, evidence and superiority; provide a rollback path and seek explicit agreement before switching a working production implementation.
7. If any mandatory gate fails, retain the production path, report the blocker and improve the candidate separately.

A passing test suite is necessary but not by itself proof of live publisher compatibility or extraction accuracy. Never claim untested publish/download or extraction success.

## 5. Objective

Build one scalable, reliable, publisher-independent extraction system that handles both existing and new newspapers without source-specific extraction code changes, while continuously improving verified quality and performance without sacrificing working functionality.
