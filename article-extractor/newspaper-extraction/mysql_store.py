"""Store an entire assembled edition in one InnoDB transaction."""

# Support existing direct script invocations without installing the project.
import sys as _telemetry_sys
from pathlib import Path as _TelemetryPath
_telemetry_root = str(_TelemetryPath(__file__).resolve().parents[2])
if _telemetry_root not in _telemetry_sys.path:
    _telemetry_sys.path.insert(0, _telemetry_root)

from newspaper_observability import (
    instrument as _telemetry_instrument, span as _telemetry_span,
    event as _telemetry_event, exception as _telemetry_exception,
    measure as _telemetry_measure, model_response as _telemetry_model_response,
)
import getpass
import json
import os
import sys


def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def connect():
    try:
        import pymysql
    except ImportError as exc:
        raise RuntimeError("Install the MySQL dependency with pip install -r requirements.txt.") from exc
    user = os.environ.get("NEWSPAPER_DB_USER")
    if not user:
        raise ValueError("Set NEWSPAPER_DB_USER to the newspaper archive account.")
    password = os.environ.get("NEWSPAPER_DB_PASSWORD")
    if password is None:
        if not sys.stdin.isatty():
            raise ValueError("Set NEWSPAPER_DB_PASSWORD for noninteractive runs.")
        password = getpass.getpass("Newspaper MySQL password: ")
    ca = os.environ.get("NEWSPAPER_DB_SSL_CA")
    options = {"ssl_ca": ca, "ssl_verify_cert": True, "ssl_verify_identity": True} if ca else {}
    try:
        return pymysql.connect(
            host=os.environ.get("NEWSPAPER_DB_HOST", "127.0.0.1"),
            port=int(os.environ.get("NEWSPAPER_DB_PORT", "3306")),
            user=user, password=password, database="newspaper_archive",
            charset="utf8mb4", autocommit=False, connect_timeout=10, **options,
        )
    except pymysql.MySQLError as exc:
        raise RuntimeError(f"MySQL connection failed: {exc}") from exc


@_telemetry_instrument("storage.store_issue")
def store_issue(connection, result):
    issue = result["issue"]
    articles = result["articles"]
    if not issue["complete"]:
        raise ValueError("MySQL import requires a complete, nonempty mapping of every PDF page.")
    if not articles:
        raise ValueError("No articles passed the checks. Review the report before importing.")
    issue_fields = ("id", "publisher", "kind", "edition", "issue_date", "source_url",
                    "source_pdf", "pdf_sha256", "mapping_path", "mapping_sha256", "source_pages")
    try:
        with connection.cursor() as cursor:
            # The upsert locks this issue row for the duration of the replacement.
            cursor.execute(
                """INSERT INTO newspaper_issues
                   (issue_id, publisher, edition_kind, edition, issue_date, source_url,
                    source_pdf, pdf_sha256, mapping_path, mapping_sha256, source_pages)
                   VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                   ON DUPLICATE KEY UPDATE
                     publisher=%s, edition_kind=%s, edition=%s, issue_date=%s, source_url=%s,
                     source_pdf=%s, pdf_sha256=%s, mapping_path=%s, mapping_sha256=%s, source_pages=%s""",
                tuple(issue[field] for field in issue_fields + issue_fields[1:]),
            )
            cursor.execute("DELETE FROM newspaper_articles WHERE issue_id=%s", (issue["id"],))
            cursor.execute("DELETE FROM newspaper_review WHERE issue_id=%s", (issue["id"],))
            cursor.executemany(
                """INSERT INTO newspaper_articles
                   (article_id, issue_id, candidate_id, headline, headline_source, pages)
                   VALUES (%s,%s,%s,%s,%s,%s)""",
                [(article["id"], issue["id"], article["candidate_id"], article["headline"],
                  encode(article["headline_source"]), encode(article["pages"])) for article in articles],
            )
            for article in articles:
                store_article_content(cursor, article)
            if result["review"]:
                cursor.executemany(
                    """INSERT INTO newspaper_review (issue_id, item_number, item_type, reason, evidence)
                       VALUES (%s,%s,%s,%s,%s)""",
                    [(issue["id"], number, item["type"], item["reason"], encode(item))
                     for number, item in enumerate(result["review"], start=1)],
                )
        connection.commit()
    except BaseException:
        connection.rollback()
        raise


def store_article_content(cursor, article):
    cursor.executemany(
        """INSERT INTO newspaper_chunks
           (chunk_id, article_id, chunk_number, subheading, chunk_text, pages, source_regions)
           VALUES (%s,%s,%s,%s,%s,%s,%s)""",
        [(chunk["id"], article["id"], chunk["position"], chunk["subheading"], chunk["text"],
          encode(chunk["pages"]), encode(chunk["source_regions"])) for chunk in article["chunks"]],
    )
    if article["assets"]:
        cursor.executemany(
            """INSERT INTO newspaper_assets (article_id, region_id, photo_path, photo_source, caption)
               VALUES (%s,%s,%s,%s,%s)""",
            [(article["id"], asset["region_id"], asset["file"],
              encode({key: value for key, value in asset.items() if key not in {"file", "caption"}}),
              encode(asset["caption"]) if asset["caption"] else None) for asset in article["assets"]],
        )
