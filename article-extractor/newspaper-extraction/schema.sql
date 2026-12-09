CREATE DATABASE IF NOT EXISTS newspaper_archive
    CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
USE newspaper_archive;

CREATE TABLE IF NOT EXISTS newspaper_issues (
    issue_id CHAR(64) CHARACTER SET ascii COLLATE ascii_bin PRIMARY KEY,
    publisher VARCHAR(255) NOT NULL,
    edition_kind VARCHAR(255) NOT NULL,
    edition VARCHAR(255) NOT NULL,
    issue_date DATE NOT NULL,
    source_url TEXT,
    source_pdf TEXT NOT NULL,
    pdf_sha256 CHAR(64) CHARACTER SET ascii NOT NULL,
    mapping_path TEXT NOT NULL,
    mapping_sha256 CHAR(64) CHARACTER SET ascii NOT NULL,
    source_pages INT UNSIGNED NOT NULL,
    INDEX issue_lookup (publisher(64), edition(100), issue_date)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS newspaper_articles (
    article_id CHAR(64) CHARACTER SET ascii COLLATE ascii_bin PRIMARY KEY,
    issue_id CHAR(64) CHARACTER SET ascii COLLATE ascii_bin NOT NULL,
    candidate_id VARCHAR(128) NOT NULL,
    headline TEXT NOT NULL,
    headline_source JSON NOT NULL,
    pages JSON NOT NULL,
    UNIQUE KEY issue_candidate (issue_id, candidate_id),
    FOREIGN KEY (issue_id) REFERENCES newspaper_issues(issue_id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS newspaper_chunks (
    chunk_id CHAR(64) CHARACTER SET ascii COLLATE ascii_bin PRIMARY KEY,
    article_id CHAR(64) CHARACTER SET ascii COLLATE ascii_bin NOT NULL,
    chunk_number INT UNSIGNED NOT NULL,
    subheading MEDIUMTEXT,
    chunk_text MEDIUMTEXT NOT NULL,
    pages JSON NOT NULL,
    source_regions JSON NOT NULL,
    UNIQUE KEY article_chunk (article_id, chunk_number),
    FOREIGN KEY (article_id) REFERENCES newspaper_articles(article_id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS newspaper_assets (
    article_id CHAR(64) CHARACTER SET ascii COLLATE ascii_bin NOT NULL,
    region_id VARCHAR(128) NOT NULL,
    photo_path TEXT NOT NULL,
    photo_source JSON NOT NULL,
    caption JSON,
    PRIMARY KEY (article_id, region_id),
    FOREIGN KEY (article_id) REFERENCES newspaper_articles(article_id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS newspaper_review (
    issue_id CHAR(64) CHARACTER SET ascii COLLATE ascii_bin NOT NULL,
    item_number INT UNSIGNED NOT NULL,
    item_type VARCHAR(24) NOT NULL,
    reason VARCHAR(128) NOT NULL,
    evidence JSON NOT NULL,
    PRIMARY KEY (issue_id, item_number),
    FOREIGN KEY (issue_id) REFERENCES newspaper_issues(issue_id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;
