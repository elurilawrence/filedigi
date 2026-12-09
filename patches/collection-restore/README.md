# Restore previous newspaper collector

This is a **rollback**, not another experimental recovery patch. The six
collector files are the exact pre-20-publisher snapshot, verified against the
20-publisher install manifest. It returns the default 15 original publishers,
original login/session reuse, main/district discovery and acquisition paths.
The five added publisher integrations are paused until separately verified.
Live success depends on present-day content availability and publisher access.

The installer accepts only known Collection20 / Recovery V2 / V3 / V4 file
hashes. It archives the current collector and experimental-only tests/modules
under /home/amvt/Agent/patches/collection-restore-backups/ before replacing
anything. Unknown edits stop the whole restore. Existing PDFs, browser sessions,
extraction, OCR, MySQL, RAG, UI, and venvs are not changed.

## Install

Stop any running collection job normally (Ctrl+C in its own terminal).
Place this ZIP in /home/amvt/Agent.

    cd /home/amvt/Agent
    mkdir -p patches/collection-restore
    unzip -n Project_SUPER_Restore_Previous_Collector.zip -d patches/collection-restore
    python3 patches/collection-restore/restore_collection.py --target "$PWD" &&
    python3 patches/collection-restore/restore_collection.py --target "$PWD" --apply

If a file differs, stop and send the reported filename; do not force overwrite.

## Normal daily collection

    ./.venv/bin/python agent.py

Default date is today's date in IST. No --kind or --edition or --limit filter
means all publisher-discovered main and district editions, subject to
availability/access. Existing published forms and authorized browser-session
reuse remain. Enter login credentials only in trusted local prompts. For
Eenadu the existing headless terminal login is retained. Other original login
flows may require a graphical session if a verified console form is unavailable,
or to complete OTP/CAPTCHA/consent. Do not place passwords in commands or logs.

    ./.venv/bin/python agent.py --login eenadu
    ./.venv/bin/python agent.py --publisher eenadu

The first command is optional and login-only; the second collects today's
Eenadu editions. Normal combined run automatically offers sign-in on a detected
recoverable login gate.

## Validate

    ./.venv/bin/python -m unittest discover -s tests -v
    find downloads -type f -name 'report-*.json' | sort | tail -1

58 applicable offline regression tests passed after rollback; all extractor
files unchanged (excluding Python bytecode caches). Dry run, application,
idempotence, unknown-edit rejection and undo were tested. Real publisher
downloads and active server sessions cannot be tested from the build workspace.

## Undo (only if needed)

Use the exact backup path printed by the installer, inside
patches/collection-restore-backups/before-restore-... .

    python3 patches/collection-restore/restore_collection.py --target "$PWD" --undo /exact/backup/path
    python3 patches/collection-restore/restore_collection.py --target "$PWD" --undo /exact/backup/path --apply

No second collector should run at the same time.
