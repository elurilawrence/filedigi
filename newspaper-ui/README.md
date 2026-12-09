# SUPER — Newspaper Intelligence UI

A responsive browser interface for the installed Project SUPER newspaper RAG (rag-v3.2). It uses the existing Python RAG modules, local Ollama models and existing SQLite search index. All queries are read-only. The package adds a separate `newspaper-ui` folder to Agent.

## Install and run

Upload `Project_SUPER_Newspaper_UI.zip` to `/home/amvt/Agent/` with WinSCP, then:

```bash
cd /home/amvt/Agent
unzip Project_SUPER_Newspaper_UI.zip
PY=/home/amvt/Agent/article-extractor/.venv/bin/python
"$PY" newspaper-ui/server.py
```

No npm, extra Python packages or database migration are needed for the UI itself. Use whichever pre-existing Python interpreter successfully runs your current `news_rag.py ask` command. If your search environment is Agent's root virtualenv, use `/home/amvt/Agent/.venv/bin/python` instead.

Ollama must already be running for model-generated answers. The interface reads the existing index at `/home/amvt/Agent/article-extractor/var/newspaper-rag/index.sqlite3`. If yours differs, pass `--index /absolute/path/to/index.sqlite3`. Use `--model` to choose an installed answer model. Use `--port 8766` if 8765 is occupied.

The terminal prints the local UI URL. On the server's own browser, open `http://127.0.0.1:8765`.

## Open from your Windows PC

Open a new PowerShell window on the PC and create an SSH port forward using the same server address you use in WinSCP. Replace SERVER_IP with that address.

```powershell
ssh -N -L 8765:127.0.0.1:8765 amvt@SERVER_IP
```

Keep the SSH window and the server running. Open `http://127.0.0.1:8765` in your PC browser.

The interface binds to 127.0.0.1 and expects a localhost browser host. The SSH tunnel provides private authenticated access. For a shared web deployment, put an authenticated TLS reverse proxy in front and configure its upstream Host and Origin handling appropriately. The bundled server is intended for personal/internal use through the SSH tunnel.

## Using the UI

- Enter a question, or select one of the suggestions and submit it.
- Auto search uses the same adaptive RAG router as the CLI. Use Q&A for a specific factual question and Location or Edition for broader archive results.
- Select English, Telugu or Roman Telugu. Change response detail or filter by indexed publisher, edition, type and date range from Filters. The Archive button lists actual indexed editions and dates.
- Click numbered source references to expand the quoted newspaper evidence. Source information includes PDF page numbers where stored. The website link opens the existing source URL, which may be a publisher home page.
- Broad archive results are paginated. Use Next and Previous; choose Original article text to inspect stored OCR text. Pagination uses the original retrieved result in memory and expires after one hour of inactivity, a server restart, or eviction when new searches fill the cache.
- Conversation history and appearance are saved locally in the browser. Clear history removes saved conversations on that browser. Individual questions are independent, matching the existing command-line search behavior. A question does not automatically receive prior chat turns as model context.
- The interface displays processing time. One request is processed at a time to avoid concurrent model overload. Existing RAG model loading and answer generation times apply.

## Local verification

The backend was tested against an actual temporary SQLite RAG index containing synthetic documents: metadata, full-archive retrieval, pagination, publisher/edition/date filtering, and invalid-date handling. The browser JavaScript passed syntax validation. The available execution environment lacked a Chromium binary, so browser rendering and real server Ollama inference could not be tested here. No sample articles or synthetic answers are included in the deployed interface.
