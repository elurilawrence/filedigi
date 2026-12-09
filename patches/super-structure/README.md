# Structure-based extraction trial

This patch adds an opt-in layout mode to the existing PDF mapper. A mapping created with this mode carries its choice through article assembly. It targets saved Agent 1 reports and PDFs. It does not replace website acquisition or the separate V16 reconstruction workflow.

## Install on the Phase 1 tree

Upload the ZIP to /home/amvt/Agent and extract the bundle outside the project.

```bash
unzip /home/amvt/Agent/Project_SUPER_Structure_Extraction_Trial.zip -d /home/amvt/super-structure
cd /home/amvt/super-structure
python3 apply_structure.py --target /home/amvt/Agent
python3 apply_structure.py --target /home/amvt/Agent --apply
cd /home/amvt/Agent
python3 -m unittest discover -s tests -p 'test_structure_extraction.py' -v
```

The installer verifies the three Phase 1 source files and the new test file before applying changes. On a mismatch it prints the exact affected paths and exits. On apply it prints the backup path. The default mapper command and cached settings continue to use the legacy route. Select the trial explicitly with `extract.py --layout-mode structure`; the extraction report reader uses the mode recorded in the mapping.

## Compare saved editions

Use the working extractor Python environment, the installed Heron model and saved issue PDFs. Choose an Agent report that actually lists completed editions (its JSON has an editions array and issue date). Run the comparison for more than one publisher and layout. Each run processes the same PDF pages in both modes using the normal mapping and assembly commands without a database import.

```bash
cd /home/amvt/Agent
read -r -p "Full path of a saved Agent report JSON: " report
python3 /home/amvt/super-structure/compare_editions.py --target /home/amvt/Agent --report "$report" --max-pages 2
```

The command creates a new folder in article-extractor/validation and prints the path to comparison.json. Use --start-page to select an inside page. Use --model for an installed Heron model at another path.

Open both overlays and compare the corresponding extraction.json to the PDF. For each printed story on the tested pages, check whether the correct headline, body and reading order are present. Check for paragraphs from other stories, missing paragraphs, and captions attached to a different photo. Inspect held regions and unresolved continuations separately. An increase in the number of accepted articles can include incorrectly split stories. A decrease can include correctly held mixed regions. Report per-publisher results against reviewed pages before switching an existing production job.

## How the trial differs

The mapper uses the shared headline, column and body geometry for all publishers. It uses detector roles near page edges for running headers and footers, records word-derived OCR line boxes when available, holds body boxes spanning competing columns, and requires a unique match in both directions for photo captions. It retains the PDF hash, issue identity, raw mapped region text, and page coordinates. Publisher metadata still identifies editions and stored articles. The current trial reuses the existing native-text and OCR language policies. Coverage on actual Telugu issues requires testing on the server.
