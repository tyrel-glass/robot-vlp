# Sensors-117101-2026 | Round 2 working manuscript

The current methods and numerical checks are documented in [the follow-up workflow](../README.md).
The assessment and audit notes in this directory describe earlier drafts.
Edit [the paper](source/main.tex), [reply](response/response_to_reviewers.md),
[letter](response/cover_letter.md) or [supplement](supplement/supplement.tex).
Leave the archived comparison base in reviewed unchanged. The packaged
documents omit internal draft labels. Author review and approval are still required.

Run from this folder with the local TeX Live, latexmk, latexpand, latexdiff, Pandoc, Poppler and Python with PyMuPDF. The supplement uses the installed robot-vlp Python environment for pandas, NumPy and nbformat. The scripts set local temporary and cache directories. The complete build also tests the two ZIPs.

~~~sh
bash scripts/build_submission_manuscripts.sh
~~~

The manuscript and supplement builders use latexmk's local incremental cache. The source test always unpacks into a new directory. The comparison uses the recorded submission files and requires no Git changes. An optional read-only check of the earlier experiment inventories requires the original sibling layout.

~~~sh
source scripts/env.sh
python -c 'import sys; sys.path.insert(0,"scripts"); import verify_draft; verify_draft.inventories()'
~~~

Build logs, line numbers and diffs are under build. The marked rendering is generated from the clean PDF. Page counts, key citation and table numbers, line locations and graphic outlines are tied to this draft. Check those after editorial changes. The build does not publish anything.
