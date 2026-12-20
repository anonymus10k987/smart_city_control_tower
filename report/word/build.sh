#!/usr/bin/env bash
# Word report -> PDF. Needs python (Pillow), node (docx) and LibreOffice.
set -e
cd "$(dirname "$0")/../.."
python report/word/stamp_screens.py   # the group's own editor screenshots (code_shots.py makes rendered ones)
python report/word/tex2blocks.py
node report/word/build_docx.js
zip -d report/Project_report_692e1f34.docx '*/' >/dev/null 2>&1 || true
soffice --headless --convert-to pdf --outdir report report/Project_report_692e1f34.docx >/dev/null
echo "report/Project_report_692e1f34.pdf"
