#!/usr/bin/env bash
# BLUR=1 ./build.sh -> report_blur.* with blurred photos (media/); default -> report.* with media_nb/ (unblurred, never publish).
# Build report.docx and report.pdf from report.md (run from this directory).
# Needs: pandoc, tectonic. Charts/photos: python make_figs.py (matplotlib, pillow).
set -e
python3 lists.py
OUT=report; [ "${BLUR:-0}" = 1 ] && OUT=report_blur
pandoc report_build.md -o $OUT.docx --reference-doc=reference.docx --resource-path=.
pandoc report_build.md -o $OUT.pdf --lua-filter=tex.lua --pdf-engine=tectonic --resource-path=. \
  -V geometry:margin=2.5cm -V fontsize=11pt -V mainfont="Times New Roman" -V pagestyle=plain -H hdr.tex
