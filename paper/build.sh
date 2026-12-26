#!/usr/bin/env bash
# Build the paper PDF (needs pandoc and xelatex). Run from the repository root.
set -e
cd "$(dirname "$0")"
python3 check_sentences.py paper.md
pandoc paper.md --citeproc --bibliography=../references.bib --number-sections \
  -V geometry:margin=2.4cm -V fontsize=10pt -V mainfont="Liberation Serif" \
  -V colorlinks=true -H header.tex --pdf-engine=xelatex -o QRD_paper.pdf
