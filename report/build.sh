#!/usr/bin/env bash
# Build the Chinese report PDF from LaTeX (report.tex) with Tectonic (self-contained
# XeLaTeX; auto-fetches ctex/fandol/booktabs). Overleaf also compiles report.tex
# directly (XeLaTeX). Output: report/ZhuKeyu.pdf.
set -e
cd "$(dirname "$0")"
TEC="${TECTONIC:-tectonic}"
command -v "$TEC" >/dev/null || TEC=/home/keyu/miniconda3/envs/vita/bin/tectonic
"$TEC" -o . report.tex
cp report.pdf ZhuKeyu.pdf
echo "wrote report/ZhuKeyu.pdf"
