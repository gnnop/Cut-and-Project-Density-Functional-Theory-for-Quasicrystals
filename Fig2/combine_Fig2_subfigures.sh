#!/bin/bash
# Combine Fig2{a,b}.pdf and Fig2_colorbar.pdf into Fig2.pdf
# (Fig2c.pdf and Fig2d.pdf are not part of the combined figure)
# Requires xelatex (TeX Live / MacTeX) and the macOS system font Helvetica Neue (as used in the Keynote original).

set -euo pipefail
cd "$(dirname "$0")"

OUT=Fig2.pdf
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

# panels are the full 10x10in matplotlib figures, the colorbar is already cropped (no pdfcrop)
cp Fig2a.pdf "$TMP/a.pdf"
cp Fig2b.pdf "$TMP/b.pdf"
cp Fig2_colorbar.pdf "$TMP/cb.pdf"

# combined figure template
# Page 629x405 pt; \put coordinates are (x, y) of lower-left corner (text: baseline), y from page bottom.
# Colorbar: limits "−61.3"/"−12.3" 4bp beside the bar frame (left one right-aligned) and label "V (eV)" centred below the bar, all at 20pt like (a)/(b);
# everything is 28bp higher than in the min/max version to make room for the label.
cat > "$TMP/fig.tex" <<'TEX'
\documentclass{article}
\usepackage[paperwidth=629bp,paperheight=405bp,margin=0bp]{geometry}
\usepackage{graphicx,fontspec,eso-pic}
\setmainfont{Helvetica Neue}
\pagestyle{empty}
\setlength{\unitlength}{1bp}
\newcommand{\lab}[1]{{\fontsize{LABSIZEbp}{LABSIZEbp}\selectfont #1}}
\begin{document}
\AddToShipoutPictureBG*{\AtPageLowerLeft{\setlength{\unitlength}{1bp}\begin{picture}(0,0)
  \put(10.60744,68.6852){\includegraphics[width=PANELbp,height=PANELbp]{a.pdf}}
  \put(314.5073,68.6852){\includegraphics[width=PANELbp,height=PANELbp]{b.pdf}}
  \put(162.5574,38.7757){\includegraphics[width=PANELbp,height=19.36591bp]{cb.pdf}}
  \put(LABAX,LABY){\lab{(a)}}
  \put(LABBX,LABY){\lab{(b)}}
  \put(159.8002,41.2657){\makebox(0,0)[br]{\lab{−61.3}}}
  \put(469.5251,41.2657){\lab{−12.3}}
  \put(314.6627,15.7){\makebox(0,0)[b]{\lab{\textit{V} (eV)}}}
\end{picture}}}
\mbox{}
\end{document}
TEX

sed -i.bak -e 's/LABSIZE/20/g' -e 's/PANEL/303.8998/g' -e 's/LABAX/13.60744/g' -e 's/LABBX/317.5073/g' -e 's/LABY/379.845/g' "$TMP/fig.tex"

(cd "$TMP" && xelatex -interaction=batchmode fig.tex >/dev/null)
cp "$TMP/fig.pdf" "$OUT"
echo "Wrote $OUT"
