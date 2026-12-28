#!/bin/bash
# Combine Fib14a_Fig1{a,b,c}.pdf into Fib14a_Fig1.pdf
# Requires pdfcrop and pdflatex (TeX Live / MacTeX).

set -euo pipefail
cd "$(dirname "$0")"

OUT=Fig1.pdf
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

for p in a b c; do
  pdfcrop --margins 0 "Fig1$p.pdf" "$TMP/$p.pdf" >/dev/null
done

# combined figure template
# Page 928x440 pt; \put coordinates are (x, y) of lower-left corner, y from page bottom.
cat > "$TMP/fig.tex" <<'TEX'
\documentclass{article}
\usepackage[paperwidth=928bp,paperheight=440bp,margin=0bp]{geometry}
\usepackage{graphicx,helvet,eso-pic}
\renewcommand{\familydefault}{\sfdefault}
\pagestyle{empty}
\setlength{\unitlength}{1bp}
\newcommand{\lab}[1]{{\fontsize{LABSIZEbp}{LABSIZEbp}\selectfont (#1)}}
\begin{document}
\AddToShipoutPictureBG*{\AtPageLowerLeft{\begin{picture}(0,0)
  % (a): cropped 700x53pt (incl. inversion/branch annotations); scale 871/700 x 41.5/34
  %      as for the original 700x34pt panel, atom chain unchanged at the old position
  \put(33,368.68){\includegraphics[width=871bp,height=64.69bp]{a.pdf}}
  \put(46,10.5){\includegraphics[width=519bp,height=324bp]{b.pdf}}
  \put(585,10.5){\includegraphics[width=333bp,height=337.5bp]{c.pdf}}
  \put(LABAX,LABAY){\lab{a}}
  \put(LABAX,LABBY){\lab{b}}
  \put(LABCX,LABBY){\lab{c}}
\end{picture}}}
\mbox{}
\end{document}
TEX

sed -i.bak -e 's/LABSIZE/17.3/g' -e 's/LABAX/11/g' -e 's/LABCX/590.3/g' -e 's/LABAY/419.3/g' -e 's/LABBY/319.4/g' "$TMP/fig.tex"

(cd "$TMP" && pdflatex -interaction=batchmode fig.tex >/dev/null)
cp "$TMP/fig.pdf" "$OUT"
echo "Wrote $OUT"
