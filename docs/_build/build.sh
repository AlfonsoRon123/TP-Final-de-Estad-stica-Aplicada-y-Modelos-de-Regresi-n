#!/usr/bin/env bash
# Regenera docs/Resumen_TP.pdf a partir de docs/Resumen_TP.md (necesita pandoc, node y playwright)
set -e
D="$(cd "$(dirname "$0")" && pwd)"
pandoc "$D/../Resumen_TP.md" -s --mathml --toc --toc-depth=1 --css "$D/style.css" --embed-resources -o "$D/resumen.html"
node "$D/render.js" "$D/resumen.html" "$D/../Resumen_TP.pdf"
rm "$D/resumen.html"
