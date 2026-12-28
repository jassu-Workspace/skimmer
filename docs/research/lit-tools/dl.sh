#!/usr/bin/env bash
# Usage: dl.sh MANIFEST DEST. Downloads arXiv PDFs, checks the %PDF header, logs results.
set -u
dest="$2"; ok=0; bad=0
while IFS=$'\t' read -r id cat file; do
  mkdir -p "$dest/$cat"; out="$dest/$cat/$file"
  if [ -s "$out" ] && head -c4 "$out" | grep -q '%PDF'; then ok=$((ok+1)); continue; fi
  curl -sSL --fail --max-time 120 -A "research-lit-review/1.0" -o "$out.part" "https://export.arxiv.org/pdf/$id" \
    && head -c4 "$out.part" | grep -q '%PDF' && mv "$out.part" "$out" && ok=$((ok+1)) && echo "OK $id" \
    || { rm -f "$out.part"; bad=$((bad+1)); echo "FAIL $id"; }
  sleep 3
done < "$1"
echo "DONE ok=$ok fail=$bad"
