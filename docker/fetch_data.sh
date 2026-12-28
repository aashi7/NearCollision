#!/usr/bin/env bash
# Download the authors' released weights and test sets (about 2.2 GB) from their
# public Google Drive folders (links in the upstream README).
# Usage: docker/fetch_data.sh <data-dir>
set -euo pipefail
DEST="${1:?usage: fetch_data.sh <data-dir>}"
mkdir -p "$DEST"
fetch() {
  local name="$1" id="$2"
  if [ -s "$DEST/$name" ]; then echo "have $name"; return; fi
  curl -fL --retry 3 -C - --max-time 7200 -sS -o "$DEST/$name.part" \
    "https://drive.usercontent.google.com/download?id=${id}&export=download&confirm=t"
  # Drive answers quota or login problems with an HTML page and status 200
  if head -c 200 "$DEST/$name.part" | grep -qaiE '<!doctype html|<html'; then
    echo "Google Drive returned a web page instead of $name; download it by browser" >&2
    rm -f "$DEST/$name.part"
    exit 1
  fi
  mv "$DEST/$name.part" "$DEST/$name"
}
fetch 6Image6s_027 150hQ2oSEJkPsWpjpCW-XqNiEFlcVkwfL
fetch SingleImage6s_047 1hd4nWrWz90rwf24H3rrPRLQmwp7-0szR
fetch vgg_on_voc800 1KmaIY1DU4h2XnsJkkckv0GWdFY7oOytO
fetch 6ImageTest.h5 10uIEuqmaYnjtt3wGCTm7tmbdBmhQBigm
fetch SingleImageTest.h5 1m9CLKFqjO3Tgw03uEJ_odptvo4upM5eQ
ls -l "$DEST"
