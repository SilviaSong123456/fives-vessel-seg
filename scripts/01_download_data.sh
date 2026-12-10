#!/usr/bin/env bash
# Download FIVES from Figshare (doi:10.6084/m9.figshare.19688169.v1), verify MD5, extract.
#   ARCHIVE_DIR : where the 1.76 GB .rar is kept (put it on Google Drive to download only once)
#   FIVES_RAW   : extraction target (local disk is much faster than Drive)
set -euo pipefail
cd "$(dirname "$0")/.."
ARCHIVE_DIR="${ARCHIVE_DIR:-data/archive}"
FIVES_RAW="${FIVES_RAW:-data/raw}"
URL="https://ndownloader.figshare.com/files/34969398"
MD5="789c80dd5376a82063e27fa49192bac9"   # from the Figshare API (api.figshare.com/v2/articles/19688169)
ARCHIVE="$ARCHIVE_DIR/FIVES.rar"
mkdir -p "$ARCHIVE_DIR" "$FIVES_RAW"

check() { [ -f "$ARCHIVE" ] && [ "$(md5sum "$ARCHIVE" | cut -d' ' -f1)" = "$MD5" ]; }
if check; then
  echo "Archive present and MD5 OK: $ARCHIVE"
else
  echo "Downloading FIVES (~1.76 GB) ..."
  wget -c --tries=5 -O "$ARCHIVE" "$URL"
  check || { echo "MD5 mismatch - delete $ARCHIVE and retry"; exit 1; }
fi

if [ -n "$(find "$FIVES_RAW" -iname '*.png' -print -quit)" ]; then
  echo "Already extracted in $FIVES_RAW"; exit 0
fi
if ! command -v unrar >/dev/null && ! command -v 7z >/dev/null; then
  (apt-get -qq update && apt-get -qq install -y unrar) || (apt-get -qq install -y p7zip-full p7zip-rar) || true
fi
if command -v unrar >/dev/null; then
  unrar x -o+ -idq "$ARCHIVE" "$FIVES_RAW/"
elif command -v 7z >/dev/null; then
  7z x -y -o"$FIVES_RAW" "$ARCHIVE" >/dev/null
else
  echo "Need 'unrar' or '7z' to extract the .rar archive"; exit 1
fi
echo "Extracted to $FIVES_RAW:"; find "$FIVES_RAW" -maxdepth 3 -type d | head -20
