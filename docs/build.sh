#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
mkdir -p build

echo "1/2 Compiling AsciiDoc -> HTML..."
npx --yes @asciidoctor/cli -a data-uri -D build architecture.adoc

echo "2/2 Compiling HTML -> PDF..."
CHROME=$(find "$HOME/Library/Caches/ms-playwright" -type f \( -name "chrome-headless-shell" -o -name "Google Chrome for Testing" \) | head -n 1)
if [ -z "${CHROME}" ]; then
  echo "Error: Chromium headless binary not found in ~/Library/Caches/ms-playwright" >&2
  exit 1
fi

HTML_ABS="$(pwd)/build/architecture.html"
"$CHROME" --headless --disable-gpu --no-sandbox \
  --print-to-pdf="build/architecture.pdf" \
  --no-pdf-header-footer \
  "file://${HTML_ABS// /%20}"

echo "Done:"
ls -lh build/architecture.html build/architecture.pdf
