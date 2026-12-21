#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
mkdir -p build

echo "1/2 Compiling AsciiDoc -> HTML..."
npx --yes @asciidoctor/cli -a data-uri -D build architecture.adoc

echo "2/2 Compiling HTML -> PDF..."
CHROME=""
for search_dir in "$HOME/Library/Caches/ms-playwright" "$HOME/.cache/ms-playwright"; do
  if [ -d "$search_dir" ]; then
    CHROME=$(find "$search_dir" -type f \( -name "chrome-headless-shell" -o -name "Google Chrome for Testing" \) 2>/dev/null | head -n 1 || true)
    [ -n "${CHROME}" ] && break
  fi
done
if [ -z "${CHROME}" ] && [ -x "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" ]; then
  CHROME="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
fi
if [ -z "${CHROME}" ]; then
  CHROME=$(command -v google-chrome || command -v chromium || command -v chromium-browser || true)
fi
if [ -z "${CHROME}" ]; then
  echo "Error: No Chromium/Chrome binary found (checked Playwright cache, /Applications/Google Chrome.app, and PATH)" >&2
  exit 1
fi

HTML_ABS="$(pwd)/build/architecture.html"
PDF_LOG="$(mktemp)"
trap 'rm -f "$PDF_LOG"' EXIT

if ! "$CHROME" --headless --disable-gpu --no-sandbox \
  --print-to-pdf="build/architecture.pdf" \
  --no-pdf-header-footer \
  "file://${HTML_ABS// /%20}" 2>"$PDF_LOG"; then
  cat "$PDF_LOG" >&2
  exit 1
fi

# Chromium on headless macOS logs harmless CVDisplayLink (-6670) messages even on success
grep -v 'CVDisplayLinkCreateWithCGDisplay failed' "$PDF_LOG" >&2 || true

if [ ! -s "build/architecture.pdf" ]; then
  echo "Error: build/architecture.pdf was not generated" >&2
  exit 1
fi

echo "Done:"
ls -lh build/architecture.html build/architecture.pdf
