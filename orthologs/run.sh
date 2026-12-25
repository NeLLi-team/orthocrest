#!/usr/bin/env bash
set -euo pipefail
TOOL_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [ "$#" -lt 3 ]; then
  echo "Usage: $0 <proteomes.tar> <out.tsv> <threads>" >&2
  exit 2
fi
exec "$TOOL_DIR/bin/orthocrest" "$1" "$2" "$3"
