#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
echo "NILO workspace static validation"
missing=0
while IFS= read -r line; do
  file="${line%%:*}"
  rel="${line#*:}"
  rel="${rel#*\"}"
  rel="${rel%%\"*}"
  dir="$(dirname "$file")"
  if [[ "$rel" == *.rs && ! -f "$dir/$rel" ]]; then
    echo "missing include: $file -> $rel"
    missing=$((missing+1))
  fi
done < <(grep -R "include!(.*[.]rs" -n crates apps 2>/dev/null || true)
py_pat="py""thon3\|#!/usr/bin/env py""thon\|[.]py"
old_a="v1""module"
old_b="Module""91"
old_c="Module""92"
if grep -R "$py_pat" -n crates apps scripts README_V1.md docs/*.md docs/*.json 2>/dev/null; then
  echo "legacy Python reference found in active tree"
  exit 2
fi
if grep -R "$old_a\|$old_b\|$old_c" -n crates apps scripts README_V1.md docs/*.md docs/*.json 2>/dev/null; then
  echo "legacy version name found in active tree"
  exit 3
fi
if grep -R "panic!\|unimplemented!\|todo!" -n crates apps 2>/dev/null; then
  echo "panic/todo marker found in active source"
  exit 4
fi
if [[ "$missing" -ne 0 ]]; then exit 5; fi
echo "static validation passed"
