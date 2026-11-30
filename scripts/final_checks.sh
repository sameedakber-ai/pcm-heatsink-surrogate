#!/usr/bin/env bash
# Release checks: wording rules, attribution in history, doc consistency.
set -u
cd "$(dirname "$0")/.."
status=0
echo "== wording (outside the README References entry)"
if git ls-files | grep -v -E '^(data/|scripts/final_checks.sh$)' | xargs grep -n -i -E '\bph\.?d\b|proposal|professor|supervisor' 2>/dev/null; then
  status=1
fi
if git ls-files | grep -v -E '^(data/|README.md$|docs/templates/README.md.j2$|scripts/final_checks.sh$)' \
  | xargs grep -n -E 'Amon|Ebbs-Picken|Romero|Da Silva' 2>/dev/null; then
  status=1
fi
echo "== em dashes"
if git ls-files | grep -v -E '^(data/|scripts/final_checks.sh$)' | xargs grep -n $'—' 2>/dev/null; then status=1; fi
echo "== attribution in history"
if git log --format='%an %ae%n%B' | grep -i -E 'claude|co-authored|generated with'; then status=1; fi
echo "== documents against results/summary.json"
uv run --frozen phs check-docs || status=1
exit $status
