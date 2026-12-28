#!/usr/bin/env bash
# Wait for the GitHub Actions CI run of HEAD and exit with its result.
# Tests run in the cloud, never on the author's laptop (cloud-only rule).
set -euo pipefail
sha=$(git rev-parse HEAD)
id=""
for _ in $(seq 1 60); do
  id=$(gh run list --commit "$sha" --workflow ci.yml --json databaseId -q '.[0].databaseId' 2>/dev/null || true)
  [ -n "$id" ] && break
  sleep 5
done
[ -n "$id" ] || { echo "no CI run found for $sha"; exit 1; }
if gh run watch "$id" --exit-status --interval 15 > /dev/null 2>&1; then
  gh run view "$id" --log 2>/dev/null | grep -E '[0-9]+ (passed|failed)' | sed 's/.*Z //' | tail -2
  echo "CI PASS ($sha)"
else
  gh run view "$id" --log-failed 2>/dev/null | sed 's/.*Z //' | grep -vE '^\s*$' | tail -40
  echo "CI FAIL ($sha)"
  exit 1
fi
