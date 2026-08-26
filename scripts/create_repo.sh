#!/usr/bin/env bash
# Create the GitHub repo and push this project to it.
# Requires the GitHub CLI: https://cli.github.com  (gh auth login)
set -euo pipefail

REPO_NAME="${1:-quant-alpha-lab}"
VISIBILITY="${2:---private}"

echo "Creating ${REPO_NAME} (${VISIBILITY#--})..."
git init -b main 2>/dev/null || true
git add -A
git diff --cached --quiet || git commit -m "Initial commit: quantlab trading algorithm lab"

gh repo create "${REPO_NAME}" "${VISIBILITY}" --source=. --remote=origin --push

echo
echo "Done -> $(gh repo view "${REPO_NAME}" --json url -q .url)"
