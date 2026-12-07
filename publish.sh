#!/bin/bash
# Usage: ./publish.sh "what changed"      (add -y as the second argument to skip the confirmation)
set -euo pipefail
cd "$(dirname "$0")"
git add -A
if git diff --cached --quiet; then echo "nothing new to commit"; else
  git status --short
  echo "$(git diff --cached --name-only | wc -l) file(s) staged."
  if [ "${2:-}" != "-y" ]; then read -r -p "Commit and push these? [y/N] " a; [ "$a" = "y" ] || { git reset -q; echo "cancelled"; exit 1; }; fi
  git commit -q -m "${1:-Update}"
fi
git push -u origin main
