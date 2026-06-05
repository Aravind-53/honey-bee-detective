#!/bin/bash
# push_to_github.sh
# Run this script ONCE on your own computer to push the project to GitHub.
# Usage: bash push_to_github.sh

set -e

REPO_URL="https://github.com/Aravind-53/honey-bee-detective.git"

echo "==> Adding remote origin..."
git remote add origin "$REPO_URL" 2>/dev/null || git remote set-url origin "$REPO_URL"

echo "==> Renaming branch to main..."
git branch -M main

echo "==> Pushing to GitHub..."
git push -u origin main

echo ""
echo "✅  Done! View your repo at:"
echo "    https://github.com/Aravind-53/honey-bee-detective"
