#!/usr/bin/env bash
# Build the Lambda deployment ZIP (scanner + submitter).
# Run this before `cdk synth` or `cdk deploy`.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"
OUT_ZIP="$SCRIPT_DIR/lambda.zip"
BUILD_DIR="$(mktemp -d)"
trap "rm -rf '$BUILD_DIR'" EXIT

echo "[build_lambda] installing Python deps into $BUILD_DIR …"
pip3 install --no-cache-dir httpx pyyaml 'pyjwt[crypto]' \
    --platform manylinux2014_x86_64 --only-binary=:all: \
    --implementation cp --python-version 3.12 \
    -t "$BUILD_DIR" -q

echo "[build_lambda] copying bot/ and config/ …"
cp -r "$REPO_ROOT/bot"    "$BUILD_DIR/"
cp -r "$REPO_ROOT/config" "$BUILD_DIR/"

echo "[build_lambda] zipping …"
cd "$BUILD_DIR"
zip -r "$OUT_ZIP" . -x "**/__pycache__/*" -x "**/*.pyc" -x "**/*.dist-info/*" >/dev/null

echo "[build_lambda] done → $OUT_ZIP ($(du -sh "$OUT_ZIP" | cut -f1))"
