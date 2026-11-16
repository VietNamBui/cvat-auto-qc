#!/usr/bin/env bash
# Install / remove the Auto QC badge overlay in a CVAT docker-compose deployment.
#   bash install.sh [CVAT_DIR]            install (default CVAT_DIR=/home/buivi/cvat-day2)
#   bash install.sh [CVAT_DIR] --remove   uninstall
# Only the cvat_ui container is recreated (about 10 s of UI downtime).
set -euo pipefail

CVAT_DIR="${1:-/home/buivi/cvat-day2}"
ACTION="${2:-install}"
SRC="$(cd "$(dirname "$0")" && pwd)"
OVERRIDE="$CVAT_DIR/docker-compose.override.yml"

[ -f "$CVAT_DIR/docker-compose.yml" ] || { echo "Không thấy $CVAT_DIR/docker-compose.yml"; exit 1; }
cd "$CVAT_DIR"

if [ "$ACTION" = "--remove" ]; then
    if [ -f "$OVERRIDE" ] && grep -q "Auto QC overlay" "$OVERRIDE"; then rm "$OVERRIDE"; fi
    rm -rf "$CVAT_DIR/qc-overlay"
    docker compose up -d cvat_ui
    echo "Đã gỡ overlay Auto QC."
    exit 0
fi

if [ -f "$OVERRIDE" ] && ! grep -q "Auto QC overlay" "$OVERRIDE"; then
    echo "$OVERRIDE đã tồn tại (không phải của Auto QC). Hãy gộp tay nội dung của:"
    echo "  $SRC/docker-compose.override.yml"
    exit 1
fi

mkdir -p "$CVAT_DIR/qc-overlay"
cp "$SRC/qc-inject.conf" "$CVAT_DIR/qc-overlay/qc-inject.conf"
cp "$SRC/docker-compose.override.yml" "$OVERRIDE"
docker compose up -d cvat_ui
echo "Đã cài overlay Auto QC. Kiểm tra: curl -s http://localhost:8080/ | grep qc-status.js"
