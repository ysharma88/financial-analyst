#!/bin/bash
# Cloud Run entrypoint: restore the SQLite DBs from the bucket, keep them mirrored,
# run Streamlit, and take a final backup when Cloud Run sends SIGTERM.
set -e
cd /app

# portfolio/ (ibkr_snapshot.json, regime_state.json) lives on the bucket so the
# Mac's nightly job can push fresh broker snapshots. Plain JSON is safe on FUSE.
DATA=/mnt/data
if [ -d "$DATA" ]; then
    mkdir -p "$DATA/portfolio" "$DATA/cache"
    rm -rf /app/portfolio
    ln -s "$DATA/portfolio" /app/portfolio
fi

python deploy/db_sync.py restore

python deploy/db_sync.py loop &
SYNC_PID=$!

streamlit run app.py \
    --server.port="${PORT:-8080}" \
    --server.address=0.0.0.0 \
    --server.headless=true \
    --browser.gatherUsageStats=false &
APP_PID=$!

trap 'kill -TERM $APP_PID $SYNC_PID 2>/dev/null; python deploy/db_sync.py backup; exit 0' TERM INT
wait $APP_PID
