#!/bin/bash
cd "$(dirname "$0")/.." || exit 1
mkdir -p results/logs
VPS="$1"

if [ -n "$VPS" ]; then
  (
    while true; do
      ssh -N -o BatchMode=yes -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 \
        -o ServerAliveCountMax=3 -R 127.0.0.1:7860:127.0.0.1:7860 "$VPS" >>results/logs/tunnel.log 2>&1
      echo "$(date) tunnel exited, retrying" >>results/logs/tunnel.log
      sleep 10
    done
  ) &
fi

while true; do
  caffeinate -i -s ./.venv/bin/python -u -m demo.app >>results/logs/demo.log 2>&1
  echo "$(date) demo exited with $?, restarting" >>results/logs/demo.log
  sleep 5
done
