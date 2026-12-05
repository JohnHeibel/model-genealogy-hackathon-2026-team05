#!/bin/bash
set -eu
cd "$(dirname "$0")"
python3 combine.py "$1"
export $(grep -o 'TEAM_API_KEY=[^ ]*' ~/.bashrc)
curl -fsS --max-time 40 -X POST 'https://llmgenealogy.com/v1/submissions?dry_run=true' -H "Authorization: Bearer $TEAM_API_KEY" -H 'Content-Type: application/json' --data-binary @"$1.json" > "$1-score.json"
cat "$1-score.json" | tee -a log.txt
