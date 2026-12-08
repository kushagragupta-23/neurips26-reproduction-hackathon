#!/usr/bin/env bash
set -euo pipefail
MODE="${MODE:-smoke}"
cd "$(dirname "$0")"
modal run modal_run.py --mode "$MODE"
