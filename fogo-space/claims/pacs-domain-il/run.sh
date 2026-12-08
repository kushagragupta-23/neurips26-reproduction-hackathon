#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/src"
modal run modal_parallel.py --mode full-with-adam
