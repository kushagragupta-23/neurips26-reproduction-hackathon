#!/usr/bin/env bash
set -euo pipefail
# PACS is converted at runtime by the Modal runner; images are not redistributed.
hf download flwrlabs/pacs --repo-type dataset --revision 394113073258ead631f617d2e13bb377c0715c4b
