#!/usr/bin/env bash
set -euo pipefail
# Exact pinned public inputs. Modal runner caches these at runtime.
hf download tanganke/stanford_cars --repo-type dataset --revision 9abf6cf7d6dfa7b95152a0d6e791ea9435b47a40
hf download google/vit-base-patch16-224-in21k --revision b4569560a39a0f1af58e3ddaf17facf20ab919b0
