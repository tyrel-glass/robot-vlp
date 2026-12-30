#!/usr/bin/env bash
# Adapted from the reviewed submission. No git archive, commits or portal actions.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
python scripts/build_submission_worktree.py
bash scripts/build_supplement.sh
bash scripts/build_reviewer_response.sh
python scripts/test_bundle.py
python scripts/pack_supplement.py
python scripts/verify_draft.py
