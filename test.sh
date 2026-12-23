#!/usr/bin/env bash
# Runs the reproduction of the paper's zero-shot results and builds the table. Options (environment variables): see reproduction/scripts/run_reproduction.sh
set -e
bash reproduction/scripts/run_reproduction.sh
${PY:-python} reproduction/scripts/parse_results.py
