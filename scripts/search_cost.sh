#!/bin/sh
set -e
out="${1:?usage: sh scripts/search_cost.sh runs/<timestamp> [--estimate]}"
estimate=${2:-}

for method in darts pdarts advrush robnet nadar; do
  if [ "$estimate" = --estimate ]; then
    uv run gear-nas search-cost "$method" "$out/${method}_search_cost.json" --estimate
  else
    uv run gear-nas search-cost "$method" "$out/${method}_search_cost.json"
  fi
done
