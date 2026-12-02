#!/bin/sh
set -e
out="${1:?usage: sh scripts/table9_ablation.sh runs/<timestamp>}"

uv run gear-nas search "$out/wo_heterogeneous_search.json" --space homogeneous
uv run gear-nas search "$out/wo_pruning_search.json" --no-prune
uv run gear-nas search "$out/wo_proxy_search.json" --arch-update exact
uv run gear-nas search "$out/wo_weighting_search.json" --fixed-omega 0.5
uv run gear-nas search "$out/wo_correction_search.json" --correction-weight 0
uv run gear-nas search "$out/wo_radius_search.json" --no-adapt-eps

for r in 1 2 3; do
  uv run gear-nas train "architectures/gear_nas_darts_space.json" "$out/wo_heterogeneous_c10_r${r}.json" --checkpoint "$out/wo_heterogeneous_c10_r${r}.pt"
  uv run gear-nas evaluate "architectures/gear_nas_darts_space.json" "$out/wo_heterogeneous_c10_r${r}.pt" "$out/wo_heterogeneous_c10_r${r}_eval.json"
done
for r in 1 2 3; do
  uv run gear-nas train "architectures/gear_nas_wo_pruning.json" "$out/wo_pruning_c10_r${r}.json" --checkpoint "$out/wo_pruning_c10_r${r}.pt"
  uv run gear-nas evaluate "architectures/gear_nas_wo_pruning.json" "$out/wo_pruning_c10_r${r}.pt" "$out/wo_pruning_c10_r${r}_eval.json"
done
for r in 1 2 3; do
  uv run gear-nas train "architectures/gear_nas_wo_proxy_exact.json" "$out/wo_proxy_c10_r${r}.json" --checkpoint "$out/wo_proxy_c10_r${r}.pt"
  uv run gear-nas evaluate "architectures/gear_nas_wo_proxy_exact.json" "$out/wo_proxy_c10_r${r}.pt" "$out/wo_proxy_c10_r${r}_eval.json"
done
for r in 1 2 3; do
  uv run gear-nas train "architectures/gear_nas_wo_adaptive_weighting.json" "$out/wo_weighting_c10_r${r}.json" --checkpoint "$out/wo_weighting_c10_r${r}.pt"
  uv run gear-nas evaluate "architectures/gear_nas_wo_adaptive_weighting.json" "$out/wo_weighting_c10_r${r}.pt" "$out/wo_weighting_c10_r${r}_eval.json"
done
for r in 1 2 3; do
  uv run gear-nas train "architectures/gear_nas_wo_periodic_correction.json" "$out/wo_correction_c10_r${r}.json" --checkpoint "$out/wo_correction_c10_r${r}.pt"
  uv run gear-nas evaluate "architectures/gear_nas_wo_periodic_correction.json" "$out/wo_correction_c10_r${r}.pt" "$out/wo_correction_c10_r${r}_eval.json"
done
for r in 1 2 3; do
  uv run gear-nas train "architectures/gear_nas_wo_radius_adaptation.json" "$out/wo_radius_c10_r${r}.json" --checkpoint "$out/wo_radius_c10_r${r}.pt"
  uv run gear-nas evaluate "architectures/gear_nas_wo_radius_adaptation.json" "$out/wo_radius_c10_r${r}.pt" "$out/wo_radius_c10_r${r}_eval.json"
done
