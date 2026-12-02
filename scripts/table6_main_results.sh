#!/bin/sh
set -e
out="runs/$(date +%Y%m%d-%H%M%S)"
mkdir -p "$out"

uv run gear-nas search "$out/gear_search.json"
uv run gear-nas derive "$out/gear_search.json" "$out/gear_nas.json"

for r in 1 2 3; do
  uv run gear-nas train architectures/gear_nas.json "$out/gear_c10_r${r}.json" --dataset cifar10 --checkpoint "$out/gear_c10_r${r}.pt"
  uv run gear-nas evaluate architectures/gear_nas.json "$out/gear_c10_r${r}.pt" "$out/gear_c10_r${r}_eval.json"
done
for r in 1 2 3; do
  uv run gear-nas train architectures/gear_nas.json "$out/gear_c100_r${r}.json" --dataset cifar100 --checkpoint "$out/gear_c100_r${r}.pt"
  uv run gear-nas evaluate architectures/gear_nas.json "$out/gear_c100_r${r}.pt" "$out/gear_c100_r${r}_eval.json" --dataset cifar100
done
for r in 1 2 3; do
  uv run gear-nas train architectures/gear_nas.json "$out/gear_tiny_r${r}.json" --dataset tinyimagenet --batch-size 64 --checkpoint "$out/gear_tiny_r${r}.pt"
  uv run gear-nas evaluate architectures/gear_nas.json "$out/gear_tiny_r${r}.pt" "$out/gear_tiny_r${r}_eval.json" --dataset tinyimagenet --batch-size 64
done

for r in 1 2 3; do
  uv run gear-nas train resnet18 "$out/resnet18_c10_r${r}.json" --dataset cifar10 --checkpoint "$out/resnet18_c10_r${r}.pt"
  uv run gear-nas evaluate resnet18 "$out/resnet18_c10_r${r}.pt" "$out/resnet18_c10_r${r}_eval.json"
done
for r in 1 2 3; do
  uv run gear-nas train resnet18 "$out/resnet18_c100_r${r}.json" --dataset cifar100 --checkpoint "$out/resnet18_c100_r${r}.pt"
  uv run gear-nas evaluate resnet18 "$out/resnet18_c100_r${r}.pt" "$out/resnet18_c100_r${r}_eval.json" --dataset cifar100
done
for r in 1 2 3; do
  uv run gear-nas train resnet18 "$out/resnet18_tiny_r${r}.json" --dataset tinyimagenet --batch-size 64 --checkpoint "$out/resnet18_tiny_r${r}.pt"
  uv run gear-nas evaluate resnet18 "$out/resnet18_tiny_r${r}.pt" "$out/resnet18_tiny_r${r}_eval.json" --dataset tinyimagenet
done

for r in 1 2 3; do
  uv run gear-nas train densenet121 "$out/densenet121_c10_r${r}.json" --dataset cifar10 --checkpoint "$out/densenet121_c10_r${r}.pt"
  uv run gear-nas evaluate densenet121 "$out/densenet121_c10_r${r}.pt" "$out/densenet121_c10_r${r}_eval.json"
done
for r in 1 2 3; do
  uv run gear-nas train densenet121 "$out/densenet121_c100_r${r}.json" --dataset cifar100 --checkpoint "$out/densenet121_c100_r${r}.pt"
  uv run gear-nas evaluate densenet121 "$out/densenet121_c100_r${r}.pt" "$out/densenet121_c100_r${r}_eval.json" --dataset cifar100
done
for r in 1 2 3; do
  uv run gear-nas train densenet121 "$out/densenet121_tiny_r${r}.json" --dataset tinyimagenet --batch-size 64 --checkpoint "$out/densenet121_tiny_r${r}.pt"
  uv run gear-nas evaluate densenet121 "$out/densenet121_tiny_r${r}.pt" "$out/densenet121_tiny_r${r}_eval.json" --dataset tinyimagenet
done

for r in 1 2 3; do
  uv run gear-nas train architectures/darts_v2.json "$out/darts_c10_r${r}.json" --dataset cifar10 --checkpoint "$out/darts_c10_r${r}.pt"
  uv run gear-nas evaluate architectures/darts_v2.json "$out/darts_c10_r${r}.pt" "$out/darts_c10_r${r}_eval.json"
done
for r in 1 2 3; do
  uv run gear-nas train architectures/darts_v2.json "$out/darts_c100_r${r}.json" --dataset cifar100 --checkpoint "$out/darts_c100_r${r}.pt"
  uv run gear-nas evaluate architectures/darts_v2.json "$out/darts_c100_r${r}.pt" "$out/darts_c100_r${r}_eval.json" --dataset cifar100
done
for r in 1 2 3; do
  uv run gear-nas train architectures/darts_v2.json "$out/darts_tiny_r${r}.json" --dataset tinyimagenet --batch-size 64 --checkpoint "$out/darts_tiny_r${r}.pt"
  uv run gear-nas evaluate architectures/darts_v2.json "$out/darts_tiny_r${r}.pt" "$out/darts_tiny_r${r}_eval.json" --dataset tinyimagenet
done

for r in 1 2 3; do
  uv run gear-nas train architectures/pdarts.json "$out/pdarts_c10_r${r}.json" --dataset cifar10 --checkpoint "$out/pdarts_c10_r${r}.pt"
  uv run gear-nas evaluate architectures/pdarts.json "$out/pdarts_c10_r${r}.pt" "$out/pdarts_c10_r${r}_eval.json"
done
for r in 1 2 3; do
  uv run gear-nas train architectures/pdarts.json "$out/pdarts_c100_r${r}.json" --dataset cifar100 --checkpoint "$out/pdarts_c100_r${r}.pt"
  uv run gear-nas evaluate architectures/pdarts.json "$out/pdarts_c100_r${r}.pt" "$out/pdarts_c100_r${r}_eval.json" --dataset cifar100
done
for r in 1 2 3; do
  uv run gear-nas train architectures/pdarts.json "$out/pdarts_tiny_r${r}.json" --dataset tinyimagenet --batch-size 64 --checkpoint "$out/pdarts_tiny_r${r}.pt"
  uv run gear-nas evaluate architectures/pdarts.json "$out/pdarts_tiny_r${r}.pt" "$out/pdarts_tiny_r${r}_eval.json" --dataset tinyimagenet
done

for r in 1 2 3; do
  uv run gear-nas train robnet_free "$out/robnet_c10_r${r}.json" --dataset cifar10 --checkpoint "$out/robnet_c10_r${r}.pt"
  uv run gear-nas evaluate robnet_free "$out/robnet_c10_r${r}.pt" "$out/robnet_c10_r${r}_eval.json"
done
for r in 1 2 3; do
  uv run gear-nas train robnet_free "$out/robnet_c100_r${r}.json" --dataset cifar100 --checkpoint "$out/robnet_c100_r${r}.pt"
  uv run gear-nas evaluate robnet_free "$out/robnet_c100_r${r}.pt" "$out/robnet_c100_r${r}_eval.json" --dataset cifar100
done
for r in 1 2 3; do
  uv run gear-nas train robnet_free "$out/robnet_tiny_r${r}.json" --dataset tinyimagenet --batch-size 64 --checkpoint "$out/robnet_tiny_r${r}.pt"
  uv run gear-nas evaluate robnet_free "$out/robnet_tiny_r${r}.pt" "$out/robnet_tiny_r${r}_eval.json" --dataset tinyimagenet
done

for r in 1 2 3; do
  uv run gear-nas train architectures/advrush.json "$out/advrush_c10_r${r}.json" --dataset cifar10 --checkpoint "$out/advrush_c10_r${r}.pt"
  uv run gear-nas evaluate architectures/advrush.json "$out/advrush_c10_r${r}.pt" "$out/advrush_c10_r${r}_eval.json"
done
for r in 1 2 3; do
  uv run gear-nas train architectures/advrush.json "$out/advrush_c100_r${r}.json" --dataset cifar100 --checkpoint "$out/advrush_c100_r${r}.pt"
  uv run gear-nas evaluate architectures/advrush.json "$out/advrush_c100_r${r}.pt" "$out/advrush_c100_r${r}_eval.json" --dataset cifar100
done
for r in 1 2 3; do
  uv run gear-nas train architectures/advrush.json "$out/advrush_tiny_r${r}.json" --dataset tinyimagenet --batch-size 64 --checkpoint "$out/advrush_tiny_r${r}.pt"
  uv run gear-nas evaluate architectures/advrush.json "$out/advrush_tiny_r${r}.pt" "$out/advrush_tiny_r${r}_eval.json" --dataset tinyimagenet
done

for r in 1 2 3; do
  uv run gear-nas train nadar_b "$out/nadar_c10_r${r}.json" --dataset cifar10 --checkpoint "$out/nadar_c10_r${r}.pt"
  uv run gear-nas evaluate nadar_b "$out/nadar_c10_r${r}.pt" "$out/nadar_c10_r${r}_eval.json"
done
for r in 1 2 3; do
  uv run gear-nas train nadar_b "$out/nadar_c100_r${r}.json" --dataset cifar100 --checkpoint "$out/nadar_c100_r${r}.pt"
  uv run gear-nas evaluate nadar_b "$out/nadar_c100_r${r}.pt" "$out/nadar_c100_r${r}_eval.json" --dataset cifar100
done
for r in 1 2 3; do
  uv run gear-nas train nadar_b "$out/nadar_tiny_r${r}.json" --dataset tinyimagenet --batch-size 64 --checkpoint "$out/nadar_tiny_r${r}.pt"
  uv run gear-nas evaluate nadar_b "$out/nadar_tiny_r${r}.pt" "$out/nadar_tiny_r${r}_eval.json" --dataset tinyimagenet
done
