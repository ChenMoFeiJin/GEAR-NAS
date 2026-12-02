#!/bin/sh
set -e
out="${1:?usage: sh scripts/table8_attack_suite.sh runs/<timestamp>}"

uv run gear-nas autoattack architectures/gear_nas.json "$out/gear_c10_r1.pt" "$out/gear_c10_r1_aa.json" --suite standard --examples 1000
uv run gear-nas autoattack architectures/darts_v2.json "$out/darts_c10_r1.pt" "$out/darts_c10_r1_aa.json" --suite standard --examples 1000
uv run gear-nas autoattack architectures/pdarts.json "$out/pdarts_c10_r1.pt" "$out/pdarts_c10_r1_aa.json" --suite standard --examples 1000
uv run gear-nas autoattack robnet_free "$out/robnet_c10_r1.pt" "$out/robnet_c10_r1_aa.json" --suite standard --examples 1000
uv run gear-nas autoattack architectures/advrush.json "$out/advrush_c10_r1.pt" "$out/advrush_c10_r1_aa.json" --suite standard --examples 1000
uv run gear-nas autoattack nadar_b "$out/nadar_c10_r1.pt" "$out/nadar_c10_r1_aa.json" --suite standard --examples 1000
uv run gear-nas autoattack resnet18 "$out/resnet18_c10_r1.pt" "$out/resnet18_c10_r1_aa.json" --suite standard --examples 1000

uv run gear-nas autoattack architectures/gear_nas.json "$out/gear_c10_r1.pt" "$out/gear_c10_r1_square.json" --suite square
uv run gear-nas autoattack architectures/darts_v2.json "$out/darts_c10_r1.pt" "$out/darts_c10_r1_square.json" --suite square
uv run gear-nas autoattack architectures/pdarts.json "$out/pdarts_c10_r1.pt" "$out/pdarts_c10_r1_square.json" --suite square
uv run gear-nas autoattack robnet_free "$out/robnet_c10_r1.pt" "$out/robnet_c10_r1_square.json" --suite square
uv run gear-nas autoattack architectures/advrush.json "$out/advrush_c10_r1.pt" "$out/advrush_c10_r1_square.json" --suite square
uv run gear-nas autoattack nadar_b "$out/nadar_c10_r1.pt" "$out/nadar_c10_r1_square.json" --suite square
uv run gear-nas autoattack resnet18 "$out/resnet18_c10_r1.pt" "$out/resnet18_c10_r1_square.json" --suite square

uv run gear-nas autoattack architectures/gear_nas.json "$out/gear_c10_r1.pt" "$out/gear_c10_r1_bandit.json" --suite bandit
uv run gear-nas autoattack architectures/darts_v2.json "$out/darts_c10_r1.pt" "$out/darts_c10_r1_bandit.json" --suite bandit
uv run gear-nas autoattack architectures/pdarts.json "$out/pdarts_c10_r1.pt" "$out/pdarts_c10_r1_bandit.json" --suite bandit
uv run gear-nas autoattack robnet_free "$out/robnet_c10_r1.pt" "$out/robnet_c10_r1_bandit.json" --suite bandit
uv run gear-nas autoattack architectures/advrush.json "$out/advrush_c10_r1.pt" "$out/advrush_c10_r1_bandit.json" --suite bandit
uv run gear-nas autoattack nadar_b "$out/nadar_c10_r1.pt" "$out/nadar_c10_r1_bandit.json" --suite bandit
uv run gear-nas autoattack resnet18 "$out/resnet18_c10_r1.pt" "$out/resnet18_c10_r1_bandit.json" --suite bandit
