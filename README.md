# GEAR-NAS

GEAR-NAS: Gradient-Efficient Adversarially Robust Neural Architecture Search.

This repository contains the GEAR-NAS search code, the evaluated architectures, the shared retraining and evaluation code, and the search timing procedure.

## Requirements

Python 3.12+ and [uv](https://docs.astral.sh/uv/). Install dependencies with:

```sh
uv sync
```

## Data

The code uses CIFAR-10, CIFAR-100, and TinyImageNet-200. Place the standard Python pickle versions of CIFAR-10 (`cifar-10-batches-py/`) and CIFAR-100 (`cifar-100-python/`) and the unpacked `tiny-imagenet-200/` folder under `./data/`; TinyImageNet is converted to an `.npz` cache on first use.

## Usage

The CLI has six commands (`gear-nas <command> --help` for the full option list). Search and training seeds are drawn at random for every run, and every run record stores the seed it used.

Search on a CIFAR-10 subset and export the selected architecture:

```sh
uv run gear-nas search runs/search.json
uv run gear-nas derive runs/search.json runs/gear_nas.json
```

Retrain an exported architecture with PGD adversarial training; the train record's eval block holds natural, FGSM, PGD-100, and CW accuracy on the test set:

```sh
uv run gear-nas train runs/gear_nas.json runs/train.json --checkpoint runs/model.pt
```

Re-evaluate a checkpoint:

```sh
uv run gear-nas evaluate runs/gear_nas.json runs/model.pt runs/eval.json
```

Evaluate a checkpoint with AutoAttack, PGD-100, Square, or Bandits (`--suite`):

```sh
uv run gear-nas autoattack runs/gear_nas.json runs/model.pt runs/aa.json --suite standard --examples 1000
```

Measure the search cost of a baseline search, i.e., its search time and its peak GPU memory. By default the complete search runs and its wall-clock time is taken; `--estimate` runs the first iterations of each phase and extrapolates from the steady-state time per iteration:

```sh
uv run gear-nas search-cost advrush runs/advrush_search_cost.json --estimate
```

The methods are `darts`, `pdarts`, `advrush`, `robnet`, and `nadar`. The first three run the official search script: the official repository is cloned at a fixed commit into `.cache/` on first use (`git` and network access are needed) and the patch in `src/gear_nas/patches/` is applied, which updates removed PyTorch and NumPy APIs and adds the per-step timing output. RobNet-free and NADAR have no public search code, so `robnet` and `nadar` time our implementation of the per-iteration search workload. A measurement needs an idle GPU. Each record lists every setting with its source.

The `architectures/` directory holds the evaluated architectures of GEAR-NAS, its ablations, DARTS V2, PDARTS, and AdvRush, and the two architectures obtained with a clean DARTS-style objective (`clean_objective_darts_space.json`, `clean_objective_heterogeneous_space.json`), as JSON files loadable by `gear-nas train`. RobNet-free, NADAR, ResNet-18, and DenseNet-121 are built-in models selected by name.

The FLOPs and parameter counts in Tables 6 and 9 are reproduced without a GPU by

```sh
uv run python scripts/count_size.py architectures/gear_nas.json
```

which builds the 64-channel, 20-cell model of Table 5 (`--channels` and `--cells` for other sizes), counts its parameters, and sums the multiply-accumulate operations of its convolutional and linear layers for a 32x32 input. Built-in backbone names (`resnet18`, `robnet_free`, ...) can be given instead of files.

## Runs and tables

`scripts/table6_main_results.sh` measures a fresh GEAR-NAS search and retrains each provided architecture three times with random seeds. It writes the records to a timestamped directory under `runs/`; the other two scripts add their records to that directory. For Table 9, `scripts/table9_ablation.sh` measures new searches under the ablation settings and separately retrains the archived architectures. Then

```sh
uv run python scripts/make_tables.py runs/<timestamp>
```

summarizes the available records for Tables 6, 8, and 9. Baseline search time and search memory come from `scripts/search_cost.sh`, which measures the five baselines and accepts `--estimate`. The Table 8 script uses the first CIFAR-10 checkpoint from each set of retraining runs and 1,000 test images for AutoAttack, Square, and Bandits.

## Timing methodology

GEAR-NAS search time is measured over a complete run on a single NVIDIA RTX 3090. Baseline search time is estimated as measured steady-state time per iteration times the number of iterations in the corresponding search settings. Peak memory is `torch.cuda.max_memory_allocated` for the indicated stage.

The baseline searches are timed with `gear-nas search-cost`: DARTS V2, PDARTS, and AdvRush run their official search scripts at a fixed commit, and RobNet-free and NADAR, which have no official search code, run our implementations of the per-iteration search workloads described in their papers. The baseline entries of Table 6 follow `--estimate`: the steady-state time per iteration, measured after ten warm-up iterations on a single NVIDIA RTX 3090, is multiplied by the iteration count of the search budget.
