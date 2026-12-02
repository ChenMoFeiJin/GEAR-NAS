import json
import statistics
import sys
from pathlib import Path

METHODS = [
    ("GEAR-NAS", "gear"),
    ("ResNet-18", "resnet18"),
    ("DenseNet-121", "densenet121"),
    ("DARTS", "darts"),
    ("PDARTS", "pdarts"),
    ("RobNet-free", "robnet"),
    ("AdvRush", "advrush"),
    ("NADAR", "nadar"),
]


def load(out: Path, name: str) -> dict | None:
    path = out / name
    return json.loads(path.read_text()) if path.exists() else None


def need(out: Path, name: str) -> dict:
    record = load(out, name)
    if record is None:
        sys.exit(
            f"missing run record: {out / name}; produce it with the scripts/table*.sh scripts"
        )
    return record


def fmt(values: list[float]) -> str:
    if len(values) == 1:
        return f"{values[0]:.2f}"
    return f"{statistics.mean(values):.2f}+/-{statistics.stdev(values):.2f}"


def hours(seconds: float) -> str:
    return f"{seconds / 3600:.2f}"


def search_hours(search: dict | None) -> str:
    return "--" if search is None else hours(search["wall_seconds"])


def search_memory(search: dict | None) -> str:
    return "--" if search is None else str(search["peak_memory_gb"])


def proxy_agreement(search: dict) -> str:
    cosines = search["proxy_cosine"]
    if not cosines:
        return "--"
    return f"{statistics.mean((nat + adv) / 2 for nat, adv in cosines):.3f}"


def gather(
    out: Path, patterns: list[tuple[str, str]], key: str
) -> list[tuple[str, str]]:
    rows = []
    for label, pattern in patterns:
        values = []
        for run in range(1, 4):
            path = out / f"{pattern.format(run=run)}.json"
            if not path.exists():
                path = out / f"{pattern.format(run=run).removesuffix('_eval')}.json"
            if path.exists():
                record = json.loads(path.read_text())
                values.append(record["eval"]["accuracy"][key])
        if not values:
            sys.exit(f"missing run records for {label}: {pattern}.json")
        rows.append((label, fmt(values)))
    return rows


def train_records(out: Path, pattern: str) -> list[dict]:
    records = []
    for run in (1, 2, 3):
        record = load(out, f"{pattern.format(run=run).removesuffix('_eval')}.json")
        if record and "train" in record:
            records.append(record["train"])
    return records


def parameters(out: Path, pattern: str) -> str:
    records = train_records(out, pattern)
    return f"{records[0]['parameters_m']:.2f}" if records else "--"


def retrain_memory(out: Path, pattern: str) -> str:
    records = train_records(out, pattern)
    return f"{records[0]['peak_memory_gb']:.2f}" if records else "--"


def main() -> None:
    if len(sys.argv) > 1:
        out = Path(sys.argv[1])
    else:
        candidates = sorted(Path("runs").glob("*"))
        if not candidates:
            sys.exit("no run directory under runs/; pass one: make_tables.py runs/<timestamp>")
        out = candidates[-1]

    print("## Table 6: main comparison (natural / PGD-100 accuracy)")
    print("Search time and search-stage memory come from the GEAR-NAS search record; parameters and retraining-stage memory come from the training records. Use scripts/count_size.py to measure FLOPs and parameters on the provided CIFAR-10 models. These scripts do not run baseline searches.\n")
    search = need(out, "gear_search.json")
    print(
        f"GEAR-NAS search: wall clock {hours(search['wall_seconds'])} h, "
        f"peak {search['peak_memory_gb']} GB\n"
    )
    for dataset, suffix in (
        ("CIFAR-10", "c10"),
        ("CIFAR-100", "c100"),
        ("TinyImageNet-200", "tiny"),
    ):
        patterns = [
            (label, f"{stem}_{suffix}_r{{run}}_eval")
            for label, stem in METHODS
        ]
        print(f"### {dataset}\n")
        print("| Method | Nat. | Adv. | Params M | Retrain mem GB |")
        natural = gather(out, patterns, "natural")
        adversarial = gather(out, patterns, "pgd")
        for (label, nat), (_, adv), (_, pattern) in zip(
            natural, adversarial, patterns, strict=True
        ):
            print(
                f"| {label} | {nat} | {adv} | {parameters(out, pattern)} "
                f"| {retrain_memory(out, pattern)} |"
            )
        print()

    print("## Table 8: attack suite on CIFAR-10 (FGSM/PGD-100/CW from the Table 6 evaluations; AutoAttack, Square, and Bandits from the table8 script)\n")
    print("| Method | FGSM | PGD-100 | CW | AutoAttack | Square (5000 q.) | Bandits (10000 queries) |")
    for label, stem in METHODS:
        if stem == "densenet121":
            continue
        values = {}
        for key, tag in (
            ("fgsm", "_eval"),
            ("pgd", "_eval"),
            ("cw", "_eval"),
            ("autoattack", "_aa"),
            ("square", "_square"),
            ("bandit", "_bandit"),
        ):
            runs = {}
            for run in range(1, 4):
                path = out / f"{stem}_c10_r{run}{tag}.json"
                if path.exists():
                    record = json.loads(path.read_text())
                    if tag == "_eval":
                        runs[run] = record["eval"]["accuracy"][key]
                    else:
                        runs[run] = record["robust"]
            if not runs:
                sys.exit(f"missing run records for {label} {key}: {stem}_c10_r*{tag}.json")
            values[key] = f"{statistics.mean(runs.values()):.2f}"
        print(
            f"| {label} | {values['fgsm']} | {values['pgd']} | {values['cw']} "
            f"| {values['autoattack']} | {values['square']} | {values['bandit']} |"
        )
    print()

    print("## Table 9: ablation (CIFAR-10)\n")
    print("| Configuration | Nat. | Adv. | Params M | Search h | Memory GB | Proxy agr. |")
    rows = [
        (label, f"{stem}_c10_r{{run}}_eval", f"{search}.json")
        for label, stem, search in (
            ("Full model", "gear", "gear_search"),
            ("w/o heterogeneous cells", "wo_heterogeneous", "wo_heterogeneous_search"),
            ("w/o operation pruning", "wo_pruning", "wo_pruning_search"),
            ("w/o proxy model", "wo_proxy", "wo_proxy_search"),
            ("w/o adaptive weighting", "wo_weighting", "wo_weighting_search"),
            ("w/o error correction", "wo_correction", "wo_correction_search"),
            ("w/o auto tuning", "wo_radius", "wo_radius_search"),
        )
    ]
    patterns = [(label, pattern) for label, pattern, _ in rows]
    natural = gather(out, patterns, "natural")
    adversarial = gather(out, patterns, "pgd")
    for (label, pattern, search_name), (_, nat), (_, adv) in zip(
        rows, natural, adversarial, strict=True
    ):
        search = need(out, search_name)
        proxy = (
            "--" if search_name == "wo_proxy_search.json" else proxy_agreement(search)
        )
        print(
            f"| {label} | {nat} | {adv} | {parameters(out, pattern)} "
            f"| {search_hours(search)} | {search_memory(search)} | {proxy} |"
        )
    print()


if __name__ == "__main__":
    main()
