import json
import os
import statistics
from pathlib import Path
from typing import Annotated

import torch
import typer
from rich.console import Console
from rich.table import Table

from gear_nas.attack import PGD
from gear_nas.autoattack_eval import AttackSuite, AutoAttackEvaluator, Weights
from gear_nas.backbones import Backbone
from gear_nas.config import ArchUpdate, EvalConfig, SearchConfig, TrainConfig
from gear_nas.data import DatasetName, load
from gear_nas.nadar_search import NadarSearchCost
from gear_nas.network import Genotype
from gear_nas.official_plans import ADVRUSH, DARTS, PDARTS
from gear_nas.official_search import MIN_ESTIMATE_STEPS, OfficialSearchCost
from gear_nas.robnet_search import RobNetSearchCost
from gear_nas.search import GearSearch, SearchRecord
from gear_nas.search_cost import (
    BusyGpuError,
    SearchCostMeter,
    SearchCostMethod,
    SearchMode,
)
from gear_nas.selection import Selection
from gear_nas.space import CellType, PruneScore, SearchSpace, SpaceKind
from gear_nas.train import AdversarialTrainer, RobustEvaluator

app = typer.Typer(no_args_is_help=True)
console = Console()
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ESTIMATE_STEPS = 200


def steady_seconds(seconds: list[float]) -> float:
    return statistics.median(seconds[min(5, len(seconds) - 1) :])


def random_seed() -> int:
    return int.from_bytes(os.urandom(4), "little") % (2**31 - 1)


def phase_table(
    *, title: str, phases: dict[str, dict[str, float]], iterations: int
) -> Table:
    table = Table(title=title)
    for column in ("phase", "calls", "total s", "ms / iteration", "share"):
        table.add_column(column)
    total = sum(p["seconds"] for p in phases.values())
    for name, p in sorted(phases.items(), key=lambda kv: -kv[1]["seconds"]):
        table.add_row(
            name,
            str(int(p["count"])),
            f"{p['seconds']:.1f}",
            f"{1000 * p['seconds'] / iterations:.1f}",
            f"{100 * p['seconds'] / total:.1f}%",
        )
    return table


@app.command()
def search(
    out: Path,
    dataset: DatasetName = DatasetName.CIFAR10,
    fraction: float = 0.2,
    space: SpaceKind = SpaceKind.HETEROGENEOUS,
    arch_update: ArchUpdate = ArchUpdate.PROXY,
    adapt_eps: bool = True,
    eps_every_step: bool = False,
    fixed_omega: Annotated[float | None, typer.Option()] = None,
    correction_period: int = 10,
    correction_weight: float = 0.1,
    proxy_hidden: int = 64,
    anchor_momentum: float = 0.9,
    correction_batches: int = 1,
    warmup_epochs: int = 0,
    average_epochs: int = 5,
    arch_lr: float = 1e-3,
    arch_decay: float = 0.0,
    arch_beta1: float = 0.9,
    eps_lr: float = 1e-4,
    prune: bool = True,
    tau: float = 0.9,
    tau_normalized: bool = True,
    kappa: int = 1,
    prune_weak_only: bool = True,
    prune_floor: int = 2,
    prune_exempt: Annotated[list[str] | None, typer.Option()] = None,
    prune_score: PruneScore = PruneScore.TYPE_MEAN,
    prune_final: bool = True,
    selection_batches: int = 8,
    cells: int = 8,
    channels: int = 16,
    epochs: int = 30,
    max_iterations: Annotated[int | None, typer.Option()] = None,
) -> None:
    config = SearchConfig(
        dataset=dataset,
        fraction=fraction,
        space=space,
        arch_update=arch_update,
        adapt_eps=adapt_eps,
        eps_every_step=eps_every_step,
        fixed_omega=fixed_omega,
        correction_period=correction_period,
        correction_weight=correction_weight,
        proxy_hidden=proxy_hidden,
        anchor_momentum=anchor_momentum,
        correction_batches=correction_batches,
        warmup_epochs=warmup_epochs,
        average_epochs=average_epochs,
        arch_lr=arch_lr,
        arch_decay=arch_decay,
        arch_beta1=arch_beta1,
        eps_lr=eps_lr,
        prune=prune,
        tau=tau,
        tau_normalized=tau_normalized,
        kappa=kappa,
        prune_weak_only=prune_weak_only,
        prune_floor=prune_floor,
        prune_exempt=tuple(prune_exempt or ()),
        prune_score=prune_score,
        prune_final=prune_final,
        selection_batches=selection_batches,
        cells=cells,
        channels=channels,
        epochs=epochs,
        seed=random_seed(),
        max_iterations=max_iterations,
    )
    record = GearSearch(config=config, device=DEVICE).run()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(record.model_dump_json(indent=1))
    per = steady_seconds(record.iteration_seconds)
    full = per * record.iterations_per_epoch * config.epochs / 3600
    console.print(
        phase_table(
            title="search", phases=record.phases, iterations=record.iterations
        )
    )
    console.print(
        f"iterations {record.iterations}, steady {per * 1000:.0f} ms/it, "
        f"peak {record.peak_memory_gb} GB, full {config.epochs} epochs ~ {full:.2f} h"
    )
    console.print(
        f"eps {record.eps_trace[-1] * 255:.2f}/255, pruned {record.pruned}"
    )


OFFICIAL = {
    SearchCostMethod.DARTS: DARTS,
    SearchCostMethod.PDARTS: PDARTS,
    SearchCostMethod.ADVRUSH: ADVRUSH,
}


def search_cost_meter(
    method: SearchCostMethod, *, seed: int
) -> SearchCostMeter:
    match method:
        case SearchCostMethod.ROBNET:
            return RobNetSearchCost(
                data_root=Path("data"), device=DEVICE, seed=seed
            )
        case SearchCostMethod.NADAR:
            return NadarSearchCost(
                data_root=Path("data"), device=DEVICE, seed=seed
            )
        case official:
            return OfficialSearchCost(
                plan=OFFICIAL[official], data_root=Path("data"), device=DEVICE
            )


@app.command()
def search_cost(
    method: SearchCostMethod,
    out: Path,
    estimate: Annotated[
        bool,
        typer.Option(
            "--estimate/--complete",
            help="Time the first iterations of each phase and extrapolate "
            "instead of timing the complete search.",
        ),
    ] = False,
    estimate_steps: Annotated[
        int,
        typer.Option(
            min=MIN_ESTIMATE_STEPS,
            help="Iterations timed per phase under --estimate.",
        ),
    ] = ESTIMATE_STEPS,
) -> None:
    mode = SearchMode.ESTIMATE if estimate else SearchMode.COMPLETE
    log = out.with_suffix(".log")
    out.parent.mkdir(parents=True, exist_ok=True)
    console.print(f"{method}: timing the {mode} search")
    meter = search_cost_meter(method, seed=random_seed())
    try:
        record = meter.measure(
            mode=mode, estimate_steps=estimate_steps, log=log
        )
    except BusyGpuError as error:
        console.print(str(error))
        raise typer.Exit(code=1) from error
    out.write_text(record.model_dump_json(indent=1))
    table = Table(title=f"{method} search cost ({mode})")
    for column in (
        "segment",
        "iterations",
        "timed",
        "s / iteration",
        "seconds",
        "peak GB",
    ):
        table.add_column(column)
    for segment in record.segments:
        table.add_row(
            segment.name,
            f"{segment.iterations:,}",
            f"{segment.measured_iterations:,}",
            f"{segment.seconds_per_iteration:.3f}",
            f"{segment.seconds:,.0f}",
            f"{segment.peak_memory_gb:.2f}",
        )
    console.print(table)
    console.print(
        f"search {record.search_hours:.2f} h, "
        f"peak {record.peak_memory_gb:.1f} GB, {record.mode}, {record.gpu}"
    )


@app.command()
def derive(
    record: Path,
    out: Path,
    max_skip: Annotated[int | None, typer.Option()] = None,
    selection: Selection = Selection.FINAL,
) -> None:
    search = SearchRecord.model_validate_json(record.read_text())
    space = SearchSpace(kind=search.config.space)
    source = search.selection_table(selection=selection)
    genotype = Genotype.from_probabilities(
        ops={t: space.ops(cell_type=t) for t in CellType},
        probabilities={t: torch.tensor(source[t.value]) for t in CellType},
        max_skip=max_skip,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(genotype.model_dump_json(indent=1))
    for t, edges in genotype.cells.items():
        console.print(t.value, [e.op for e in edges])


@app.command()
def train(
    genotype: str,
    out: Path,
    dataset: DatasetName = DatasetName.CIFAR10,
    epochs: int = 150,
    channels: int = 64,
    cells: int = 20,
    batch_size: int = 128,
    eval_batch_size: int = 200,
    eval_restarts: int = 10,
    holdout: int = 0,
    adv_only: bool = True,
    monitor_every: int = 0,
    monitor_examples: int = 1000,
    select_best: bool = False,
    checkpoint: Annotated[Path | None, typer.Option()] = None,
    max_iterations: Annotated[int | None, typer.Option()] = None,
    eval_batches: Annotated[int | None, typer.Option()] = None,
) -> None:
    architecture: Genotype | Backbone = (
        Backbone(genotype)
        if genotype in set(Backbone)
        else Genotype.load(Path(genotype))
    )
    config = TrainConfig(
        dataset=dataset,
        epochs=epochs,
        seed=random_seed(),
        channels=channels,
        cells=cells,
        batch_size=batch_size,
        holdout=holdout,
        adv_only=adv_only,
        monitor_every=monitor_every,
        monitor_examples=monitor_examples,
        select_best=select_best,
        max_iterations=max_iterations,
    )
    trainer = AdversarialTrainer(
        config=config, genotype=architecture, device=DEVICE
    )
    record = trainer.run(checkpoint=checkpoint)
    per = steady_seconds(record.iteration_seconds)
    full = per * record.iterations_per_epoch * config.epochs / 3600
    console.print(
        phase_table(
            title="retrain", phases=record.phases, iterations=record.iterations
        )
    )
    console.print(
        f"params {record.parameters_m:.2f} M, steady {per * 1000:.0f} ms/it, "
        f"peak {record.peak_memory_gb} GB, full {config.epochs} epochs ~ {full:.2f} h"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps({"train": record.model_dump(mode="json")}, indent=1)
    )
    eval_config = EvalConfig(
        max_batches=eval_batches,
        batch_size=eval_batch_size,
        restarts=eval_restarts,
    )
    test = (
        trainer.holdout
        if holdout and not select_best
        else load(root=config.data_root, name=config.dataset, train=False).to(
            DEVICE
        )
    )
    evaluator = RobustEvaluator(
        config=eval_config, classifier=trainer.classifier, test=test
    )
    evaluation = evaluator.run()
    console.print({"last": evaluation.accuracy})
    result = {
        "train": record.model_dump(mode="json"),
        "eval": evaluation.model_dump(mode="json"),
    }
    out.write_text(json.dumps(result, indent=1))
    if select_best and record.best_epoch is not None:
        trainer.use_best()
        best = evaluator.run()
        console.print({"best_epoch": record.best_epoch, "best": best.accuracy})
        result = {
            **result,
            "eval_last": result["eval"],
            "eval": best.model_dump(mode="json"),
        }
        out.write_text(json.dumps(result, indent=1))


@app.command()
def autoattack(
    genotype: str,
    checkpoint: Path,
    out: Path,
    dataset: DatasetName = DatasetName.CIFAR10,
    channels: int = 64,
    cells: int = 20,
    weights: Weights = Weights.LAST,
    suite: AttackSuite = AttackSuite.STANDARD,
    examples: int = 1000,
    batch_size: int = 64,
    reestimate: bool = False,
) -> None:
    architecture: Genotype | Backbone = (
        Backbone(genotype)
        if genotype in set(Backbone)
        else Genotype.load(Path(genotype))
    )
    evaluator = AutoAttackEvaluator(
        genotype=architecture,
        dataset=dataset,
        channels=channels,
        cells=cells,
        device=DEVICE,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    record = evaluator.run(
        checkpoint=checkpoint,
        weights=weights,
        suite=suite,
        eps=8 / 255,
        examples=examples,
        batch_size=batch_size,
        log=out.with_suffix(".log"),
        reestimate=reestimate,
    )
    out.write_text(record.model_dump_json(indent=1))
    console.print(record.model_dump())


@app.command()
def evaluate(
    genotype: str,
    checkpoint: Path,
    out: Path,
    dataset: DatasetName = DatasetName.CIFAR10,
    channels: int = 64,
    cells: int = 20,
    reestimate: bool = False,
    batch_size: int = 128,
    eval_batch_size: int = 200,
) -> None:
    architecture: Genotype | Backbone = (
        Backbone(genotype)
        if genotype in set(Backbone)
        else Genotype.load(Path(genotype))
    )
    config = TrainConfig(
        dataset=dataset, channels=channels, cells=cells, batch_size=batch_size
    )
    trainer = AdversarialTrainer(
        config=config, genotype=architecture, device=DEVICE
    )
    state = torch.load(checkpoint, map_location=DEVICE)
    trainer.model.load_state_dict(state["model"])
    if reestimate:
        trainer.classifier.reestimate_statistics(
            data=trainer.train,
            attack=PGD(steps=config.pgd_steps, step_ratio=config.pgd_step_ratio),
            eps=config.eps,
            batch_size=config.batch_size,
        )
    test = load(root=config.data_root, name=config.dataset, train=False).to(
        DEVICE
    )
    evaluator = RobustEvaluator(
        config=EvalConfig(batch_size=eval_batch_size),
        classifier=trainer.classifier,
        test=test,
    )
    evaluation = evaluator.run()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps({"eval": evaluation.model_dump(mode="json")}, indent=1)
    )
    console.print(evaluation.accuracy)


def main() -> None:
    app()


if __name__ == "__main__":
    main()
