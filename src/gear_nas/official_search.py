import os
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path

import torch
from pydantic import Field

from gear_nas.config import Frozen
from gear_nas.search_cost import (
    WARMUP,
    SearchCostMeter,
    SearchCostMethod,
    SearchCostRecord,
    SearchMode,
    Segment,
    Setting,
    estimate_segment,
    gpu_name,
    parse_steps,
    require_idle_gpu,
)

PATCHES = Path(__file__).parent / "patches"
DECIMAL_GB = 1e9
INSTRUMENTED = ("MAX_STEPS", "PDARTS_EPS_NO_ARCH")
REPORT_FREQUENCY = 10
MIN_ESTIMATE_STEPS = WARMUP + 2 * REPORT_FREQUENCY


class Repository(Frozen):
    name: str
    url: str
    commit: str
    directory: str
    patch: str


class Phase(Frozen):
    name: str
    iterations: tuple[int, ...]
    arguments: tuple[str, ...] = ()
    environment: dict[str, str] = Field(default_factory=dict)
    estimate_steps: int | None = None


class SearchPlan(Frozen):
    method: SearchCostMethod
    repository: Repository
    data_argument: str
    arguments: tuple[str, ...]
    complete: tuple[Phase, ...]
    settings: tuple[Setting, ...]
    estimate: tuple[Phase, ...] = ()


class OfficialSearchCost(SearchCostMeter):
    def __init__(
        self,
        *,
        plan: SearchPlan,
        data_root: Path,
        device: torch.device,
        cache: Path = Path(".cache") / "official_search",
    ) -> None:
        super().__init__(device=device)
        self.plan = plan
        self.data_root = data_root.resolve()
        self.cache = cache

    def phases(self, *, mode: SearchMode) -> tuple[Phase, ...]:
        if mode is SearchMode.ESTIMATE and self.plan.estimate:
            return self.plan.estimate
        return self.plan.complete

    def settings(self) -> tuple[Setting, ...]:
        repository = self.plan.repository
        return (
            Setting(
                name="search code",
                value=f"official search script of {repository.name}",
                source=repository.url,
            ),
            Setting(
                name="commit", value=repository.commit, source=repository.url
            ),
            *self.plan.settings,
        )

    def source(self) -> Path:
        repository = self.plan.repository
        target = self.cache / repository.name
        if not (target / ".git").exists():
            self.cache.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                ["git", "clone", "--quiet", repository.url, str(target)],
                check=True,
            )
        head = subprocess.run(
            ["git", "-C", str(target), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        if head != repository.commit:
            subprocess.run(
                [
                    "git",
                    "-C",
                    str(target),
                    "checkout",
                    "--quiet",
                    repository.commit,
                ],
                check=True,
            )
        patch = str(PATCHES / repository.patch)
        applied = (
            subprocess.run(
                [
                    "git",
                    "-C",
                    str(target),
                    "apply",
                    "--reverse",
                    "--check",
                    patch,
                ],
                capture_output=True,
                check=False,
            ).returncode
            == 0
        )
        if not applied:
            subprocess.run(
                ["git", "-C", str(target), "apply", "--check", patch],
                capture_output=True,
                check=True,
            )
            subprocess.run(
                ["git", "-C", str(target), "apply", patch],
                capture_output=True,
                check=True,
            )
        return target

    def measure(
        self, *, mode: SearchMode, estimate_steps: int, log: Path
    ) -> SearchCostRecord:
        require_idle_gpu(self.device)
        directory = self.source() / self.plan.repository.directory
        phases = self.phases(mode=mode)
        segments = [
            segment
            for phase in phases
            for segment in self.run_phase(
                phase=phase,
                directory=directory,
                path=self.log_path(phase=phase, phases=phases, log=log),
                mode=mode,
                steps=phase.estimate_steps or estimate_steps,
            )
        ]
        return SearchCostRecord.from_segments(
            method=self.plan.method,
            mode=mode,
            gpu=gpu_name(self.device),
            segments=segments,
            settings=self.settings(),
        )

    def read(
        self,
        *,
        mode: SearchMode,
        logs: Sequence[Path],
        measured: Sequence[int],
        walls: Sequence[float] = (),
    ) -> SearchCostRecord:
        phases = self.phases(mode=mode)
        if not (len(logs) == len(phases) == len(measured)):
            message = (
                f"{len(phases)} phases, {len(logs)} logs, "
                f"{len(measured)} counts"
            )
            raise ValueError(message)
        segments = [
            segment
            for phase, path, count, wall in zip(
                phases,
                logs,
                measured,
                list(walls) or [0.0] * len(phases),
                strict=True,
            )
            for segment in self.read_phase(
                phase=phase,
                text=path.read_text(encoding="utf-8"),
                mode=mode,
                wall=wall,
                measured=count,
            )
        ]
        return SearchCostRecord.from_segments(
            method=self.plan.method,
            mode=mode,
            gpu=gpu_name(self.device),
            segments=segments,
            settings=self.settings(),
        )

    @staticmethod
    def log_path(
        *, phase: Phase, phases: tuple[Phase, ...], log: Path
    ) -> Path:
        if len(phases) == 1:
            return log
        return log.with_name(f"{log.stem}_{phase.name}{log.suffix}")

    def run_phase(
        self,
        *,
        phase: Phase,
        directory: Path,
        path: Path,
        mode: SearchMode,
        steps: int,
    ) -> list[Segment]:
        environment = {
            key: value
            for key, value in os.environ.items()
            if key not in INSTRUMENTED
        }
        command = [
            sys.executable,
            "train_search.py",
            *self.plan.arguments,
            *phase.arguments,
            self.plan.data_argument,
            str(self.data_root),
            "--report_freq",
            str(REPORT_FREQUENCY),
            "--save",
            f"search_cost_{phase.name}",
        ]
        if mode is SearchMode.ESTIMATE:
            environment["MAX_STEPS"] = str(steps)
        environment.update(phase.environment)
        started = time.perf_counter()
        with path.open("w", encoding="utf-8") as handle:
            subprocess.run(
                command,
                cwd=directory,
                env=environment,
                stdout=handle,
                stderr=subprocess.STDOUT,
                check=True,
            )
        return self.read_phase(
            phase=phase,
            text=path.read_text(encoding="utf-8"),
            mode=mode,
            wall=time.perf_counter() - started,
            measured=steps,
        )

    @staticmethod
    def read_phase(
        *,
        phase: Phase,
        text: str,
        mode: SearchMode,
        wall: float,
        measured: int,
    ) -> list[Segment]:
        parsed = parse_steps(text, unit=DECIMAL_GB)
        total = sum(phase.iterations)
        if mode is SearchMode.COMPLETE:
            if not parsed:
                message = f"{phase.name}: no timed iteration in the log"
                raise ValueError(message)
            return [
                Segment(
                    name=phase.name,
                    iterations=total,
                    measured_iterations=total,
                    seconds=wall,
                    seconds_per_iteration=wall / total,
                    peak_memory_gb=max(
                        point[2] for points in parsed for point in points
                    ),
                )
            ]
        if len(parsed) != len(phase.iterations):
            message = (
                f"{phase.name}: {len(parsed)} logged stages, "
                f"expected {len(phase.iterations)}"
            )
            raise ValueError(message)
        return [
            estimate_segment(
                name=phase.name
                if len(parsed) == 1
                else f"stage{index}_{phase.name}",
                points=points,
                iterations=iterations,
                measured=measured,
            )
            for index, (points, iterations) in enumerate(
                zip(parsed, phase.iterations, strict=True), start=1
            )
        ]
