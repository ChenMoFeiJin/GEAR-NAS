import os
import re
import subprocess
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from enum import StrEnum
from pathlib import Path
from typing import Self

import torch
from torch import nn

from gear_nas.config import Frozen
from gear_nas.timing import peak_memory_gb

WARMUP = 10
GIB = 2**30
STEP = re.compile(
    r"(?:train|TRAIN Step:) (\d+) .* t ([\d.]+) peak_alloc_GB ([\d.]+)"
)

type Point = tuple[int, float, float]
type Stage = tuple[str, int, bool, Callable[[StepLog], None]]


class SearchCostMethod(StrEnum):
    DARTS = "darts"
    PDARTS = "pdarts"
    ADVRUSH = "advrush"
    ROBNET = "robnet"
    NADAR = "nadar"


class SearchMode(StrEnum):
    COMPLETE = "complete"
    ESTIMATE = "estimate"


class Setting(Frozen):
    name: str
    value: str
    source: str


class Segment(Frozen):
    name: str
    iterations: int
    measured_iterations: int
    seconds: float
    seconds_per_iteration: float
    peak_memory_gb: float
    counted: bool = True


class SearchCostRecord(Frozen):
    method: SearchCostMethod
    mode: SearchMode
    gpu: str
    search_hours: float
    peak_memory_gb: float
    segments: tuple[Segment, ...]
    settings: tuple[Setting, ...]

    @classmethod
    def from_segments(
        cls,
        *,
        method: SearchCostMethod,
        mode: SearchMode,
        gpu: str,
        segments: list[Segment],
        settings: tuple[Setting, ...],
    ) -> Self:
        total = [segment for segment in segments if segment.counted]
        return cls(
            method=method,
            mode=mode,
            gpu=gpu,
            search_hours=sum(segment.seconds for segment in total) / 3600,
            peak_memory_gb=max(segment.peak_memory_gb for segment in total),
            segments=tuple(segments),
            settings=settings,
        )


class BusyGpuError(RuntimeError):
    pass


def gpu_name(device: torch.device) -> str:
    if device.type != "cuda":
        return "cpu"
    return torch.cuda.get_device_name(device)


def require_idle_gpu(device: torch.device) -> None:
    if device.type != "cuda":
        return
    listing = subprocess.run(
        [
            "nvidia-smi",
            "--query-compute-apps=gpu_uuid,pid,process_name",
            "--format=csv,noheader",
        ],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.splitlines()
    mine = str(torch.cuda.get_device_properties(device).uuid)
    users = [
        row
        for row in listing
        if row.split(",")[0].strip().removeprefix("GPU-").lower() == mine
        and row.split(",")[1].strip() != str(os.getpid())
        and "[Not Found]" not in row
    ]
    if users:
        message = (
            f"{gpu_name(device)} is used by {len(users)} other compute "
            "processes; search cost is measured on an idle GPU"
        )
        raise BusyGpuError(message)


def parse_steps(text: str, *, unit: float) -> list[list[Point]]:
    segments: list[list[Point]] = [[]]
    for line in text.splitlines():
        if "param size" in line and segments[-1]:
            segments.append([])
        found = STEP.search(line)
        if found:
            segments[-1].append((
                int(found[1]),
                float(found[2]),
                float(found[3]) * unit / GIB,
            ))
    return [segment for segment in segments if segment]


def estimate_segment(
    *,
    name: str,
    points: list[Point],
    iterations: int,
    measured: int,
    counted: bool = True,
) -> Segment:
    warm = [point for point in points if point[0] >= WARMUP] or points
    (first_step, first_time, _), (last_step, last_time, _) = warm[0], warm[-1]
    if last_step == first_step:
        message = f"segment {name} needs more than {WARMUP} iterations"
        raise ValueError(message)
    rate = (last_time - first_time) / (last_step - first_step)
    return Segment(
        name=name,
        iterations=iterations,
        measured_iterations=measured,
        seconds=rate * iterations,
        seconds_per_iteration=rate,
        peak_memory_gb=max(point[2] for point in points),
        counted=counted,
    )


def parameter_mb(module: nn.Module) -> float:
    return sum(parameter.numel() for parameter in module.parameters()) / 1e6


class StepLog:
    def __init__(self, *, path: Path, device: torch.device) -> None:
        self.handle = path.open("w", encoding="utf-8")
        self.device = device
        self.points: list[Point] = []
        self.started = 0.0

    def begin(self, *, name: str, params_mb: float) -> None:
        torch.cuda.synchronize(self.device)
        torch.cuda.reset_peak_memory_stats(self.device)
        self.handle.write(f"segment {name}\nparam size = {params_mb:f}MB\n")
        self.points = []
        self.started = time.time()

    def step(self, *, loss: float, accuracy: float) -> None:
        torch.cuda.synchronize(self.device)
        now = time.time()
        peak = peak_memory_gb(self.device)
        step = len(self.points)
        self.points.append((step, now, peak))
        self.handle.write(
            f"train {step:03d} {loss:e} {accuracy:f} "
            f"t {now:.3f} peak_alloc_GB {peak:.3f}\n"
        )

    def end(
        self,
        *,
        name: str,
        iterations: int,
        measured: int,
        counted: bool,
        mode: SearchMode,
    ) -> Segment:
        if mode is SearchMode.ESTIMATE:
            return estimate_segment(
                name=name,
                points=self.points,
                iterations=iterations,
                measured=measured,
                counted=counted,
            )
        seconds = time.time() - self.started
        return Segment(
            name=name,
            iterations=iterations,
            measured_iterations=measured,
            seconds=seconds,
            seconds_per_iteration=seconds / measured,
            peak_memory_gb=max(point[2] for point in self.points),
            counted=counted,
        )

    def close(self) -> None:
        self.handle.close()


class SearchCostMeter(ABC):
    def __init__(self, *, device: torch.device) -> None:
        self.device = device

    @abstractmethod
    def measure(
        self, *, mode: SearchMode, estimate_steps: int, log: Path
    ) -> SearchCostRecord: ...


class WorkloadSearchCost(SearchCostMeter):
    @property
    @abstractmethod
    def method(self) -> SearchCostMethod: ...

    @abstractmethod
    def stages(self) -> tuple[Stage, ...]: ...

    @property
    @abstractmethod
    def settings(self) -> tuple[Setting, ...]: ...

    @abstractmethod
    def params_mb(self) -> float: ...

    def measure(
        self, *, mode: SearchMode, estimate_steps: int, log: Path
    ) -> SearchCostRecord:
        require_idle_gpu(self.device)
        steps = StepLog(path=log, device=self.device)
        try:
            segments = self.run_stages(
                steps=steps, mode=mode, estimate=estimate_steps
            )
        finally:
            steps.close()
        return SearchCostRecord.from_segments(
            method=self.method,
            mode=mode,
            gpu=gpu_name(self.device),
            segments=segments,
            settings=self.settings,
        )

    def run_stages(
        self, *, steps: StepLog, mode: SearchMode, estimate: int
    ) -> list[Segment]:
        segments = []
        for name, iterations, counted, stage in self.stages():
            if not counted and mode is SearchMode.COMPLETE:
                continue
            measured = iterations if mode is SearchMode.COMPLETE else estimate
            steps.begin(name=name, params_mb=self.params_mb())
            for _ in range(measured):
                stage(steps)
            segments.append(
                steps.end(
                    name=name,
                    iterations=iterations,
                    measured=measured,
                    counted=counted,
                    mode=mode,
                )
            )
        return segments

    def read(self, *, text: str) -> list[Segment]:
        parsed = parse_steps(text, unit=GIB)
        stages = self.stages()
        if len(parsed) != len(stages):
            message = f"{len(parsed)} logged stages, expected {len(stages)}"
            raise ValueError(message)
        return [
            estimate_segment(
                name=name,
                points=points,
                iterations=iterations,
                measured=points[-1][0] + 1,
                counted=counted,
            )
            for (name, iterations, counted, _), points in zip(
                stages, parsed, strict=True
            )
        ]
