"""Отчёты о прогоне тестовых сценариев."""

from __future__ import annotations

import json
import statistics
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional


class StepStatus(str, Enum):
    PASSED = "passed"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass
class StepReport:
    index: int
    action: str
    status: StepStatus
    message: str = ""
    duration_sec: float = 0.0
    screenshot: Optional[str] = None
    details: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ScenarioReport:
    name: str
    started_at: str
    finished_at: str
    passed: bool
    iteration: int = 1
    steps: List[StepReport] = field(default_factory=list)
    metrics: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["steps"] = [
            {**asdict(s), "status": s.status.value} for s in self.steps
        ]
        return data


@dataclass
class MetricSummary:
    name: str
    times_sec: List[float]
    avg_sec: float
    min_sec: float
    max_sec: float
    median_sec: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class BenchmarkReport:
    """Сводный отчёт при repeat > 1."""

    name: str
    repeat: int
    started_at: str
    finished_at: str
    passed: bool
    runs: List[ScenarioReport] = field(default_factory=list)
    metrics_summary: Dict[str, MetricSummary] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "repeat": self.repeat,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "passed": self.passed,
            "runs": [r.to_dict() for r in self.runs],
            "metrics_summary": {
                k: v.to_dict() for k, v in self.metrics_summary.items()
            },
        }


class ReportWriter:
    def __init__(self, output_dir: Path) -> None:
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def save_json(self, report: ScenarioReport | BenchmarkReport) -> Path:
        started = report.started_at.replace(":", "-")
        suffix = ""
        if isinstance(report, BenchmarkReport):
            suffix = f"_x{report.repeat}"
        elif report.iteration > 1:
            suffix = f"_iter{report.iteration}"
        path = self.output_dir / f"{report.name}{suffix}_{started}.json"
        data = report.to_dict() if isinstance(report, BenchmarkReport) else report.to_dict()
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        return path

    @staticmethod
    def timestamp() -> str:
        return datetime.now(timezone.utc).isoformat()

    @staticmethod
    def summarize_metrics(runs: List[ScenarioReport]) -> Dict[str, MetricSummary]:
        """Агрегировать метрики загрузки по всем итерациям."""
        collected: Dict[str, List[float]] = {}
        for run in runs:
            for name, value in run.metrics.items():
                collected.setdefault(name, []).append(value)

        summary: Dict[str, MetricSummary] = {}
        for name, times in collected.items():
            summary[name] = MetricSummary(
                name=name,
                times_sec=times,
                avg_sec=statistics.mean(times),
                min_sec=min(times),
                max_sec=max(times),
                median_sec=statistics.median(times),
            )
        return summary
