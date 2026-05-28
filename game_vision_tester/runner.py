"""Исполнитель YAML-сценариев автотестирования."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import yaml

from game_vision_tester.capture import Region, ScreenCapture
from game_vision_tester.input_controller import GameInputController, MouseSettings
from game_vision_tester.matcher import MatchResult, TemplateMatcher
from game_vision_tester.video_recorder import SessionVideoRecorder
from game_vision_tester.report import (
    BenchmarkReport,
    ReportWriter,
    ScenarioReport,
    StepReport,
    StepStatus,
)


class ScenarioRunner:
    """Запускает шаги: ожидание шаблона, клик, проверки, паузы."""

    def __init__(
        self,
        scenario_path: Path,
        templates_dir: Path,
        reports_dir: Path,
        record_video: bool = False,
    ) -> None:
        self.scenario_path = scenario_path
        self.templates_dir = templates_dir
        self.reports_dir = reports_dir
        self.config = self._load_config(scenario_path)
        self.matcher = TemplateMatcher()
        self.reporter = ReportWriter(reports_dir)

        capture_cfg = self.config.get("capture", {})
        region = self._parse_region(capture_cfg.get("region"))
        self.capture = ScreenCapture(
            output_idx=int(capture_cfg.get("monitor", 0)),
            region=region,
            target_fps=int(capture_cfg.get("fps", 60)),
        )
        mouse_cfg = self.config.get("mouse", {})
        self.input = GameInputController(
            region_offset=self.capture.region_offset,
            settings=MouseSettings(
                num_points=int(mouse_cfg.get("num_points", 100)),
                jitter_amplitude=float(mouse_cfg.get("jitter_amplitude", 0.3)),
                speed_factor=float(mouse_cfg.get("speed_factor", 1.0)),
                straight=bool(mouse_cfg.get("straight", False)),
            ),
        )
        self._template_cache: Dict[str, Any] = {}
        self._load_timer_start: Optional[float] = None
        self._load_metric_name: Optional[str] = None
        self._run_metrics: Dict[str, float] = {}
        self._video: Optional[SessionVideoRecorder] = None
        self._record_video = record_video or bool(self.config.get("record_video", False))
        self._video_fps = float(self.config.get("video_fps", 10))
        self._video_max_width = self.config.get("video_max_width", 1920)
        if self._video_max_width is not None:
            self._video_max_width = int(self._video_max_width)
        self._video_realtime = bool(self.config.get("video_realtime", True))
        self._video_remux = bool(self.config.get("video_remux_fps", True))
        self._verbose = bool(self.config.get("verbose", True))
        self._video_overlay: Dict[str, Any] = {
            "template_name": "",
            "match": None,
            "search_region": None,
            "lines": [],
        }
        self._video_overlay_lock = threading.Lock()
        self._video_sampler_stop: Optional[threading.Event] = None
        self._video_sampler_thread: Optional[threading.Thread] = None

    @staticmethod
    def _load_config(path: Path) -> Dict[str, Any]:
        with path.open(encoding="utf-8") as f:
            return yaml.safe_load(f)

    @staticmethod
    def _parse_region(value: Any) -> Optional[Region]:
        if value is None:
            return None
        if isinstance(value, (list, tuple)) and len(value) == 4:
            return tuple(int(v) for v in value)
        raise ValueError("region должен быть null или [left, top, right, bottom]")

    def _resolve_search_region(self, step: Dict[str, Any], key: str = "region") -> Optional[Region]:
        """region в шаге: координаты [l,t,r,b] или имя из blocks.regions / regions."""
        value = step.get(key)
        if value is None:
            return None
        if isinstance(value, str):
            regions = self.config.get("regions", {})
            if value not in regions:
                raise ValueError(
                    f"Неизвестная область '{value}'. Задайте regions.{value} в YAML."
                )
            return self._parse_region(regions[value])
        return self._parse_region(value)

    def _resolve_template(self, name: str) -> Path:
        path = self.templates_dir / name
        if not path.exists():
            raise FileNotFoundError(f"Шаблон не найден: {path}")
        return path

    def _get_template(self, name: str):
        if name not in self._template_cache:
            self._template_cache[name] = self.matcher.load_template(
                self._resolve_template(name)
            )
        return self._template_cache[name]

    @staticmethod
    def _resolve_template_names(
        step: Dict[str, Any],
        template_key: str = "template",
        alternatives_key: str = "alternatives",
    ) -> List[str]:
        """
        Список шаблонов для поиска по порядку: первый найденный — используется.

        Варианты в YAML:
          template: a.png
          alternatives: [b.png, c.png]

          templates: [a.png, b.png]   # только для template_key == "template"

          template: [a.png, b.png]   # список вместо одного файла
        """
        names: List[str] = []

        if template_key == "template":
            raw_list = step.get("templates")
            if isinstance(raw_list, list):
                names.extend(str(x) for x in raw_list if x)
            elif raw_list:
                names.append(str(raw_list))

        if not names:
            raw = step.get(template_key, "")
            if isinstance(raw, list):
                names.extend(str(x) for x in raw if x)
            elif raw:
                names.append(str(raw))

        alts = step.get(alternatives_key, [])
        if isinstance(alts, str):
            alts = [alts]
        elif not isinstance(alts, list):
            alts = []
        for alt in alts:
            s = str(alt)
            if s and s not in names:
                names.append(s)

        return names

    def _grab_frame(self):
        self.capture.start()
        frame = self.capture.get_latest_frame()
        if frame is None:
            frame = self.capture.grab()
        return frame

    def _screen_region_to_frame_bounds(
        self, region: Region, frame_shape: tuple
    ) -> Optional[Tuple[int, int, int, int]]:
        """Экранный region → (x1, y1, x2, y2) внутри кадра для вырезки."""
        cap_l, cap_t = self.capture.region_offset
        left, top, right, bottom = region
        h, w = frame_shape[0], frame_shape[1]
        x1 = max(0, min(w, left - cap_l))
        y1 = max(0, min(h, top - cap_t))
        x2 = max(0, min(w, right - cap_l))
        y2 = max(0, min(h, bottom - cap_t))
        if x2 <= x1 or y2 <= y1:
            return None
        return (x1, y1, x2, y2)

    def _find_match(
        self,
        frame,
        template,
        threshold: float,
        search_region: Optional[Region] = None,
    ) -> Optional[MatchResult]:
        """Поиск шаблона; search_region — экранные координаты области поиска."""
        if frame is None:
            return None

        search_frame = frame
        offset_x, offset_y = 0, 0
        if search_region is not None:
            bounds = self._screen_region_to_frame_bounds(search_region, frame.shape)
            if bounds is None:
                return None
            x1, y1, x2, y2 = bounds
            search_frame = frame[y1:y2, x1:x2]
            offset_x, offset_y = x1, y1

        match = self.matcher.find_best(search_frame, template, threshold)
        if match is None:
            return None

        return MatchResult(
            confidence=match.confidence,
            top_left=(match.top_left[0] + offset_x, match.top_left[1] + offset_y),
            bottom_right=(
                match.bottom_right[0] + offset_x,
                match.bottom_right[1] + offset_y,
            ),
            center=(match.center[0] + offset_x, match.center[1] + offset_y),
            template_size=match.template_size,
        )

    def _annotate_frame(
        self,
        frame,
        template_name: str = "",
        match: Optional[MatchResult] = None,
        search_region: Optional[Region] = None,
        lines: Optional[List[str]] = None,
    ):
        if frame is None:
            return None
        out = self._draw_search_region(frame, search_region)
        if match is not None and template_name:
            out = self.matcher.draw_match(out, match, template_name)
        if lines:
            y = 26
            for line in lines:
                cv2.putText(
                    out,
                    line,
                    (12, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
                y += 26
        return out

    def _record_frame(
        self,
        frame,
        template_name: str = "",
        match: Optional[MatchResult] = None,
        search_region: Optional[Region] = None,
        lines: Optional[List[str]] = None,
    ) -> None:
        """Обновляет подписи на видео; кадры пишет фоновый поток."""
        if self._video is None:
            return
        with self._video_overlay_lock:
            self._video_overlay = {
                "template_name": template_name,
                "match": match,
                "search_region": search_region,
                "lines": list(lines) if lines else [],
            }

    def _video_sampler_loop(self) -> None:
        interval = 1.0 / self._video_fps
        stop = self._video_sampler_stop
        while stop is not None and not stop.is_set():
            if self._video is None:
                break
            frame = self._grab_frame()
            if frame is not None:
                with self._video_overlay_lock:
                    overlay = {
                        "template_name": self._video_overlay.get("template_name", ""),
                        "match": self._video_overlay.get("match"),
                        "search_region": self._video_overlay.get("search_region"),
                        "lines": list(self._video_overlay.get("lines") or []),
                    }
                annotated = self._annotate_frame(frame, **overlay)
                if annotated is not None:
                    self._video.write(annotated)
            if stop.wait(interval):
                break

    def _wait_for_match(
        self,
        template_names: Union[str, Sequence[str]],
        timeout: float,
        threshold: float,
        poll_interval: float,
        search_region: Optional[Region] = None,
        load_start: Optional[float] = None,
    ) -> Tuple[Optional[Any], Optional[MatchResult], str]:
        if isinstance(template_names, str):
            names = [template_names] if template_names else []
        else:
            names = [str(n) for n in template_names if n]

        if not names:
            return None, None, ""

        loaded = [(name, self._get_template(name)) for name in names]
        label = " | ".join(names)
        deadline = time.monotonic() + timeout
        last_frame = None
        while time.monotonic() < deadline:
            last_frame = self._grab_frame()
            if last_frame is not None:
                best_peek: Optional[MatchResult] = None
                best_peek_name = names[0]
                for name, template in loaded:
                    match = self._find_match(
                        last_frame, template, threshold, search_region
                    )
                    peek = self._find_match(
                        last_frame, template, 0.0, search_region
                    )
                    if peek is not None and (
                        best_peek is None or peek.confidence > best_peek.confidence
                    ):
                        best_peek = peek
                        best_peek_name = name
                    if match is not None:
                        extra: List[str] = [
                            f"Найден: {name}",
                            f"Варианты: {label}",
                        ]
                        if load_start is not None:
                            extra.append(
                                f"Прошло: {time.monotonic() - load_start:.1f} с"
                            )
                        self._record_frame(
                            last_frame, name, match, search_region, extra
                        )
                        return last_frame, match, name

                extra = [f"Ожидание: {label}"]
                if load_start is not None:
                    extra.append(f"Прошло: {time.monotonic() - load_start:.1f} с")
                if best_peek is not None:
                    extra.append(
                        f"Лучшее ({best_peek_name}): "
                        f"{best_peek.confidence:.3f} (порог {threshold})"
                    )
                self._record_frame(
                    last_frame,
                    best_peek_name,
                    best_peek,
                    search_region,
                    extra,
                )
            time.sleep(poll_interval)
        return last_frame, None, ""

    def _draw_search_region(self, frame, search_region: Optional[Region]):
        if frame is None or search_region is None:
            return frame
        bounds = self._screen_region_to_frame_bounds(search_region, frame.shape)
        if bounds is None:
            return frame
        out = frame.copy()
        x1, y1, x2, y2 = bounds
        cv2.rectangle(out, (x1, y1), (x2, y2), (255, 128, 0), 2)
        return out

    def _save_screenshot(
        self,
        frame,
        match: Optional[MatchResult],
        template_name: str,
        tag: str,
        search_region: Optional[Region] = None,
        *,
        subdir: str = "failures",
    ) -> Optional[str]:
        if frame is None:
            return None
        out_dir = self.reports_dir / "screenshots" / subdir
        out_dir.mkdir(parents=True, exist_ok=True)
        out = self._draw_search_region(frame, search_region)
        if match is not None and template_name:
            out = self.matcher.draw_match(out, match, template_name)
        filename = f"{tag}_{int(time.time() * 1000)}.png"
        path = out_dir / filename
        cv2.imwrite(str(path), out)
        return str(path.relative_to(self.reports_dir.parent))

    def _save_failure_screenshot(self, frame, match, template_name, tag, search_region=None):
        return self._save_screenshot(
            frame, match, template_name, tag, search_region, subdir="failures"
        )

    def _log(self, message: str) -> None:
        if self._verbose:
            print(message, flush=True)

    def _describe_step(self, step: Dict[str, Any]) -> str:
        action = str(step.get("action", "?")).lower()

        if action == "drag":
            fr = step.get("from_template") or step.get("from", "?")
            to = step.get("to_template") or step.get("to", "?")
            return f"drag: {fr} → {to}"

        if action == "hotkey":
            keys = step.get("keys", [])
            return f"hotkey: {'+'.join(str(k) for k in keys)}"

        if action == "press":
            return f"press: {step.get('key', '')}"

        if action == "type":
            text = str(step.get("text", ""))
            preview = text if len(text) <= 40 else text[:37] + "..."
            return f'type: "{preview}"'

        if action == "delay":
            return f"delay: {step.get('seconds', 1)} с"

        if action == "measure_load":
            metric = step.get("name", "")
            names = self._resolve_template_names(step)
            tpl = " | ".join(names) if names else "?"
            if metric:
                return f"measure_load [{metric}] → {tpl}"
            return f"measure_load → {tpl}"

        names = self._resolve_template_names(step)
        line = action
        if names:
            line += f" → {' | '.join(names)}"
        region = step.get("region")
        if region is not None:
            line += f" @ {region}"
        timer = step.get("start_load_timer")
        if timer is not None:
            line += f" [таймер: {timer}]"
        return line

    def _print_run_header(
        self,
        name: str,
        iteration: int,
        total_iterations: int,
        total_steps: int,
    ) -> None:
        self._log("")
        self._log("=" * 52)
        self._log(f"Сценарий: {name}")
        self._log(f"Файл: {self.scenario_path}")
        if total_iterations > 1:
            self._log(f"Итерация: {iteration}/{total_iterations}")
        self._log(f"Шагов в сценарии: {total_steps}")
        self._log("=" * 52)

    def _print_step_plan(self, steps: List[Dict[str, Any]]) -> None:
        self._log("\nПлан шагов:")
        for index, step in enumerate(steps, start=1):
            self._log(f"  {index:2}. {self._describe_step(step)}")
        self._log("")

    def _print_step_start(self, index: int, total: int, step: Dict[str, Any]) -> None:
        self._log(f"[{index}/{total}] ▶ {self._describe_step(step)}")

    def _print_step_result(self, index: int, total: int, step_report: StepReport) -> None:
        mark = "OK" if step_report.status == StepStatus.PASSED else "FAIL"
        self._log(
            f"[{index}/{total}] {mark}  {step_report.message} "
            f"({step_report.duration_sec:.1f} с)"
        )
        if step_report.screenshot:
            self._log(f"         скриншот: {step_report.screenshot}")

    def _print_run_footer(self, report: ScenarioReport) -> None:
        status = "PASSED" if report.passed else "FAILED"
        self._log(f"\nИтог: {status}")
        if report.metrics:
            self._log("Метрики прогона:")
            for name, sec in report.metrics.items():
                self._log(f"  {name}: {sec:.2f} с")

    def run(self, repeat: Optional[int] = None) -> ScenarioReport | BenchmarkReport:
        name = self.config.get("name", self.scenario_path.stem)
        total = repeat if repeat is not None else int(self.config.get("repeat", 1))
        total = max(1, total)
        between_delay = float(self.config.get("between_iterations_delay", 2.0))
        stop_on_failure = bool(self.config.get("stop_on_failure", total == 1))

        self._log(f"\nЗапуск: {self.scenario_path.name}")
        if total > 1:
            self._log(f"Повторений: {total}")

        try:
            if total == 1:
                report = self._run_once(name, iteration=1, total_iterations=1)
                self.reporter.save_json(report)
                return report

            benchmark = BenchmarkReport(
                name=name,
                repeat=total,
                started_at=ReportWriter.timestamp(),
                finished_at="",
                passed=True,
            )
            for i in range(1, total + 1):
                run_report = self._run_once(name, iteration=i, total_iterations=total)
                benchmark.runs.append(run_report)
                if not run_report.passed:
                    benchmark.passed = False
                    if stop_on_failure:
                        self._log(f"Остановка: итерация {i} завершилась с ошибкой.")
                        break
                if i < total:
                    time.sleep(between_delay)

            benchmark.metrics_summary = ReportWriter.summarize_metrics(benchmark.runs)
            benchmark.finished_at = ReportWriter.timestamp()
            path = self.reporter.save_json(benchmark)
            self._print_benchmark_summary(benchmark, path)
            return benchmark
        finally:
            self.capture.release()

    def _start_video(self, name: str, iteration: int) -> None:
        if not self._record_video:
            return
        ts = ReportWriter.timestamp().replace(":", "-")
        path = self.reports_dir / "videos" / f"{name}_iter{iteration}_{ts}.mp4"
        self._video = SessionVideoRecorder(
            path,
            fps=self._video_fps,
            max_width=self._video_max_width,
            realtime=self._video_realtime,
        )
        with self._video_overlay_lock:
            self._video_overlay = {
                "template_name": "",
                "match": None,
                "search_region": None,
                "lines": ["Запись видео..."],
            }
        self._video_sampler_stop = threading.Event()
        self._video_sampler_thread = threading.Thread(
            target=self._video_sampler_loop,
            name="gvt-video-sampler",
            daemon=True,
        )
        self._video_sampler_thread.start()

    def _stop_video(self) -> Optional[str]:
        if self._video is None:
            return None
        if self._video_sampler_stop is not None:
            self._video_sampler_stop.set()
        if self._video_sampler_thread is not None:
            self._video_sampler_thread.join(timeout=10.0)
            self._video_sampler_thread = None
            self._video_sampler_stop = None
        path = self._video.close(remux_fps=self._video_remux)
        self._video = None
        if path is not None:
            rel = str(path.relative_to(self.reports_dir.parent))
            print(f"Видео отчёта: {rel}")
            return rel
        return None

    def _run_once(
        self,
        name: str,
        iteration: int,
        total_iterations: int = 1,
    ) -> ScenarioReport:
        self._load_timer_start = None
        self._load_metric_name = None
        self._run_metrics = {}
        self._start_video(name, iteration)
        video_path: Optional[str] = None

        report = ScenarioReport(
            name=name,
            started_at=ReportWriter.timestamp(),
            finished_at="",
            passed=True,
            iteration=iteration,
        )
        steps: List[Dict[str, Any]] = self.config.get("steps", [])
        total_steps = len(steps)
        default_threshold = float(self.config.get("threshold", 0.85))
        default_timeout = float(self.config.get("timeout", 10))
        poll_interval = float(self.config.get("poll_interval", 0.1))

        show_plan = iteration == 1 or total_iterations == 1
        if self._verbose:
            self._print_run_header(name, iteration, total_iterations, total_steps)
            if show_plan:
                self._print_step_plan(steps)

        try:
            for index, step in enumerate(steps, start=1):
                if self._verbose:
                    self._print_step_start(index, total_steps, step)
                step_report = self._run_step(
                    index, step, default_threshold, default_timeout, poll_interval
                )
                if self._verbose:
                    self._print_step_result(index, total_steps, step_report)
                report.steps.append(step_report)
                if step_report.status == StepStatus.FAILED:
                    report.passed = False
                    break
        finally:
            video_path = self._stop_video()
            if int(self.config.get("repeat", 1)) <= 1:
                self.capture.release()

        report.metrics = dict(self._run_metrics)
        report.finished_at = ReportWriter.timestamp()
        if self._verbose:
            self._print_run_footer(report)
        if video_path:
            report.steps.append(
                StepReport(
                    index=len(report.steps) + 1,
                    action="video",
                    status=StepStatus.PASSED,
                    message=f"Видео: {video_path}",
                    details={"path": video_path},
                )
            )
        return report

    @staticmethod
    def _print_benchmark_summary(benchmark: BenchmarkReport, path: Path) -> None:
        print(f"\nСводный отчёт: {path}")
        print(f"Итераций: {len(benchmark.runs)}/{benchmark.repeat}")
        print(f"Результат: {'PASSED' if benchmark.passed else 'FAILED'}")
        for name, summary in benchmark.metrics_summary.items():
            print(f"\n  [{name}] загрузка (сек):")
            print(f"    замеры: {[round(t, 2) for t in summary.times_sec]}")
            print(
                f"    avg={summary.avg_sec:.2f}  "
                f"min={summary.min_sec:.2f}  "
                f"max={summary.max_sec:.2f}  "
                f"median={summary.median_sec:.2f}"
            )

    def _run_step(
        self,
        index: int,
        step: Dict[str, Any],
        default_threshold: float,
        default_timeout: float,
        poll_interval: float,
    ) -> StepReport:
        action = step.get("action", "").lower()
        template_names = self._resolve_template_names(step)
        template_label = " | ".join(template_names) if template_names else "-"
        threshold = float(step.get("threshold", default_threshold))
        timeout = float(step.get("timeout", default_timeout))
        # Область поиска шаблона в экранных координатах [left, top, right, bottom].
        # Только для этого шага; следующий шаг снова ищет по всему кадру.
        search_region = self._resolve_search_region(step)
        started = time.monotonic()
        step_lines = [
            f"Шаг #{index}: {action}",
            f"Шаблон: {template_label}",
        ]
        if self._video is not None:
            frame = self._grab_frame()
            self._record_frame(
                frame, template_names[0] if template_names else "", None, search_region, step_lines
            )

        try:
            if action == "delay":
                seconds = float(step.get("seconds", 1))
                time.sleep(seconds)
                return self._step_ok(index, action, started, f"Пауза {seconds} с")

            if action == "drag":
                from_template = step.get("from_template") or step.get("from")
                to_template = step.get("to_template") or step.get("to")
                if not from_template or not to_template:
                    return self._step_fail(
                        index,
                        action,
                        started,
                        "drag требует поля from_template/to_template (или from/to)",
                    )

                from_offset = step.get("from_offset", [0, 0])
                to_offset = step.get("to_offset", [0, 0])
                hold_seconds = float(step.get("hold_seconds", 0.05))

                from_region = (
                    self._resolve_search_region(step, "from_region") or search_region
                )
                to_region = (
                    self._resolve_search_region(step, "to_region") or search_region
                )
                from_names = self._resolve_template_names(
                    {
                        "template": from_template,
                        "alternatives": step.get("from_alternatives", []),
                    }
                )
                to_names = self._resolve_template_names(
                    {
                        "template": to_template,
                        "alternatives": step.get("to_alternatives", []),
                    }
                )

                frame_a, match_a, matched_from = self._wait_for_match(
                    from_names or [str(from_template)],
                    timeout,
                    threshold,
                    poll_interval,
                    from_region,
                )
                if match_a is None:
                    from_label = " | ".join(from_names) if from_names else str(from_template)
                    shot = self._save_failure_screenshot(
                        frame_a, None, from_label, "fail_drag_from"
                    )
                    return self._step_fail(
                        index,
                        action,
                        started,
                        f"drag: источник '{from_label}' не найден",
                        shot,
                    )

                frame_b, match_b, matched_to = self._wait_for_match(
                    to_names or [str(to_template)],
                    timeout,
                    threshold,
                    poll_interval,
                    to_region,
                )
                if match_b is None:
                    to_label = " | ".join(to_names) if to_names else str(to_template)
                    shot = self._save_failure_screenshot(
                        frame_b, None, to_label, "fail_drag_to"
                    )
                    return self._step_fail(
                        index,
                        action,
                        started,
                        f"drag: цель '{to_label}' не найдена",
                        shot,
                    )

                sx = match_a.center[0] + int(from_offset[0])
                sy = match_a.center[1] + int(from_offset[1])
                tx = match_b.center[0] + int(to_offset[0])
                ty = match_b.center[1] + int(to_offset[1])

                # Перетаскивание: подвести к источнику, зажать ЛКМ и довести до цели.
                # HumanMoveMouse предоставляет drag(start, end), но нам нужно стартовать
                # из конкретной точки (в регионе захвата), поэтому делаем так:
                self.input.move_to(sx, sy)
                time.sleep(hold_seconds)
                self.input.drag_to(tx, ty)

                return self._step_ok(
                    index,
                    action,
                    started,
                    f"Перетаскивание {matched_from} -> {matched_to}",
                    {"from": [sx, sy], "to": [tx, ty]},
                )

            if action == "hotkey":
                keys = step.get("keys")
                if not keys or not isinstance(keys, list):
                    return self._step_fail(
                        index,
                        action,
                        started,
                        "hotkey требует keys: [\"ctrl\", \"c\"] или [\"enter\"]",
                    )
                self.input.hotkey(*[str(k) for k in keys])
                return self._step_ok(index, action, started, f"Нажато: {'+'.join(keys)}")

            if action == "type":
                text = step.get("text", "")
                interval = float(step.get("interval", 0.0))
                self.input.type_text(str(text), interval=interval)
                return self._step_ok(index, action, started, "Текст введён")

            if action == "press":
                key = step.get("key")
                if not key:
                    return self._step_fail(index, action, started, "press требует key")
                if step.get("release_modifiers", False):
                    self.input.release_modifiers()
                delay = float(step.get("delay", 0.1))
                if delay > 0:
                    time.sleep(delay)
                presses = int(step.get("presses", 1))
                self.input.press(str(key), presses=presses)
                return self._step_ok(index, action, started, f"Нажато: {key}")

            if action == "ctrl_click":
                if not template_names:
                    return self._step_fail(
                        index, action, started, "ctrl_click требует template"
                    )
                frame, match, matched = self._wait_for_match(
                    template_names,
                    timeout,
                    threshold,
                    poll_interval,
                    search_region,
                )
                if match is None:
                    shot = self._save_failure_screenshot(
                        frame, None, template_label, "fail_ctrl_click", search_region
                    )
                    return self._step_fail(
                        index,
                        action,
                        started,
                        f"Ctrl+клик: ни один шаблон не найден ({template_label})",
                        shot,
                    )
                offset = step.get("offset", [0, 0])
                cx = match.center[0] + int(offset[0])
                cy = match.center[1] + int(offset[1])
                self.input.ctrl_click_at(cx, cy)
                region_note = f" region={list(search_region)}" if search_region else ""
                self._record_frame(
                    frame,
                    matched,
                    match,
                    search_region,
                    step_lines + [f"OK Ctrl+клик ({match.confidence:.3f})"],
                )
                return self._step_ok(
                    index,
                    action,
                    started,
                    f"Ctrl+клик по {matched} в ({cx}, {cy}){region_note}",
                    {
                        "confidence": match.confidence,
                        "click": [cx, cy],
                        "region": list(search_region) if search_region else None,
                    },
                )

            if action in ("wait_for", "wait_visible"):
                if not template_names:
                    return self._step_fail(
                        index, action, started, "wait_for требует template"
                    )
                frame, match, matched = self._wait_for_match(
                    template_names,
                    timeout,
                    threshold,
                    poll_interval,
                    search_region,
                )
                if match is None:
                    shot = self._save_failure_screenshot(
                        frame, None, template_label, "fail_wait", search_region
                    )
                    return self._step_fail(
                        index,
                        action,
                        started,
                        f"Шаблоны не найдены за {timeout} с ({template_label})",
                        shot,
                    )
                return self._step_ok(
                    index,
                    action,
                    started,
                    f"Найден {matched} ({match.confidence:.3f})",
                    {
                        "confidence": match.confidence,
                        "center": match.center,
                        "matched_template": matched,
                    },
                )

            if action == "measure_load":
                metric_name = str(
                    step.get("name")
                    or self._load_metric_name
                    or (template_names[0] if template_names else "")
                )
                load_start = self._load_timer_start if self._load_timer_start is not None else started

                if not template_names:
                    return self._step_fail(
                        index, action, started, "measure_load требует template"
                    )
                frame, match, matched = self._wait_for_match(
                    template_names,
                    timeout,
                    threshold,
                    poll_interval,
                    search_region,
                    load_start=load_start,
                )
                load_time = time.monotonic() - load_start

                if match is None:
                    shot = self._save_failure_screenshot(
                        frame, None, template_label, "fail_load", search_region
                    )
                    return self._step_fail(
                        index,
                        action,
                        started,
                        f"Загрузка не завершилась за {timeout} с (метрика '{metric_name}')",
                        shot,
                    )

                self._run_metrics[metric_name] = load_time
                self._load_timer_start = None
                self._load_metric_name = None

                self._record_frame(
                    frame,
                    matched,
                    match,
                    search_region,
                    step_lines + [f"Загрузка {load_time:.2f} с"],
                )
                return self._step_ok(
                    index,
                    action,
                    started,
                    f"Загрузка '{metric_name}': {load_time:.2f} с (якорь {matched})",
                    {
                        "metric": metric_name,
                        "load_time_sec": round(load_time, 3),
                        "confidence": match.confidence,
                        "matched_template": matched,
                    },
                )

            if action == "click":
                if not template_names:
                    return self._step_fail(
                        index, action, started, "click требует template"
                    )
                frame, match, matched = self._wait_for_match(
                    template_names,
                    timeout,
                    threshold,
                    poll_interval,
                    search_region,
                )
                if match is None:
                    shot = self._save_failure_screenshot(
                        frame, None, template_label, "fail_click", search_region
                    )
                    return self._step_fail(
                        index,
                        action,
                        started,
                        f"Не удалось кликнуть: шаблоны не найдены ({template_label})",
                        shot,
                    )
                offset = step.get("offset", [0, 0])
                cx = match.center[0] + int(offset[0])
                cy = match.center[1] + int(offset[1])
                button = step.get("button", "left").lower()
                if button == "right":
                    self.input.right_click_at(cx, cy)
                elif button == "double":
                    self.input.double_click_at(cx, cy)
                else:
                    self.input.click_at(cx, cy)

                timer_name = step.get("start_load_timer")
                if timer_name is not None:
                    self._load_timer_start = time.monotonic()
                    self._load_metric_name = str(timer_name)

                self._record_frame(
                    frame,
                    matched,
                    match,
                    search_region,
                    step_lines + [f"OK клик ({match.confidence:.3f})"],
                )
                details: Dict[str, Any] = {
                    "confidence": match.confidence,
                    "click": [cx, cy],
                    "matched_template": matched,
                }
                if timer_name is not None:
                    details["start_load_timer"] = str(timer_name)
                return self._step_ok(
                    index,
                    action,
                    started,
                    f"Клик по {matched} в ({cx}, {cy})",
                    details,
                )

            if action == "move":
                if not template_names:
                    return self._step_fail(
                        index, action, started, "move требует template"
                    )
                frame, match, matched = self._wait_for_match(
                    template_names,
                    timeout,
                    threshold,
                    poll_interval,
                    search_region,
                )
                if match is None:
                    return self._step_fail(
                        index,
                        action,
                        started,
                        f"Не удалось переместить курсор: ({template_label}) не найден",
                    )
                self.input.move_to(*match.center)
                return self._step_ok(
                    index,
                    action,
                    started,
                    f"Курсор перемещён к {matched}",
                    {"center": match.center, "matched_template": matched},
                )

            if action == "assert_visible":
                if not template_names:
                    return self._step_fail(
                        index, action, started, "assert_visible требует template"
                    )
                frame, match, matched = self._wait_for_match(
                    template_names,
                    timeout,
                    threshold,
                    poll_interval,
                    search_region,
                )
                if match is None:
                    shot = self._save_failure_screenshot(
                        frame, None, template_label, "fail_assert", search_region
                    )
                    return self._step_fail(
                        index,
                        action,
                        started,
                        f"Ожидался элемент ({template_label}), но он не виден",
                        shot,
                    )
                return self._step_ok(
                    index,
                    action,
                    started,
                    f"Элемент '{matched}' на экране",
                    {"confidence": match.confidence, "matched_template": matched},
                )

            if action == "assert_not_visible":
                if not template_names:
                    return self._step_fail(
                        index, action, started, "assert_not_visible требует template"
                    )
                frame = self._grab_frame()
                for name in template_names:
                    template = self._get_template(name)
                    match = self._find_match(
                        frame, template, threshold, search_region
                    )
                    if match is not None:
                        shot = self._save_failure_screenshot(
                            frame, match, name, "fail_hidden", search_region
                        )
                        return self._step_fail(
                            index,
                            action,
                            started,
                            f"Элемент '{name}' не должен быть виден "
                            f"(conf={match.confidence:.3f})",
                            shot,
                        )
                return self._step_ok(
                    index,
                    action,
                    started,
                    f"Элементы отсутствуют ({template_label})",
                )

            if action == "screenshot":
                frame = self._grab_frame()
                tag = step.get("name", f"step_{index}")
                path = self._save_screenshot(
                    frame, None, "", tag, subdir="manual"
                )
                return self._step_ok(
                    index, action, started, f"Скриншот сохранён: {path}", {"path": path}
                )

            return self._step_fail(index, action, started, f"Неизвестное действие: {action}")

        except Exception as exc:
            return self._step_fail(index, action, started, str(exc))

    @staticmethod
    def _step_ok(
        index: int,
        action: str,
        started: float,
        message: str,
        details: Optional[Dict[str, Any]] = None,
    ) -> StepReport:
        return StepReport(
            index=index,
            action=action,
            status=StepStatus.PASSED,
            message=message,
            duration_sec=time.monotonic() - started,
            details=details or {},
        )

    @staticmethod
    def _step_fail(
        index: int,
        action: str,
        started: float,
        message: str,
        screenshot: Optional[str] = None,
    ) -> StepReport:
        return StepReport(
            index=index,
            action=action,
            status=StepStatus.FAILED,
            message=message,
            duration_sec=time.monotonic() - started,
            screenshot=screenshot,
        )
