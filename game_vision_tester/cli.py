"""CLI для запуска сценариев и вспомогательных утилит."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

from game_vision_tester.capture import ScreenCapture
from game_vision_tester.matcher import TemplateMatcher
from game_vision_tester.report import BenchmarkReport
from game_vision_tester.runner import ScenarioRunner


def _project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def cmd_run(args: argparse.Namespace) -> int:
    root = _project_root()
    scenario = Path(args.scenario)
    templates = Path(args.templates) if args.templates else root / "templates"
    reports = Path(args.reports) if args.reports else root / "reports"

    runner = ScenarioRunner(
        scenario_path=scenario,
        templates_dir=templates,
        reports_dir=reports,
        record_video=args.record_video,
    )
    repeat = args.repeat if args.repeat is not None else None
    report = runner.run(repeat=repeat)

    if isinstance(report, BenchmarkReport):
        return 0 if report.passed else 1

    print(f"Сценарий: {report.name}")
    print(f"Результат: {'PASSED' if report.passed else 'FAILED'}")
    if report.metrics:
        print("Метрики:")
        for name, sec in report.metrics.items():
            print(f"  {name}: {sec:.2f} с")
    for step in report.steps:
        mark = "OK" if step.status.value == "passed" else "FAIL"
        print(f"  [{mark}] #{step.index} {step.action}: {step.message}")
    return 0 if report.passed else 1


def cmd_capture_template(args: argparse.Namespace) -> int:
    """Сохранить область экрана как PNG-шаблон (для подготовки тестов)."""
    region = tuple(args.region) if args.region else None
    capture = ScreenCapture(output_idx=args.monitor, region=region)
    frame = capture.grab()
    capture.release()
    if frame is None:
        print("Не удалось захватить кадр.", file=sys.stderr)
        return 1

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), frame)
    print(f"Шаблон сохранён: {out} ({frame.shape[1]}x{frame.shape[0]})")
    return 0


def cmd_probe(args: argparse.Namespace) -> int:
    """Проверить совпадение шаблона на текущем экране (отладка порога)."""
    root = _project_root()
    templates = Path(args.templates) if args.templates else root / "templates"
    template_path = templates / args.template
    matcher = TemplateMatcher()
    template = matcher.load_template(template_path)

    region = tuple(args.region) if args.region else None
    capture = ScreenCapture(output_idx=args.monitor, region=region)
    frame = capture.grab()
    capture.release()
    if frame is None:
        print("Не удалось захватить кадр.", file=sys.stderr)
        return 1

    match = matcher.find_best(frame, template, args.threshold)
    if match is None:
        print(f"Совпадение не найдено (порог {args.threshold})")
        return 1

    print(f"confidence={match.confidence:.4f} center={match.center}")
    if args.save:
        out = Path(args.save)
        cv2.imwrite(str(out), matcher.draw_match(frame, match, args.template))
        print(f"Отладочный кадр: {out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Автотестирование игр: DXcam + HumanMouse + template matching",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Запустить YAML-сценарий")
    run_p.add_argument(
        "-s",
        "--scenario",
        default=str(_project_root() / "config" / "example_scenario.yaml"),
        help="Путь к файлу сценария",
    )
    run_p.add_argument("--templates", help="Каталог с PNG-шаблонами")
    run_p.add_argument("--reports", help="Каталог отчётов")
    run_p.add_argument(
        "--record-video",
        action="store_true",
        help="Записать MP4 с рамками поиска в reports/videos/",
    )
    run_p.add_argument(
        "-n",
        "--repeat",
        type=int,
        default=None,
        help="Сколько раз повторить сценарий (перекрывает repeat в YAML)",
    )
    run_p.set_defaults(func=cmd_run)

    cap_p = sub.add_parser("capture-template", help="Сохранить область экрана как шаблон")
    cap_p.add_argument("-o", "--output", required=True, help="Путь к выходному PNG")
    cap_p.add_argument(
        "-r",
        "--region",
        nargs=4,
        type=int,
        metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"),
        help="Область захвата",
    )
    cap_p.add_argument("--monitor", type=int, default=0)
    cap_p.set_defaults(func=cmd_capture_template)

    probe_p = sub.add_parser("probe", help="Проверить один шаблон на экране")
    probe_p.add_argument("template", help="Имя файла шаблона в каталоге templates")
    probe_p.add_argument("--threshold", type=float, default=0.85)
    probe_p.add_argument("--templates", help="Каталог шаблонов")
    probe_p.add_argument(
        "-r",
        "--region",
        nargs=4,
        type=int,
        metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"),
    )
    probe_p.add_argument("--monitor", type=int, default=0)
    probe_p.add_argument("--save", help="Сохранить кадр с рамкой совпадения")
    probe_p.set_defaults(func=cmd_probe)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
