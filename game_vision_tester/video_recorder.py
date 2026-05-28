"""Запись аннотированных кадров в MP4 (отчёт о прогоне)."""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np


def _find_ffmpeg() -> Optional[str]:
    return shutil.which("ffmpeg")


class SessionVideoRecorder:
    """
    Сохраняет кадры как PNG-последовательность и собирает MP4 через ffmpeg.

    Длительность видео = время прогона (output_fps = кадров / elapsed).
    """

    def __init__(
        self,
        output_path: Path,
        fps: float = 10.0,
        max_width: Optional[int] = 1920,
        realtime: bool = True,
    ) -> None:
        self.output_path = output_path
        self.fps = max(1.0, float(fps))
        self.max_width = max_width if max_width not in (0, "0") else None
        self.realtime = realtime
        self._frames_dir = Path(tempfile.mkdtemp(prefix="gvt_video_"))
        self._frame_size: Optional[Tuple[int, int]] = None
        self.frame_count = 0
        self._started_at = time.monotonic()
        self._used_ffmpeg = False
        self.output_path.parent.mkdir(parents=True, exist_ok=True)

    def _resize(self, frame: np.ndarray) -> np.ndarray:
        if self.max_width is None:
            return frame
        h, w = frame.shape[:2]
        if w <= self.max_width:
            return frame
        scale = self.max_width / w
        return cv2.resize(
            frame,
            (int(w * scale), int(h * scale)),
            interpolation=cv2.INTER_LANCZOS4,
        )

    def write(self, frame: np.ndarray) -> None:
        if frame is None:
            return

        out = self._resize(frame)
        h, w = out.shape[:2]
        if self._frame_size is None:
            self._frame_size = (w, h)
        elif self._frame_size != (w, h):
            out = cv2.resize(
                out, self._frame_size, interpolation=cv2.INTER_LANCZOS4
            )

        self.frame_count += 1
        path = self._frames_dir / f"frame_{self.frame_count:06d}.png"
        cv2.imwrite(str(path), out)

    def _output_fps(self) -> float:
        elapsed = max(0.001, time.monotonic() - self._started_at)
        if self.frame_count <= 1:
            return self.fps
        if self.realtime:
            return max(1.0, self.frame_count / elapsed)
        return self.fps

    def _compile_with_ffmpeg(self) -> bool:
        ffmpeg = _find_ffmpeg()
        if ffmpeg is None or self.frame_count == 0:
            return False

        output_fps = self._output_fps()
        pattern = str(self._frames_dir / "frame_%06d.png")
        tmp = self.output_path.with_suffix(".tmp.mp4")
        cmd = [
            ffmpeg,
            "-y",
            "-framerate",
            f"{output_fps:.4f}",
            "-i",
            pattern,
            "-frames:v",
            str(self.frame_count),
            "-an",
            "-c:v",
            "libx264",
            "-crf",
            "18",
            "-preset",
            "fast",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(tmp),
        ]
        try:
            run_kwargs: dict = {"check": True, "capture_output": True, "text": True}
            if sys.platform == "win32":
                run_kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
            subprocess.run(cmd, **run_kwargs)
            tmp.replace(self.output_path)
            self._used_ffmpeg = True
            return True
        except (FileNotFoundError, subprocess.CalledProcessError) as exc:
            if isinstance(exc, subprocess.CalledProcessError) and exc.stderr:
                err = (
                    exc.stderr
                    if isinstance(exc.stderr, str)
                    else exc.stderr.decode(errors="replace")
                )
                print(f"ffmpeg: {err[-400:]}", flush=True)
            tmp.unlink(missing_ok=True)
            return False

    def _compile_with_opencv(self) -> bool:
        if self.frame_count == 0 or self._frame_size is None:
            return False

        w, h = self._frame_size
        output_fps = self._output_fps()
        writer = None
        for codec in ("mp4v", "MJPG"):
            fourcc = cv2.VideoWriter_fourcc(*codec)
            trial = cv2.VideoWriter(
                str(self.output_path), fourcc, output_fps, (w, h), isColor=True
            )
            if trial.isOpened():
                writer = trial
                break
        if writer is None:
            return False

        for i in range(1, self.frame_count + 1):
            path = self._frames_dir / f"frame_{i:06d}.png"
            frame = cv2.imread(str(path))
            if frame is not None:
                writer.write(frame)
        writer.release()
        return True

    def _cleanup_frames(self) -> None:
        shutil.rmtree(self._frames_dir, ignore_errors=True)

    def close(self, remux_fps: bool = True) -> Optional[Path]:
        if self.frame_count == 0:
            self._cleanup_frames()
            if self.output_path.exists():
                self.output_path.unlink(missing_ok=True)
            return None

        elapsed = time.monotonic() - self._started_at
        output_fps = self._output_fps()
        compiled = False
        if remux_fps:
            compiled = self._compile_with_ffmpeg()
        if not compiled:
            compiled = self._compile_with_opencv()

        self._cleanup_frames()

        if not compiled:
            print(
                "Не удалось собрать видео. Установите ffmpeg: winget install Gyan.FFmpeg",
                flush=True,
            )
            return None

        duration = self.frame_count / output_fps
        codec_note = "H.264 (ffmpeg)" if self._used_ffmpeg else "mp4v (OpenCV)"
        print(
            f"Видео: {self.frame_count} кадров, {elapsed:.1f} с прогона, "
            f"{duration:.1f} с в файле @ {output_fps:.2f} FPS, {codec_note}",
            flush=True,
        )
        return self.output_path
