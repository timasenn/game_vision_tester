"""Захват экрана через DXcam (Desktop Duplication API)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import dxcam
import numpy as np


Region = Tuple[int, int, int, int]  # left, top, right, bottom


@dataclass
class ScreenCapture:
    """Обёртка над DXcam для одиночных кадров и непрерывного захвата."""

    output_idx: int = 0
    region: Optional[Region] = None
    target_fps: int = 60

    def __post_init__(self) -> None:
        self._camera = dxcam.create(output_idx=self.output_idx, output_color="BGR")
        self._started = False

    @property
    def region_offset(self) -> Tuple[int, int]:
        """Смещение левого верхнего угла области захвата на мониторе."""
        if self.region is None:
            return (0, 0)
        return (self.region[0], self.region[1])

    def grab(self) -> Optional[np.ndarray]:
        """Один кадр. None — если нового кадра нет (при continuous mode не используется)."""
        return self._camera.grab(region=self.region)

    def start(self) -> None:
        if not self._started:
            self._camera.start(region=self.region, target_fps=self.target_fps)
            self._started = True

    def stop(self) -> None:
        if self._started:
            self._camera.stop()
            self._started = False

    def get_latest_frame(self) -> Optional[np.ndarray]:
        if not self._started:
            self.start()
        frame = self._camera.get_latest_frame()
        if frame is None:
            return None
        return np.asarray(frame)

    def release(self) -> None:
        self.stop()
