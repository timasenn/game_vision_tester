"""Поиск UI-элементов на экране методом template matching (OpenCV)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np


@dataclass(frozen=True)
class MatchResult:
    """Результат сопоставления шаблона с экраном."""

    confidence: float
    top_left: Tuple[int, int]
    bottom_right: Tuple[int, int]
    center: Tuple[int, int]
    template_size: Tuple[int, int]

    @property
    def width(self) -> int:
        return self.template_size[0]

    @property
    def height(self) -> int:
        return self.template_size[1]


class TemplateMatcher:
    """Template matching с нормализованной корреляцией (TM_CCOEFF_NORMED)."""

    def __init__(self, method: int = cv2.TM_CCOEFF_NORMED) -> None:
        self.method = method

    @staticmethod
    def load_template(path: Path) -> np.ndarray:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Не удалось загрузить шаблон: {path}")
        return image

    def find_best(
        self,
        screen: np.ndarray,
        template: np.ndarray,
        threshold: float = 0.8,
    ) -> Optional[MatchResult]:
        if screen is None or template is None:
            return None
        if template.shape[0] > screen.shape[0] or template.shape[1] > screen.shape[1]:
            return None

        result = cv2.matchTemplate(screen, template, self.method)
        _, max_val, _, max_loc = cv2.minMaxLoc(result)

        if max_val < threshold:
            return None

        h, w = template.shape[:2]
        x, y = max_loc
        return MatchResult(
            confidence=float(max_val),
            top_left=(x, y),
            bottom_right=(x + w, y + h),
            center=(x + w // 2, y + h // 2),
            template_size=(w, h),
        )

    def find_all(
        self,
        screen: np.ndarray,
        template: np.ndarray,
        threshold: float = 0.8,
    ) -> List[MatchResult]:
        if screen is None or template is None:
            return []
        if template.shape[0] > screen.shape[0] or template.shape[1] > screen.shape[1]:
            return []

        result = cv2.matchTemplate(screen, template, self.method)
        h, w = template.shape[:2]
        ys, xs = np.where(result >= threshold)
        matches: List[MatchResult] = []
        for x, y in zip(xs, ys):
            conf = float(result[y, x])
            matches.append(
                MatchResult(
                    confidence=conf,
                    top_left=(int(x), int(y)),
                    bottom_right=(int(x + w), int(y + h)),
                    center=(int(x + w // 2), int(y + h // 2)),
                    template_size=(w, h),
                )
            )
        return self._non_max_suppression(matches)

    @staticmethod
    def _non_max_suppression(
        matches: List[MatchResult], overlap_threshold: float = 0.3
    ) -> List[MatchResult]:
        if not matches:
            return []
        boxes = np.array(
            [
                [m.top_left[0], m.top_left[1], m.bottom_right[0], m.bottom_right[1], m.confidence]
                for m in matches
            ]
        )
        order = boxes[:, 4].argsort()[::-1]
        keep: List[MatchResult] = []
        while order.size > 0:
            i = int(order[0])
            keep.append(matches[i])
            if order.size == 1:
                break
            rest = order[1:]
            xx1 = np.maximum(boxes[i, 0], boxes[rest, 0])
            yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
            xx2 = np.minimum(boxes[i, 2], boxes[rest, 2])
            yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
            inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
            area_i = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
            area_rest = (boxes[rest, 2] - boxes[rest, 0]) * (boxes[rest, 3] - boxes[rest, 1])
            union = area_i + area_rest - inter
            iou = np.where(union > 0, inter / union, 0)
            order = rest[iou <= overlap_threshold]
        return keep

    def draw_match(
        self, screen: np.ndarray, match: MatchResult, label: str = ""
    ) -> np.ndarray:
        out = screen.copy()
        cv2.rectangle(out, match.top_left, match.bottom_right, (0, 255, 0), 2)
        cv2.circle(out, match.center, 4, (0, 0, 255), -1)
        text = f"{label} {match.confidence:.2f}".strip()
        cv2.putText(
            out,
            text,
            (match.top_left[0], max(0, match.top_left[1] - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            1,
            cv2.LINE_AA,
        )
        return out
