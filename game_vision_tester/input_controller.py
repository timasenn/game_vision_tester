"""Управление мышью (HumanMouse) и клавиатурой (DirectInput для игр)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional, Tuple

import pydirectinput
from humanmouse import HumanMouseController

# Быстрее и стабильнее для PoE, чем паузы pyautogui по умолчанию
pydirectinput.PAUSE = 0.02
pydirectinput.FAILSAFE = False

KEY_ALIASES = {
    "esc": "escape",
    "return": "enter",
    "del": "delete",
}

MODIFIER_KEYS = ("ctrl", "control", "shift", "alt", "win")


@dataclass
class MouseSettings:
    num_points: int = 100
    jitter_amplitude: float = 0.3
    speed_factor: float = 1.0
    straight: bool = False


class GameInputController:
    """Клики и перемещения с переводом координат области захвата в экранные."""

    def __init__(
        self,
        region_offset: Tuple[int, int] = (0, 0),
        settings: Optional[MouseSettings] = None,
    ) -> None:
        self.region_offset = region_offset
        self.settings = settings or MouseSettings()
        self._mouse = HumanMouseController(
            num_points=self.settings.num_points,
            jitter_amplitude=self.settings.jitter_amplitude,
            speed_factor=self.settings.speed_factor,
            straight=self.settings.straight,
        )

    @staticmethod
    def _normalize_key(key: str) -> str:
        k = key.strip().lower()
        return KEY_ALIASES.get(k, k)

    def to_screen(self, x: int, y: int) -> Tuple[int, int]:
        ox, oy = self.region_offset
        return (x + ox, y + oy)

    def move_to(self, x: int, y: int, seed: Optional[int] = None) -> None:
        sx, sy = self.to_screen(x, y)
        self._mouse.move_to((sx, sy), seed=seed)

    def click_at(self, x: int, y: int, seed: Optional[int] = None) -> None:
        sx, sy = self.to_screen(x, y)
        self._mouse.click_at((sx, sy), seed=seed)

    def double_click_at(self, x: int, y: int, seed: Optional[int] = None) -> None:
        sx, sy = self.to_screen(x, y)
        self._mouse.double_click_at((sx, sy), seed=seed)

    def right_click_at(self, x: int, y: int, seed: Optional[int] = None) -> None:
        sx, sy = self.to_screen(x, y)
        self._mouse.right_click_at((sx, sy), seed=seed)

    def drag_to(self, x: int, y: int, seed: Optional[int] = None) -> None:
        sx, sy = self.to_screen(x, y)
        self._mouse.drag_to((sx, sy), seed=seed)

    def set_speed(self, factor: float) -> None:
        self._mouse.set_speed(factor)

    # --- Keyboard (pydirectinput / DirectInput — работает в PoE) ---
    def key_down(self, key: str) -> None:
        pydirectinput.keyDown(self._normalize_key(key))

    def key_up(self, key: str) -> None:
        pydirectinput.keyUp(self._normalize_key(key))

    def press(self, key: str, presses: int = 1) -> None:
        pydirectinput.press(self._normalize_key(key), presses=presses)

    def hotkey(self, *keys: str) -> None:
        pydirectinput.hotkey(*[self._normalize_key(k) for k in keys])

    def type_text(self, text: str, interval: float = 0.0) -> None:
        pydirectinput.write(text, interval=interval)

    def release_modifiers(self) -> None:
        """Отпустить Ctrl/Shift/Alt — после ctrl+клика иначе Esc может не сработать."""
        for mod in MODIFIER_KEYS:
            try:
                self.key_up(mod)
            except Exception:
                pass
        time.sleep(0.03)

    def ctrl_click_at(self, x: int, y: int, seed: Optional[int] = None) -> None:
        """Ctrl+ЛКМ по координатам (PoE: перемещение предметов)."""
        self.key_down("ctrl")
        try:
            time.sleep(0.03)
            self.click_at(x, y, seed=seed)
        finally:
            time.sleep(0.02)
            self.key_up("ctrl")
            time.sleep(0.03)
