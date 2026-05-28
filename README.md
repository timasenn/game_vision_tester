# Game Vision Tester

Программа для автоматизации тестирования видеоигр на основе компьютерного зрения.

**Стек:** [DXcam](https://github.com/ra1nty/DXcam) (быстрый захват экрана Windows) + [HumanMoveMouse](https://pypi.org/project/HumanMoveMouse/) (`humanmouse`, естественные движения мыши) + **template matching** (OpenCV `cv2.matchTemplate`).

## Возможности

- Захват экрана или области игрового окна через Desktop Duplication API
- Поиск UI-элементов по PNG-шаблонам с настраиваемым порогом
- Действия: ожидание, клик, **ctrl+клик**, drag, хоткеи, ввод текста, проверки видимости, пауза, скриншот
- Человекоподобные клики через `HumanMouseController`
- YAML-сценарии и JSON-отчёты о прогоне

## Требования

- Windows 10/11
- Python 3.10+
- Игра в оконном или полноэкранном режиме на основном мониторе

## Установка

```bash
cd DIPLOM
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Быстрый старт

1. Запустите игру.
2. Сохраните шаблон кнопки (координаты подставьте свои):

```bash
python -m game_vision_tester capture-template -o templates/play_button.png -r LEFT TOP RIGHT BOTTOM
```

3. Проверьте порог совпадения:

```bash
python -m game_vision_tester probe play_button.png --threshold 0.85 --save debug.png
```

4. Отредактируйте `config/example_scenario.yaml` и запустите сценарий:

```bash
python -m game_vision_tester run -s config/example_scenario.yaml
```

Отчёты сохраняются в `reports/`. Скриншоты пишутся **только при ошибке** шага — в `reports/screenshots/failures/`.

Во время прогона в консоли выводятся план шагов и статус каждого (`▶` — старт, `OK`/`FAIL` — результат). Отключить: `verbose: false` в YAML.

### Запись видео (`--record-video`)

Фоновый поток снимает экран с `video_fps` кадров/с (включая паузы и движение мыши). Кадры сохраняются как PNG и собираются в MP4 через **ffmpeg**; длительность видео совпадает с временем прогона. Файлы: `reports/videos/<сценарий>_iter<N>_<timestamp>.mp4`.

```bash
python -m game_vision_tester run -s config/poe_map_locations.yaml --record-video
```

В YAML:

```yaml
record_video: true
video_fps: 10           # частота захвата; 10–15 обычно достаточно
video_max_width: 1920   # 0 = без уменьшения (лучшее качество)
video_realtime: true    # длительность видео = время прогона
video_remux_fps: true   # сборка через ffmpeg (рекомендуется)
```

Для максимального качества установите [ffmpeg](https://ffmpeg.org/) в PATH.

## Формат сценария

| Действие | Описание |
|----------|----------|
| `wait_for` / `wait_visible` | Ждать появления шаблона |
| `click` | Найти шаблон и кликнуть (опции: `button`, `offset`) |
| `ctrl_click` | Найти шаблон и сделать Ctrl+ЛКМ (PoE: быстрое перемещение предметов) |
| `move` | Переместить курсор к центру шаблона |
| `drag` | Перетащить `from_template` → `to_template` (опции: `from_offset`, `to_offset`) |
| `hotkey` | Нажать комбинацию (пример: `keys: ["ctrl","c"]`) |
| `press` | Нажать клавишу (`key: "esc"`, опции: `release_modifiers`, `delay`, `presses`) |
| `type` | Ввести текст (пример: `text: "/hideout"`) |
| `assert_visible` | Убедиться, что элемент виден |
| `assert_not_visible` | Убедиться, что элемент отсутствует |
| `delay` | Пауза (`seconds`) |
| `screenshot` | Сохранить кадр |
| `measure_load` | Замерить время загрузки до появления шаблона (см. `start_load_timer` на `click`) |

### Бенчмарк загрузки (repeat)

```yaml
repeat: 10
between_iterations_delay: 3
stop_on_failure: false

steps:
  - action: click
    template: portal.png
    start_load_timer: map_load

  - action: measure_load
    template: zone_loaded.png
    name: map_load
    timeout: 120
```

В `reports/` сохранится JSON со всеми 10 замерами и сводкой (avg/min/max/median).

### Область поиска на один шаг (`region`)

Если один и тот же шаблон (например `map.png`) виден и в тайнике, и в инвентаре, ограничьте поиск областью **только для этого шага**. Следующий шаг без `region` снова ищет по всему кадру.

```yaml
regions:
  stash: [200, 180, 900, 950]
  inventory: [1050, 180, 1750, 950]

steps:
  - action: ctrl_click
    template: map.png
    region: stash          # или region: [200, 180, 900, 950]

  - action: ctrl_click
    template: map.png
    region: inventory
```

Координаты — **экранные** `[left, top, right, bottom]`, как у `capture-template -r`.

### Альтернативные шаблоны

Если UI может выглядеть по-разному (подсветка, другой таб, сезонный скин), укажите запасные PNG — программа перебирает их **по порядку** и использует **первый** с confidence ≥ `threshold`.

```yaml
- action: click
  template: activate_button.png
  alternatives:
    - activate_button_glow.png
    - activate_button_hover.png

# или списком (эквивалент):
- action: wait_for
  templates:
    - volcano_map_load.png
    - volcano_map_load_alt.png
```

Для `drag` — отдельные списки: `from_alternatives`, `to_alternatives`.

В отчёте и логе будет указано, какой файл реально сработал (`matched_template`).

## Архитектура

```
game_vision_tester/
  capture.py          # DXcam — захват кадров
  matcher.py          # OpenCV template matching
  input_controller.py # HumanMouse — клики и движения
  runner.py           # Исполнение YAML-сценариев
  video_recorder.py   # MP4-отчёт
  report.py           # JSON-отчёты
  cli.py              # Командная строка
```

## Ограничения

- Работает только на Windows (DXcam).
- Template matching чувствителен к масштабу, освещению и анимациям UI.
- Координаты мыши привязаны к разрешению и положению окна игры.
- Для обхода античита не предназначено — только легальное тестирование собственных проектов.

## Дипломная работа

Проект демонстрирует связку «захват → распознавание → действие» для smoke/regression тестов игрового UI без доступа к исходному коду игры.
