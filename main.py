#!/usr/bin/env python3
"""
Главный скрипт системы учета посещаемости.
Версия 2.0 — с оптимизациями:
  - Threading (захват + обработка в разных потоках)
  - Face Tracking (OpenCV TrackerCSRT/KCF)
  - Liveness Detection (защита от фото)
  - Preprocessing (CLAHE)
  - Anti-spam (5 кадров подтверждения)
  - Face Embeddings Cache (загрузка из БД один раз)
"""

import os
import sys
import cv2
import argparse
import threading
import queue
import time
from pathlib import Path
from datetime import datetime, timedelta
from collections import defaultdict

from database import (
    init_database,
    load_encodings_cache,
    log_attendance,
    get_attendance_logs,
    get_attendance_stats,
    rebuild_encodings_cache
)
from face_utils import (
    recognize_faces,
    draw_face_boxes,
    draw_info_panel,
    save_screenshot,
    KNOWN_FACES_DIR,
    RECOGNITION_TOLERANCE,
    detect_faces_fast_hybrid,
    detect_faces_fast_hybrid_small,
    is_mediapipe_available
)
from camera_utils import scan_cameras, select_camera

# Ленивый импорт liveness — чтобы main.py --report работал без dlib
_LivenessDetector = None
def _get_liveness():
    global _LivenessDetector
    if _LivenessDetector is None:
        from liveness import LivenessDetector
        _LivenessDetector = LivenessDetector
    return _LivenessDetector

# ==================== КОНФИГУРАЦИЯ ====================

# Сколько кадров подряд нужно для подтверждения (anti-spam)
CONFIRMATION_FRAMES = 5
# Минимальный confidence для подтверждения (anti-spam)
CONFIRMATION_CONFIDENCE = 0.5
# Максимальный размер очереди кадров
MAX_QUEUE_SIZE = 2
# Интервал сохранения скриншота (сек)
SCREENSHOT_INTERVAL = 60

# ==================== ГЛОБАЛЬНЫЕ СОСТОЯНИЯ ====================

# Кэш encodings — загружается ОДИН РАЗ при старте
known_encodings = []
known_names = []
known_ids = []
known_info = []

# Защита от дублей: student_id -> время последнего лога
last_seen = {}

# Anti-spam: student_name -> подтверждённые кадры
confirmed_frames = defaultdict(int)

# Трекер лиц (лениво)
_face_tracker = None
def _get_face_tracker():
    global _face_tracker
    if _face_tracker is None:
        from face_tracker import FaceTracker
        _face_tracker = FaceTracker(lifetime=20)
    return _face_tracker

# Детектор живости (лениво)
_liveness_detector = None
def _get_liveness_detector():
    global _liveness_detector
    if _liveness_detector is None:
        from liveness import LivenessDetector
        _liveness_detector = LivenessDetector()
    return _liveness_detector

# Флаги
running = True
frame_counter = 0
processing_fps = 0


class VideoCaptureThread(threading.Thread):
    """
    Поток захвата видео с камеры.
    Только читает кадры и кладёт в очередь.
    """

    def __init__(self, camera_id=0, frame_queue=None, stop_event=None):
        super().__init__(daemon=True)
        self.camera_id = camera_id
        self.frame_queue = frame_queue
        self.stop_event = stop_event
        self.cap = None
        self.actual_fps = 0
        self.frames_captured = 0
        self.last_fps_time = time.time()

    def run(self):
        print(f"[Thread:Capture] Запуск камеры #{self.camera_id}...")

        self.cap = cv2.VideoCapture(self.camera_id)
        if not self.cap.isOpened():
            print(f"[Thread:Capture] ОШИБКА: Не удалось открыть камеру #{self.camera_id}")
            return

        # Настройки
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_FPS, 30)

        # Проверка
        ret, frame = self.cap.read()
        if not ret or frame is None:
            print(f"[Thread:Capture] ОШИБКА: Камера не отдаёт кадры")
            return

        h, w = frame.shape[:2]
        print(f"[Thread:Capture] Камера #{self.camera_id} готова: {w}x{h}")

        while not self.stop_event.is_set():
            ret, frame = self.cap.read()
            if not ret or frame is None:
                time.sleep(0.01)
                continue

            # Отзеркаливаем для естественного вида
            frame = cv2.flip(frame, 1)

            # FPS capture
            self.frames_captured += 1
            now = time.time()
            elapsed = now - self.last_fps_time
            if elapsed >= 1.0:
                self.actual_fps = self.frames_captured / elapsed
                self.frames_captured = 0
                self.last_fps_time = now

            # Кладём в очередь, выбрасываем старые при переполнении
            if self.frame_queue.full():
                try:
                    self.frame_queue.get_nowait()
                except queue.Empty:
                    pass

            try:
                self.frame_queue.put_nowait(frame)
            except queue.Full:
                pass

        self.cap.release()
        print("[Thread:Capture] Остановлен.")


def print_banner():
    """Вывод баннера при запуске."""
    print("=" * 70)
    print("  СИСТЕМА УЧЕТА ПОСЕЩАЕМОСТИ КОЛЛЕДЖА  v2.0")
    print("  Оптимизированная: Threading + Tracking + Liveness")
    print("=" * 70)


def load_students_data():
    """Загрузка encodings из кэша БД — ОДИН РАЗ в память."""
    global known_encodings, known_names, known_ids, known_info

    print("\n[*] Загрузка encodings из кэша БД...")

    try:
        known_encodings, known_names, known_ids, known_info = load_encodings_cache()
    except Exception as e:
        print(f"[!] Ошибка загрузки кэша: {e}")
        print("[*] Попытка пересоздания кэша...")
        rebuild_encodings_cache()
        known_encodings, known_names, known_ids, known_info = load_encodings_cache()

    if not known_names:
        print("[!] ВНИМАНИЕ: В базе нет encodings!")
        return False

    print(f"[+] Загружено в память: {len(known_names)} студентов")
    for name in sorted(known_names):
        print(f"    - {name}")

    # Статус опциональных модулей
    print(f"\n[*] Face Tracking: ВКЛЮЧЕН")
    try:
        ld = _get_liveness_detector()
        print(f"[*] Liveness Detection: {'ВКЛЮЧЕН' if ld.is_available() else 'НЕДОСТУПЕН (dlib)'}")
    except Exception:
        print("[*] Liveness Detection: НЕДОСТУПЕН")
    print(f"[*] MediaPipe: {'ВКЛЮЧЕН' if is_mediapipe_available() else 'НЕДОСТУПЕН'}")
    print(f"[*] CLAHE Preprocessing: ВКЛЮЧЕН")
    print(f"[*] Anti-spam: {CONFIRMATION_FRAMES} кадров подтверждения")

    return True


def process_confirmed_student(name, student_id, confidence, frame):
    """
    Обработка подтверждённого студента — логирование.
    Вызывается только после anti-spam проверки.
    """
    global last_seen

    if student_id is None or name == "Unknown":
        return False

    # Проверка дублей (5 минут)
    now = datetime.now()
    if student_id in last_seen:
        if now - last_seen[student_id] < timedelta(minutes=5):
            return False

    # Сохраняем скриншот
    try:
        screenshot_path = save_screenshot(frame, name)
    except Exception:
        screenshot_path = None

    # Логируем
    success = log_attendance(student_id, name, confidence, screenshot_path)

    if success:
        last_seen[student_id] = now
        timestamp = now.strftime("%H:%M:%S")
        conf_pct = (1 - confidence) * 100 if confidence else 0
        print(f"\n[+] {timestamp} | {name} ЗАСЧИТАН (точность: {conf_pct:.1f}%)")

    return success


def recognition_loop_v2(camera_id=0):
    """
    Основной цикл распознавания v2 — с трекингом, тредингом, liveness.
    """
    global running, frame_counter, processing_fps, confirmed_frames

    # Выбор камеры
    if camera_id is None:
        camera_id = select_camera()

    # Создаём очередь и событие остановки
    frame_queue = queue.Queue(maxsize=MAX_QUEUE_SIZE)
    stop_event = threading.Event()

    # Запускаем поток захвата
    capture_thread = VideoCaptureThread(camera_id, frame_queue, stop_event)
    capture_thread.start()

    # Ждём пока камера запустится
    wait_start = time.time()
    while frame_queue.empty() and time.time() - wait_start < 10:
        if not capture_thread.is_alive():
            print("\n[!] Поток захвата не запустился.")
            return
        time.sleep(0.1)

    if frame_queue.empty():
        print("\n[!] Камера не отдаёт кадры.")
        stop_event.set()
        return

    print("\n[+] Система работает. Нажмите ESC для выхода.\n")

    # Статистика FPS
    proc_frames = 0
    proc_start = time.time()

    # Для трекинга: какие лица нужно перераспознать
    pending_recognitions = []  # список face_id которые нужно проверить

    while running:
        # Получаем кадр из очереди
        try:
            frame = frame_queue.get(timeout=0.5)
        except queue.Empty:
            continue

        frame_counter += 1
        display_frame = frame.copy()

        # ============================================
        # ШАГ 1: Обновляем существующие трекеры
        # ============================================
        ft = _get_face_tracker()
        tracked_faces = ft.update_all(frame)

        # ============================================
        # ШАГ 2: Определяем какие лица перераспознать
        # ============================================
        faces_to_recognize = []
        use_full_frame = False

        # Проверяем трекеры которые нуждаются в перераспознавании
        for tracked in tracked_faces:
            if ft.needs_recognition(tracked.face_id):
                faces_to_recognize.append((
                    'tracker', tracked.face_id, tracked.location
                ))
                use_full_frame = True

        # Если трекеров мало или нет — ищем новые лица
        if len(tracked_faces) < 2 and frame_counter % 3 == 0:
            # Гибридная детекция: MediaPipe быстрый поиск → face_recognition
            face_locations, face_encodings = detect_faces_fast_hybrid_small(
                frame, use_mediapipe=is_mediapipe_available()
            )

            if face_locations and face_encodings:
                # Распознаём найденные лица
                recognized = recognize_faces(
                    face_encodings,
                    known_encodings,
                    known_names,
                    known_ids,
                    tolerance=RECOGNITION_TOLERANCE
                )

                for (top, right, bottom, left), (name, student_id, confidence) in \
                        zip(face_locations, recognized):

                    face_loc = (top, right, bottom, left)

                    # Проверяем есть ли уже трекер рядом
                    existing_id = ft.find_tracker_by_location(face_loc)

                    if existing_id:
                        # Обновляем существующий трекер
                        ft.update_recognition(
                            existing_id, name, student_id, confidence, face_loc
                        )
                    else:
                        # Создаём новый трекер
                        face_id = ft.create_tracker_for_face(
                            frame, face_loc, name, student_id, confidence
                        )

                        if face_id and name != "Unknown":
                            # Liveness detection для новых распознанных
                            if liveness_detector.is_available():
                                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                                liveness_result = liveness_detector.check_face(
                                    rgb, face_loc, face_id
                                )
                                if not liveness_result['is_live']:
                                    # Не живой — не логируем
                                    print(f"  [!] {name} — ВОЗМОЖНО ФОТО! (не логируем)")
                                    continue

                            # Anti-spam: подсчёт подтверждённых кадров
                            if confidence and confidence < CONFIRMATION_CONFIDENCE:
                                # Слишком низкий confidence — игнорируем
                                continue

                            confirmed_frames[name] += 1

                            if confirmed_frames[name] >= CONFIRMATION_FRAMES:
                                # Подтверждено 5 кадров — логируем
                                process_confirmed_student(name, student_id, confidence, frame)
                                confirmed_frames[name] = 0

        # ============================================
        # ШАГ 3: Отрисовка
        # ============================================
        # Рисуем трекеры
        display_frame = ft.draw_trackers(display_frame, draw_labels=True)

        # Информационная панель
        total_detected = ft.count_active()
        total_known = ft.count_recognized()
        display_frame = draw_info_panel(display_frame, total_detected, total_known)

        # Дополнительная инфа
        proc_frames += 1
        elapsed_proc = time.time() - proc_start
        if elapsed_proc >= 1.0:
            processing_fps = proc_frames / elapsed_proc
            proc_frames = 0
            proc_start = time.time()

        # Overlay с технической инфой
        h, w = display_frame.shape[:2]
        info_lines = [
            f"Proc FPS: {processing_fps:.0f}",
            f"Trackers: {total_detected}",
            f"Confirmed: {dict(confirmed_frames)}"
        ]

        # Полупрозрачная подложка
        overlay = display_frame.copy()
        cv2.rectangle(overlay, (w - 200, 10), (w - 10, 10 + len(info_lines) * 20 + 10), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, display_frame, 0.4, 0, display_frame)

        for i, line in enumerate(info_lines):
            cv2.putText(display_frame, line, (w - 195, 28 + i * 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)

        # Показ кадра
        cv2.imshow("Attendance System v2", display_frame)

        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # ESC
            print("\n[*] Завершение работы...")
            break

    # Остановка
    running = False
    stop_event.set()
    capture_thread.join(timeout=3)
    cv2.destroyAllWindows()

    print("[+] Камера освобождена.")
    print("[+] Система остановлена.")


def print_report(date=None, group_name=None):
    """Вывод отчета о посещаемости в консоль."""
    print("\n" + "=" * 70)
    print("  ЖУРНАЛ ПОСЕЩАЕМОСТИ")
    print("=" * 70)

    if date:
        print(f"  Дата: {date}")
    if group_name:
        print(f"  Группа: {group_name}")
    print("-" * 70)

    stats = get_attendance_stats(date)
    print(f"\n  Всего студентов: {stats['total_students']}")
    print(f"  Уникальных посетителей: {stats['unique_visitors']}")
    print(f"  Всего записей: {stats['total_entries']}")
    print(f"  Процент посещаемости: {stats['attendance_rate']:.1f}%")

    if stats['group_stats']:
        print(f"\n  По группам:")
        for group, count in sorted(stats['group_stats'].items()):
            print(f"    {group}: {count} чел.")

    logs = get_attendance_logs(date=date, group_name=group_name)

    if not logs:
        print("\n  Записей не найдено.")
        return

    print(f"\n  {'ID':<4} {'Время':<20} {'ФИО':<25} {'Группа':<15} {'Точность'}")
    print("-" * 70)

    for log in logs:
        log_id = log.get('id', '-')
        time = log.get('entry_time', '-')
        name = log.get('student_name', 'Unknown')[:25]
        group = log.get('group_name', '-')[:15]
        conf = log.get('confidence')
        conf_str = f"{(1-conf)*100:.1f}%" if conf else "N/A"

        print(f"  {log_id:<4} {time:<20} {name:<25} {group:<15} {conf_str}")

    print("=" * 70)


def start_web_interface():
    """Запуск веб-интерфейса."""
    print("\n[*] Запуск веб-интерфейса...")
    from web_app import app
    print("[+] Веб-сервер запущен на http://127.0.0.1:5000")
    print("[*] Откройте браузер и перейдите по ссылке.")
    print("[*] Нажмите Ctrl+C для остановки.\n")
    app.run(host='0.0.0.0', port=5000, debug=False)


def check_dependencies():
    """Проверка наличия необходимых библиотек."""
    missing = []

    for module in ['face_recognition', 'cv2', 'numpy', 'flask']:
        try:
            __import__(module)
        except ImportError:
            missing.append(module)

    if missing:
        print("\n[!] КРИТИЧЕСКАЯ ОШИБКА: Не установлены зависимости!")
        print(f"[!] Отсутствуют: {', '.join(missing)}")
        print("\n[*] Установите: pip install -r requirements.txt")
        sys.exit(1)


def main():
    """Точка входа."""
    parser = argparse.ArgumentParser(
        description="Система учета посещаемости колледжа v2.0 (оптимизированная)"
    )
    parser.add_argument("--report", action="store_true", help="Отчет о посещаемости")
    parser.add_argument("--date", type=str, default=None, help="Фильтр по дате (YYYY-MM-DD)")
    parser.add_argument("--group", type=str, default=None, help="Фильтр по группе")
    parser.add_argument("--web", action="store_true", help="Веб-интерфейс")
    parser.add_argument("--tolerance", type=float, default=RECOGNITION_TOLERANCE,
                        help=f"Порог распознавания (default: {RECOGNITION_TOLERANCE})")
    parser.add_argument("--camera", type=int, default=None, help="ID камеры")
    parser.add_argument("--list-cameras", action="store_true", help="Список камер")
    parser.add_argument("--sync", action="store_true", help="Синхронизация фото")
    parser.add_argument("--no-tracking", action="store_true", help="Отключить трекинг")
    parser.add_argument("--no-liveness", action="store_true", help="Отключить liveness")
    parser.add_argument("--no-preprocessing", action="store_true", help="Отключить CLAHE")

    args = parser.parse_args()

    check_dependencies()

    if not Path("attendance.db").exists():
        print("[*] Инициализация базы данных...")
        init_database()

    print_banner()

    if args.list_cameras:
        scan_cameras()
        return

    if args.sync:
        print("\n[*] Синхронизация фото...")
        from sync_faces import sync_all
        sync_all(force=False, dry_run=False)
        return

    if args.report:
        print_report(date=args.date, group_name=args.group)
        return

    if args.web:
        start_web_interface()
        return

    # Загрузка encodings — ОДИН РАЗ
    if not load_students_data():
        print("\n[!] Нет студентов в базе.")
        print("[*] Варианты:")
        print("    1. python register.py — регистрация через камеру")
        print("    2. python sync_faces.py — импорт фото с диска")
        print("    3. python main.py --sync — быстрая синхронизация")
        sys.exit(0)

    try:
        recognition_loop_v2(camera_id=args.camera)
    except KeyboardInterrupt:
        print("\n[*] Прервано пользователем.")
        cv2.destroyAllWindows()
    except Exception as e:
        print(f"\n[!] Ошибка: {e}")
        import traceback
        traceback.print_exc()
        cv2.destroyAllWindows()
        sys.exit(1)

    print("\n[*] До свидания!")


if __name__ == "__main__":
    main()