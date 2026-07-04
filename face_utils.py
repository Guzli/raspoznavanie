#!/usr/bin/env python3
"""
Утилиты для распознавания лиц.
Содержит функции загрузки encodings, распознавания, отрисовки рамок.
"""

import os
import pickle
import cv2
import numpy as np
import face_recognition
from pathlib import Path
from datetime import datetime

# Путь к директории с известными лицами
KNOWN_FACES_DIR = Path("known_faces")
SCREENSHOTS_DIR = Path("screenshots")

# Порог распознавания (меньше = строже, меньше ложных срабатываний)
RECOGNITION_TOLERANCE = 0.5
# Размер для ускорения обработки (меньше = быстрее)
PROCESSING_SCALE = 0.25


def load_known_encodings(students_data=None):
    """
    Загрузка известных face encodings из базы данных.

    Args:
        students_data: Список студентов из БД (если None — загружает из БД)

    Returns:
        Кортеж (known_encodings, known_names, student_ids)
    """
    if students_data is None:
        from database import get_all_students
        students_data = get_all_students()

    known_encodings = []
    known_names = []
    student_ids = []

    for student in students_data:
        encoding = student.get('encoding')
        if encoding is not None and isinstance(encoding, np.ndarray):
            known_encodings.append(encoding)
            known_names.append(student['full_name'])
            student_ids.append(student['id'])

    return known_encodings, known_names, student_ids


def detect_faces_in_frame(frame, model="hog"):
    """
    Обнаружение лиц в кадре.

    Args:
        frame: Кадр из видеопотока (BGR)
        model: Модель обнаружения — "hog" (быстрее) или "cnn" (точнее)

    Returns:
        Список кортежей (face_location, face_encoding)
    """
    # Конвертация BGR → RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Обнаружение лиц
    face_locations = face_recognition.face_locations(rgb_frame, model=model)

    if not face_locations:
        return []

    # Получение encodings для найденных лиц
    face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)

    return list(zip(face_locations, face_encodings))


def detect_faces_in_frame_fast(frame):
    """
    Быстрое обнаружение лиц с уменьшением разрешения.
    Оптимизировано для работы в реальном времени.

    Args:
        frame: Кадр из видеопотока (BGR)

    Returns:
        Кортеж (face_locations, face_encodings) в оригинальном масштабе
    """
    # Уменьшаем кадр для ускорения обработки
    small_frame = cv2.resize(frame, (0, 0), fx=PROCESSING_SCALE, fy=PROCESSING_SCALE)
    rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

    # Обнаружение на уменьшенном кадре
    face_locations = face_recognition.face_locations(rgb_small_frame, model="hog")

    if not face_locations:
        return [], []

    # Масштабируем координаты обратно
    scaled_locations = []
    for top, right, bottom, left in face_locations:
        scaled_locations.append((
            int(top / PROCESSING_SCALE),
            int(right / PROCESSING_SCALE),
            int(bottom / PROCESSING_SCALE),
            int(left / PROCESSING_SCALE)
        ))

    # Получаем encodings из оригинального кадра для лучшей точности
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    face_encodings = face_recognition.face_encodings(rgb_frame, scaled_locations)

    return scaled_locations, face_encodings


def recognize_faces(face_encodings, known_encodings, known_names, student_ids, tolerance=RECOGNITION_TOLERANCE):
    """
    Распознавание лиц путем сравнения encodings.

    Args:
        face_encodings: Список encodings лиц из кадра
        known_encodings: Список известных encodings
        known_names: Список имен соответствующих encodings
        student_ids: Список ID студентов
        tolerance: Порог распознавания

    Returns:
        Список кортежей (name, student_id, confidence)
    """
    results = []

    for face_encoding in face_encodings:
        if not known_encodings:
            results.append(("Unknown", None, None))
            continue

        # Сравнение с известными лицами
        matches = face_recognition.compare_faces(known_encodings, face_encoding, tolerance=tolerance)
        face_distances = face_recognition.face_distance(known_encodings, face_encoding)

        name = "Unknown"
        student_id = None
        confidence = None

        # Находим лучшее совпадение
        if len(face_distances) > 0:
            best_match_index = np.argmin(face_distances)
            if matches[best_match_index]:
                name = known_names[best_match_index]
                student_id = student_ids[best_match_index]
                confidence = float(face_distances[best_match_index])

        results.append((name, student_id, confidence))

    return results


def draw_face_boxes(frame, face_locations, recognized_faces):
    """
    Отрисовка рамок вокруг лиц с подписями.

    Args:
        frame: Кадр для отрисовки
        face_locations: Список координат лиц (top, right, bottom, left)
        recognized_faces: Список кортежей (name, student_id, confidence)

    Returns:
        Кадр с отрисованными рамками
    """
    for (top, right, bottom, left), (name, student_id, confidence) in zip(face_locations, recognized_faces):
        # Цвет рамки: зеленый для распознанных, красный для неизвестных
        if name != "Unknown":
            color = (0, 255, 0)  # Зеленый
            # Формируем подпись с именем и точностью
            confidence_pct = (1 - confidence) * 100 if confidence else 0
            label = f"{name} ({confidence_pct:.1f}%)"
        else:
            color = (0, 0, 255)  # Красный
            label = "Unknown"

        # Рамка
        cv2.rectangle(frame, (left, top), (right, bottom), color, 2)

        # Подложка для текста
        label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, 0.6, 1)
        label_top = max(top - 10, label_size[1] + 10)
        cv2.rectangle(frame, (left, top - label_size[1] - 15),
                      (left + label_size[0] + 10, top), color, cv2.FILLED)

        # Текст подписи
        cv2.putText(frame, label, (left + 5, top - 5),
                    cv2.FONT_HERSHEY_DUPLEX, 0.6, (255, 255, 255), 1)

    return frame


def draw_info_panel(frame, total_detected, total_known):
    """
    Отрисовка информационной панели в углу экрана.

    Args:
        frame: Кадр для отрисовки
        total_detected: Количество обнаруженных лиц
        total_known: Количество распознанных лиц

    Returns:
        Кадр с информационной панелью
    """
    h, w = frame.shape[:2]

    # Полупрозрачная подложка
    overlay = frame.copy()
    panel_x, panel_y = 10, 10
    panel_w, panel_h = 280, 90
    cv2.rectangle(overlay, (panel_x, panel_y), (panel_x + panel_w, panel_y + panel_h),
                  (0, 0, 0), cv2.FILLED)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    # Текст информации
    info_lines = [
        f"Detected: {total_detected} faces",
        f"Recognized: {total_known} students",
        f"Time: {datetime.now().strftime('%H:%M:%S')}"
    ]

    for i, line in enumerate(info_lines):
        cv2.putText(frame, line, (panel_x + 10, panel_y + 25 + i * 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)

    # Подсказка
    cv2.putText(frame, "ESC - Exit", (w - 120, h - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

    return frame


def save_screenshot(frame, student_name):
    """
    Сохранение скриншота момента распознавания.

    Args:
        frame: Кадр для сохранения
        student_name: Имя распознанного студента

    Returns:
        Путь к сохраненному скриншоту
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_name = student_name.replace(" ", "_").replace("/", "_")
    filename = f"{safe_name}_{timestamp}.jpg"
    filepath = SCREENSHOTS_DIR / filename

    SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(filepath), frame)

    return str(filepath)


def capture_photo(frame, folder_path, photo_index):
    """
    Сохранение фото при регистрации студента.

    Args:
        frame: Кадр с лицом
        folder_path: Папка для сохранения
        photo_index: Номер фото

    Returns:
        Путь к сохраненному файлу
    """
    folder_path = Path(folder_path)
    folder_path.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%H%M%S")
    filename = f"photo_{photo_index}_{timestamp}.jpg"
    filepath = folder_path / filename

    cv2.imwrite(str(filepath), frame)
    return str(filepath)


def check_face_on_photo(image_path):
    """
    Проверка наличия лица на фотографии.

    Args:
        image_path: Путь к изображению

    Returns:
        Кортеж (has_face, face_encoding)
    """
    image = face_recognition.load_image_file(str(image_path))
    face_locations = face_recognition.face_locations(image)

    if not face_locations:
        return False, None

    encodings = face_recognition.face_encodings(image, face_locations)
    if encodings:
        return True, encodings[0]

    return False, None


def get_face_encoding_from_frame(frame):
    """
    Получение face encoding из кадра камеры.

    Args:
        frame: Кадр BGR из OpenCV

    Returns:
        Кортеж (success, encoding)
    """
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    face_locations = face_recognition.face_locations(rgb_frame)

    if not face_locations:
        return False, None

    encodings = face_recognition.face_encodings(rgb_frame, face_locations)
    if encodings:
        return True, encodings[0]

    return False, None


# =============================================================================
# PREPROCESSING — улучшение качества кадра перед распознаванием
# =============================================================================

# Глобальный CLAHE (Contrast Limited Adaptive Histogram Equalization)
_clahe = None


def get_clahe():
    """Ленивая инициализация CLAHE."""
    global _clahe
    if _clahe is None:
        _clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return _clahe


def preprocess_frame(frame):
    """
    Предобработка кадра для улучшения распознавания лиц.

    Шаги:
    1. Конвертация в grayscale
    2. CLAHE для выравнивания освещения
    3. Возврат в RGB

    Args:
        frame: Кадр в формате BGR (от OpenCV)

    Returns:
        Обработанный кадр в RGB
    """
    # BGR → RGB
    if len(frame.shape) == 3:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    else:
        rgb = frame

    # RGB → Lab (для CLAHE на L-канале)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)

    # CLAHE на канал яркости
    clahe = get_clahe()
    l_clahe = clahe.apply(l)

    # Собираем Lab обратно
    lab_clahe = cv2.merge([l_clahe, a, b])

    # Lab → RGB
    rgb_clahe = cv2.cvtColor(lab_clahe, cv2.COLOR_LAB2RGB)

    return rgb_clahe


def preprocess_frame_simple(frame):
    """
    Упрощённая предобработка — только CLAHE на grayscale.
    Быстрее, но менее точная цветопередача.

    Args:
        frame: Кадр BGR

    Returns:
        Обработанный grayscale
    """
    if len(frame.shape) == 3:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    else:
        gray = frame

    clahe = get_clahe()
    return clahe.apply(gray)


# =============================================================================
# MEDIAPIPE WRAPPER — быстрое первичное обнаружение лиц
# =============================================================================

# Ленивая инициализация MediaPipe
_mediapipe_available = None
_mp_face_detection = None
_mp_drawing = None
_face_detector = None


def is_mediapipe_available():
    """Проверка доступности MediaPipe."""
    global _mediapipe_available
    if _mediapipe_available is None:
        try:
            import mediapipe as mp
            _mediapipe_available = True
        except ImportError:
            _mediapipe_available = False
    return _mediapipe_available


def get_mediapipe_detector(min_detection_confidence=0.5):
    """
    Получить (или создать) MediaPipe face detector.

    Args:
        min_detection_confidence: Минимальная уверенность детекции

    Returns:
        MediaPipe FaceDetection объект или None
    """
    global _mp_face_detection, _face_detector

    if not is_mediapipe_available():
        return None

    if _face_detector is None:
        import mediapipe as mp
        _mp_face_detection = mp.solutions.face_detection
        _face_detector = _mp_face_detection.FaceDetection(
            min_detection_confidence=min_detection_confidence
        )

    return _face_detector


def detect_faces_mediapipe(frame, min_detection_confidence=0.5):
    """
    Быстрое обнаружение лиц через MediaPipe.
    Используется ТОЛЬКО для первичного поиска — есть ли лицо в кадре.

    Args:
        frame: Кадр BGR
        min_detection_confidence: Минимальная уверенность

    Returns:
        Список face_locations [(top, right, bottom, left), ...] или пустой список
    """
    detector = get_mediapipe_detector(min_detection_confidence)
    if detector is None:
        return None  # Fallback — использовать face_recognition

    # Конвертация BGR → RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # MediaPipe детекция
    results = detector.process(rgb_frame)

    if not results.detections:
        return []

    face_locations = []
    h, w = frame.shape[:2]

    for detection in results.detections:
        bbox = detection.location_data.relative_bounding_box
        left = int(bbox.xmin * w)
        top = int(bbox.ymin * h)
        right = int((bbox.xmin + bbox.width) * w)
        bottom = int((bbox.ymin + bbox.height) * h)

        # Проверка границ
        left = max(0, left)
        top = max(0, top)
        right = min(w, right)
        bottom = min(h, bottom)

        face_locations.append((top, right, bottom, left))

    return face_locations


def detect_faces_fast_hybrid(frame, use_mediapipe=True):
    """
    Гибридная детекция: MediaPipe первичный поиск + face_recognition для encodings.

    Если MediaPipe не нашёл лицо → пропускаем кадр (не грузим face_recognition).
    Если MediaPipe нашёл → используем face_recognition для точных encodings.

    Args:
        frame: Кадр BGR
        use_mediapipe: Использовать ли MediaPipe

    Returns:
        Кортеж (face_locations, face_encodings) или ([], [])
    """
    # Шаг 1: Предобработка
    processed = preprocess_frame(frame)

    # Шаг 2: MediaPipe для быстрого отсева
    if use_mediapipe and is_mediapipe_available():
        mp_locations = detect_faces_mediapipe(frame)

        if mp_locations is None:
            # MediaPipe недоступен — используем face_recognition
            pass
        elif len(mp_locations) == 0:
            # MediaPipe не нашёл лиц — быстрый отказ
            return [], []
        else:
            # MediaPipe нашёл лица — используем эти локации для encodings
            face_encodings = face_recognition.face_encodings(processed, mp_locations)
            return mp_locations, face_encodings if face_encodings else []

    # Шаг 3: Fallback — face_recognition HOG
    face_locations = face_recognition.face_locations(processed, model="hog")

    if not face_locations:
        return [], []

    face_encodings = face_recognition.face_encodings(processed, face_locations)

    return face_locations, face_encodings if face_encodings else []


def detect_faces_fast_hybrid_small(frame, use_mediapipe=True):
    """
    Гибридная детекция на уменьшенном кадре (для скорости).
    Уменьшает кадр, ищет лица, масштабирует обратно.

    Args:
        frame: Кадр BGR
        use_mediapipe: Использовать ли MediaPipe

    Returns:
        Кортеж (face_locations, face_encodings) в оригинальном масштабе
    """
    # Уменьшаем для скорости
    small_frame = cv2.resize(frame, (0, 0), fx=PROCESSING_SCALE, fy=PROCESSING_SCALE)

    # Обрабатываем
    processed_small = preprocess_frame(small_frame)

    # Детекция
    if use_mediapipe and is_mediapipe_available():
        mp_locations_small = detect_faces_mediapipe(small_frame)

        if mp_locations_small is not None and len(mp_locations_small) == 0:
            return [], []

    # Fallback — face_recognition на уменьшенном
    face_locations_small = face_recognition.face_locations(processed_small, model="hog")

    if not face_locations_small:
        return [], []

    # Масштабируем обратно
    face_locations = []
    for top, right, bottom, left in face_locations_small:
        face_locations.append((
            int(top / PROCESSING_SCALE),
            int(right / PROCESSING_SCALE),
            int(bottom / PROCESSING_SCALE),
            int(left / PROCESSING_SCALE)
        ))

    # Получаем encodings из оригинального кадра (лучшая точность)
    processed_full = preprocess_frame(frame)
    face_encodings = face_recognition.face_encodings(processed_full, face_locations)

    return face_locations, face_encodings if face_encodings else []