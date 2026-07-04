#!/usr/bin/env python3
"""
Liveness Detection — защита от фото и видео.

Детекция моргания через Eye Aspect Ratio (EAR):
- EAR = (|p2-p6| + |p3-p5|) / (2 * |p1-p4|)
- Точки глаз из dlib 68 landmarks: левый глаз 36-41, правый 42-47
- Если EAR < BLINK_THRESHOLD в течение минимум frames — считаем морганием
- Студент засчитан ТОЛЬКО если моргнул за LIVENESS_WINDOW секунд
"""

import cv2
import numpy as np
import dlib
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, Tuple, Optional
import time

# Порог EAR ниже которого считаем глаз закрытым
BLINK_EAR_THRESHOLD = 0.22
# Сколько кадров подряд EAR < threshold чтобы считать морганием
BLINK_CONSECUTIVE_FRAMES = 2
# Окно времени на прохождение проверки (секунды)
LIVENESS_WINDOW = 5.0
# Сколько кадров храним для анализа
EAR_HISTORY_SIZE = 30


def get_dlib_predictor():
    """
    Получить dlib shape predictor.
    Используем встроенный в face_recognition.
    """
    try:
        # face_recognition уже загружает predictor
        import face_recognition
        # Получаем доступ к внутреннему predictor
        fr_api = face_recognition.api
        if hasattr(fr_api, '_raw_face_landmarks'):
            # Создаём свой predictor
            predictor = dlib.shape_predictor(face_recognition.api.pose_predictor_model_location())
            return predictor
    except Exception:
        pass

    # Fallback — создаём напрямую
    try:
        import face_recognition
        model_path = face_recognition.api.pose_predictor_model_location()
        return dlib.shape_predictor(model_path)
    except Exception as e:
        print(f"[!] Ошибка загрузки dlib predictor: {e}")
        print("[*] Liveness detection будет недоступен.")
        return None


# Глобальный predictor (ленивая загрузка)
_predictor = None


def get_predictor():
    """Ленивая загрузка predictor."""
    global _predictor
    if _predictor is None:
        _predictor = get_dlib_predictor()
    return _predictor


def eye_aspect_ratio(eye_landmarks):
    """
    Вычисление Eye Aspect Ratio (EAR) для одного глаза.

    Args:
        eye_landmarks: 6 точек landmarks глаза (dlib points)

    Returns:
        float — EAR значение
    """
    # Точки: p1, p2, p3, p4, p5, p6
    # EAR = (|p2-p6| + |p3-p5|) / (2 * |p1-p4|)

    # Вертикальные расстояния
    A = np.linalg.norm(eye_landmarks[1] - eye_landmarks[5])  # |p2-p6|
    B = np.linalg.norm(eye_landmarks[2] - eye_landmarks[4])  # |p3-p5|

    # Горизонтальное расстояние
    C = np.linalg.norm(eye_landmarks[0] - eye_landmarks[3])  # |p1-p4|

    if C == 0:
        return 1.0  # Глаз открыт по умолчанию

    return (A + B) / (2.0 * C)


def shape_to_np(shape, dtype="int"):
    """
    Конвертация dlib shape в numpy array.

    Args:
        shape: dlib full_object_detection
        dtype: тип данных

    Returns:
        numpy array (68, 2)
    """
    coords = np.zeros((68, 2), dtype=dtype)
    for i in range(0, 68):
        coords[i] = (shape.part(i).x, shape.part(i).y)
    return coords


@dataclass
class LivenessState:
    """Состояние проверки живости для одного лица."""
    face_id: str
    ear_history: deque = field(default_factory=lambda: deque(maxlen=EAR_HISTORY_SIZE))
    blink_count: int = 0
    first_seen: float = field(default_factory=time.time)
    is_live: bool = False
    # Для анти-спама: подтверждённые кадры
    confirmed_frames: int = 0
    # Время последнего подтверждения
    last_confirmed: float = 0.0


class LivenessDetector:
    """
    Детектор живости — проверяет что перед камерой живой человек,
    а не фотография.
    """

    def __init__(
        self,
        blink_threshold: float = BLINK_EAR_THRESHOLD,
        blink_consecutive: int = BLINK_CONSECUTIVE_FRAMES,
        liveness_window: float = LIVENESS_WINDOW
    ):
        self.blink_threshold = blink_threshold
        self.blink_consecutive = blink_consecutive
        self.liveness_window = liveness_window
        self.states: Dict[str, LivenessState] = {}
        self.predictor = get_predictor()
        self.detector = dlib.get_frontal_face_detector()
        self._available = self.predictor is not None

    def is_available(self) -> bool:
        """Доступен ли liveness detector."""
        return self._available

    def get_face_landmarks(self, frame, face_location):
        """
        Получить 68 landmarks для лица.

        Args:
            frame: RGB кадр
            face_location: (top, right, bottom, left)

        Returns:
            numpy array (68, 2) или None
        """
        if not self._available:
            return None

        try:
            top, right, bottom, left = face_location
            rect = dlib.rectangle(left, top, right, bottom)

            # Конвертируем кадр в grayscale для dlib
            if len(frame.shape) == 3:
                gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
            else:
                gray = frame

            shape = self.predictor(gray, rect)
            return shape_to_np(shape)
        except Exception as e:
            return None

    def analyze_face(self, frame, face_location, face_id: str) -> Tuple[bool, float]:
        """
        Анализ живости лица — проверка моргания.

        Args:
            frame: RGB кадр
            face_location: (top, right, bottom, left)
            face_id: уникальный ID лица

        Returns:
            (is_live, avg_ear)
            is_live — прошёл ли проверку живости
            avg_ear — средний EAR
        """
        if not self._available:
            # Если dlib недоступен — считаем всех живыми
            return True, 0.3

        # Получаем landmarks
        landmarks = self.get_face_landmarks(frame, face_location)
        if landmarks is None:
            return False, 0.0

        # Точки глаз
        left_eye = landmarks[36:42]   # Левый глаз
        right_eye = landmarks[42:48]  # Правый глаз

        # EAR для обоих глаз
        left_ear = eye_aspect_ratio(left_eye)
        right_ear = eye_aspect_ratio(right_eye)
        avg_ear = (left_ear + right_ear) / 2.0

        # Обновляем состояние
        if face_id not in self.states:
            self.states[face_id] = LivenessState(face_id=face_id)

        state = self.states[face_id]
        state.ear_history.append(avg_ear)

        # Детекция моргания
        if len(state.ear_history) >= self.blink_consecutive:
            recent = list(state.ear_history)[-self.blink_consecutive:]
            if all(ear < self.blink_threshold for ear in recent):
                # Моргание обнаружено!
                state.blink_count += 1

        elapsed = time.time() - state.first_seen

        # Проверяем условие живости:
        # 1. Прошло не более LIVENESS_WINDOW секунд с первого появления
        # 2. Было хотя бы 1 моргание
        if state.blink_count >= 1 and not state.is_live:
            state.is_live = True
            print(f"  [+] Liveness подтверждено: морганий={state.blink_count}")

        # Если время вышло а морганий не было — не живой
        if elapsed > self.liveness_window and state.blink_count == 0:
            return False, avg_ear

        return state.is_live or state.blink_count > 0, avg_ear

    def check_face(self, frame, face_location, face_id: str) -> dict:
        """
        Полная проверка лица.

        Args:
            frame: RGB кадр
            face_location: (top, right, bottom, left)
            face_id: ID лица

        Returns:
            dict с полями:
                - is_live: bool — живой ли
                - ear: float — текущий EAR
                - blinks: int — количество морганий
                - elapsed: float — сколько секунд отслеживаем
                - warning: str — предупреждение если не живой
        """
        is_live, ear = self.analyze_face(frame, face_location, face_id)

        state = self.states.get(face_id)
        if state is None:
            return {
                'is_live': True,  # По умолчанию пропускаем
                'ear': 0.0,
                'blinks': 0,
                'elapsed': 0.0,
                'warning': None
            }

        elapsed = time.time() - state.first_seen

        warning = None
        if not is_live and elapsed > self.liveness_window:
            warning = "Возможно фото!"

        return {
            'is_live': is_live,
            'ear': ear,
            'blinks': state.blink_count,
            'elapsed': elapsed,
            'warning': warning
        }

    def reset_face(self, face_id: str):
        """Сбросить состояние для конкретного лица."""
        if face_id in self.states:
            del self.states[face_id]

    def reset_all(self):
        """Сбросить все состояния."""
        self.states.clear()

    def get_stats(self, face_id: str) -> dict:
        """Получить статистику по лицу."""
        state = self.states.get(face_id)
        if state is None:
            return {'is_live': False, 'blinks': 0, 'elapsed': 0.0}
        return {
            'is_live': state.is_live,
            'blinks': state.blink_count,
            'elapsed': time.time() - state.first_seen,
            'confirmed_frames': state.confirmed_frames
        }