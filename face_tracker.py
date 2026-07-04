#!/usr/bin/env python3
"""
Трекер лиц на базе OpenCV.
Снижает нагрузку на face_recognition — отслеживает уже распознанные лица
между кадрами без повторного вычисления encodings.

Логика:
- Кадр 1: face_recognition → создаём трекер + присваиваем ID
- Кадры 2..TRACKER_LIFETIME: обновляем трекер (tracker.update())
- После TRACKER_LIFETIME: снова face_recognition для подтверждения
- Лицо вышло → удаляем трекер
"""

import cv2
import uuid
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import face_recognition

# Сколько кадров трекер живёт без повторного распознавания
TRACKER_LIFETIME = 20
# Минимальная площадь бокса чтобы считать трекер валидным
MIN_TRACKER_AREA = 2000


@dataclass
class TrackedFace:
    """Класс для хранения состояния отслеживаемого лица."""
    face_id: str
    tracker: cv2.Tracker
    name: str = "Unknown"
    student_id: Optional[int] = None
    confidence: Optional[float] = None
    location: Tuple[int, int, int, int] = (0, 0, 0, 0)  # top, right, bottom, left
    age: int = 0  # Сколько кадров живёт
    recognized_frames: int = 0  # Кадров подтверждённого распознавания
    last_recognized: int = 0  # На каком кадре было последнее распознавание
    liveness_confirmed: bool = False  # Пройдена ли проверка на живость

    def get_bbox(self) -> Tuple[int, int, int, int]:
        """Получить bounding box."""
        return self.location

    def set_bbox(self, bbox: Tuple[int, int, int, int]):
        """Установить bounding box."""
        self.location = bbox


def create_tracker():
    """
    Создание трекера OpenCV.
    Пытаемся CSRT → KCF → MIL (по скорости/точности).
    """
    trackers = [
        ("TrackerCSRT_create", cv2.TrackerCSRT_create),
        ("TrackerKCF_create", cv2.TrackerKCF_create),
        ("TrackerMIL_create", cv2.TrackerMIL_create),
    ]

    for name, factory in trackers:
        try:
            tracker = factory()
            return tracker
        except Exception:
            continue

    # Fallback — создаём KCF вручную
    try:
        return cv2.TrackerKCF_create()
    except Exception:
        raise RuntimeError("Не удалось создать трекер. Проверьте установку opencv-contrib-python.")


class FaceTracker:
    """
    Менеджер трекеров лиц.
    Содержит пул активных трекеров, обновляет их, удаляет устаревшие.
    """

    def __init__(self, lifetime: int = TRACKER_LIFETIME):
        self.trackers: Dict[str, TrackedFace] = {}
        self.lifetime = lifetime
        self.frame_counter = 0

    def create_tracker_for_face(
        self,
        frame,
        face_location: Tuple[int, int, int, int],
        name: str = "Unknown",
        student_id: Optional[int] = None,
        confidence: Optional[float] = None
    ) -> str:
        """
        Создать трекер для вновь обнаруженного лица.

        Args:
            frame: Кадр (BGR)
            face_location: (top, right, bottom, left)
            name: Имя студента
            student_id: ID студента
            confidence: Точность распознавания

        Returns:
            face_id — уникальный ID трекера
        """
        top, right, bottom, left = face_location
        width = right - left
        height = bottom - top

        if width * height < MIN_TRACKER_AREA:
            return None

        tracker = create_tracker()
        bbox = (left, top, width, height)

        try:
            tracker.init(frame, bbox)
        except Exception as e:
            print(f"  [!] Ошибка инициализации трекера: {e}")
            return None

        face_id = str(uuid.uuid4())[:8]

        tracked = TrackedFace(
            face_id=face_id,
            tracker=tracker,
            name=name,
            student_id=student_id,
            confidence=confidence,
            location=face_location,
            age=0,
            recognized_frames=1 if name != "Unknown" else 0,
            last_recognized=self.frame_counter
        )

        self.trackers[face_id] = tracked
        return face_id

    def update_all(self, frame) -> List[TrackedFace]:
        """
        Обновить все трекеры на новом кадре.

        Args:
            frame: Кадр (BGR)

        Returns:
            Список активных TrackedFace
        """
        self.frame_counter += 1
        active = []
        to_remove = []

        for face_id, tracked in self.trackers.items():
            tracked.age += 1

            # Проверяем не устарел ли трекер
            frames_since_recognition = self.frame_counter - tracked.last_recognized
            if frames_since_recognition > self.lifetime:
                to_remove.append(face_id)
                continue

            # Обновляем трекер
            success, bbox = tracked.tracker.update(frame)

            if not success:
                to_remove.append(face_id)
                continue

            # Преобразуем bbox из (x, y, w, h) в (top, right, bottom, left)
            x, y, w, h = [int(v) for v in bbox]

            # Проверка на выход за границы кадра
            frame_h, frame_w = frame.shape[:2]
            if x < 0 or y < 0 or x + w > frame_w or y + h > frame_h:
                to_remove.append(face_id)
                continue

            if w * h < MIN_TRACKER_AREA:
                to_remove.append(face_id)
                continue

            tracked.location = (y, x + w, y + h, x)  # (top, right, bottom, left)
            active.append(tracked)

        # Удаляем мёртвые трекеры
        for face_id in to_remove:
            del self.trackers[face_id]

        return active

    def needs_recognition(self, face_id: str) -> bool:
        """
        Проверить, нужно ли повторное распознавание для трекера.

        Args:
            face_id: ID трекера

        Returns:
            True если пора снова вызывать face_recognition
        """
        if face_id not in self.trackers:
            return True

        tracked = self.trackers[face_id]
        frames_since = self.frame_counter - tracked.last_recognized
        return frames_since >= self.lifetime

    def update_recognition(
        self,
        face_id: str,
        name: str,
        student_id: Optional[int],
        confidence: float,
        location: Tuple[int, int, int, int]
    ):
        """
        Обновить данные распознавания для трекера.

        Args:
            face_id: ID трекера
            name: Имя студента
            student_id: ID студента
            confidence: Точность
            location: Новое положение лица
        """
        if face_id not in self.trackers:
            return

        tracked = self.trackers[face_id]
        tracked.name = name
        tracked.student_id = student_id
        tracked.confidence = confidence
        tracked.location = location
        tracked.last_recognized = self.frame_counter

        if name != "Unknown":
            tracked.recognized_frames += 1

    def find_tracker_by_location(
        self,
        face_location: Tuple[int, int, int, int],
        iou_threshold: float = 0.3
    ) -> Optional[str]:
        """
        Найти существующий трекер по пересечению bounding boxes (IoU).

        Args:
            face_location: (top, right, bottom, left)
            iou_threshold: Минимальное пересечение для совпадения

        Returns:
            face_id или None
        """
        def bbox_iou(box_a, box_b):
            """Вычисление IoU двух боксов."""
            # box = (top, right, bottom, left)
            ta, ra, ba, la = box_a
            tb, rb, bb, lb = box_b

            inter_top = max(ta, tb)
            inter_right = min(ra, rb)
            inter_bottom = min(ba, bb)
            inter_left = max(la, lb)

            if inter_right <= inter_left or inter_bottom <= inter_top:
                return 0.0

            inter_area = (inter_right - inter_left) * (inter_bottom - inter_top)
            area_a = (ra - la) * (ba - ta)
            area_b = (rb - lb) * (bb - tb)
            union_area = area_a + area_b - inter_area

            return inter_area / union_area if union_area > 0 else 0

        best_match = None
        best_iou = iou_threshold

        for face_id, tracked in self.trackers.items():
            iou = bbox_iou(tracked.location, face_location)
            if iou > best_iou:
                best_iou = iou
                best_match = face_id

        return best_match

    def get_all_active(self) -> List[TrackedFace]:
        """Получить все активные трекеры."""
        return list(self.trackers.values())

    def get_recognized_only(self) -> List[TrackedFace]:
        """Получить трекеры с подтверждённым распознаванием."""
        return [t for t in self.trackers.values() if t.name != "Unknown"]

    def count_active(self) -> int:
        """Количество активных трекеров."""
        return len(self.trackers)

    def count_recognized(self) -> int:
        """Количество распознанных лиц."""
        return sum(1 for t in self.trackers.values() if t.name != "Unknown")

    def reset(self):
        """Сброс всех трекеров."""
        self.trackers.clear()
        self.frame_counter = 0

    def draw_trackers(self, frame, draw_labels: bool = True):
        """
        Отрисовать рамки всех активных трекеров.

        Args:
            frame: Кадр для отрисовки
            draw_labels: Рисовать ли подписи

        Returns:
            Кадр с рамками
        """
        for tracked in self.trackers.values():
            top, right, bottom, left = tracked.location
            frames_left = self.lifetime - (self.frame_counter - tracked.last_recognized)

            # Цвет: зелёный для распознанных, синий для отслеживаемых
            if tracked.name != "Unknown":
                color = (0, 255, 0)
                label = f"{tracked.name}"
                if tracked.confidence:
                    conf_pct = (1 - tracked.confidence) * 100
                    label += f" ({conf_pct:.0f}%)"
            else:
                color = (255, 191, 0)  # Amber
                label = f"[{tracked.face_id[:4]}]"

            # Рамка
            cv2.rectangle(frame, (left, top), (right, bottom), color, 2)

            if draw_labels:
                # Подложка
                label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, 0.5, 1)
                label_top = max(top - 10, label_size[1] + 5)
                cv2.rectangle(
                    frame,
                    (left, top - label_size[1] - 10),
                    (left + label_size[0] + 8, top),
                    color, cv2.FILLED
                )
                cv2.putText(
                    frame, label, (left + 4, top - 4),
                    cv2.FONT_HERSHEY_DUPLEX, 0.5, (255, 255, 255), 1
                )

                # Индикатор оставшихся кадров трекера
                if frames_left <= 5:
                    bar_width = right - left
                    bar_x = left
                    bar_y = bottom + 4
                    fill_width = int(bar_width * (frames_left / self.lifetime))
                    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_width, bar_y + 3), (50, 50, 50), -1)
                    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill_width, bar_y + 3), color, -1)

        return frame