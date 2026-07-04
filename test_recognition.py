#!/usr/bin/env python3
"""
Тест распознавания в реальном времени с подробной отладкой.
Показывает каждый шаг: детекция, расстояния, совпадение.

Запуск: python3 test_recognition.py
Управление: ESC — выход, ПРОБЕЛ — сделать один тестовый кадр
"""

import sys
import time
import cv2
import numpy as np
import pickle
import sqlite3
import face_recognition


DB_PATH = "attendance.db"
TOLERANCE = 0.6
SCALE = 0.5


def load_encodings():
    """Загрузка encodings из БД."""
    print("[*] Загрузка студентов из БД...")

    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    c = conn.cursor()

    # Пробуем face_encodings кэш
    c.execute("""
        SELECT fe.student_id, fe.encoding, s.full_name
        FROM face_encodings fe
        JOIN students s ON fe.student_id = s.id
        ORDER BY s.full_name
    """)
    rows = c.fetchall()

    if not rows:
        print("[!] Кэш пуст, загружаю из students...")
        c.execute("SELECT id, full_name, encoding FROM students")
        rows = c.fetchall()

    encodings = []
    names = []
    ids = []

    for row in rows:
        try:
            enc = pickle.loads(row['encoding'])
            if isinstance(enc, np.ndarray) and enc.shape == (128,):
                encodings.append(enc)
                names.append(row['full_name'])
                ids.append(row['id'] if 'id' in row.keys() else row['student_id'])
            else:
                print(f"  [!] {row['full_name']}: неверная форма {enc.shape}")
        except Exception as e:
            print(f"  [!] Ошибка загрузки: {e}")

    conn.close()
    print(f"[OK] Загружено: {len(encodings)} encodings")
    for n in names:
        print(f"    - {n}")
    return encodings, names, ids


def find_camera():
    """Найти рабочую камеру."""
    print("[*] Поиск камеры...")
    for cam_id in range(10):
        cap = cv2.VideoCapture(cam_id)
        if cap.isOpened():
            ret, frame = cap.read()
            cap.release()
            if ret and frame is not None:
                print(f"[OK] Камера #{cam_id}")
                return cam_id
    print("[!] Камера не найдена, пробую #0")
    return 0


def test_single_frame(frame, known_encodings, known_names, known_ids):
    """Тест одного кадра."""
    print("\n  ── НОВЫЙ КАДР ──")

    # Уменьшаем
    small = cv2.resize(frame, (0, 0), fx=SCALE, fy=SCALE)
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)

    # Ищем лица
    face_locations = face_recognition.face_locations(rgb, model='hog')
    print(f"  Лиц найдено: {len(face_locations)}")

    if not face_locations:
        return None, 0

    # Масштабируем обратно
    full_locations = []
    for top, right, bottom, left in face_locations:
        full_locations.append((
            int(top / SCALE), int(right / SCALE),
            int(bottom / SCALE), int(left / SCALE)
        ))

    # Получаем encodings из оригинального кадра
    rgb_full = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    face_encs = face_recognition.face_encodings(rgb_full, full_locations)

    results = []
    for i, face_enc in enumerate(face_encs):
        print(f"\n  Лицо #{i + 1}:")

        if not known_encodings:
            print("    [!] База пустая")
            continue

        # Сравниваем
        matches = face_recognition.compare_faces(
            known_encodings, face_enc, tolerance=TOLERANCE
        )
        distances = face_recognition.face_distance(
            known_encodings, face_enc
        )

        best_idx = np.argmin(distances)
        best_dist = float(distances[best_idx])

        print(f"    Расстояние до лучшего: {best_dist:.4f}")
        print(f"    Имя: {known_names[best_idx]}")
        print(f"    Совпадение: {'ДА' if matches[best_idx] else 'НЕТ'}")
        print(f"    Порог: {TOLERANCE}")

        # Показываем топ-3
        sorted_idx = np.argsort(distances)[:3]
        print(f"    Топ-3 ближайших:")
        for si in sorted_idx:
            marker = " <--" if si == best_idx and matches[best_idx] else ""
            print(f"      {known_names[si]}: {float(distances[si]):.4f}{marker}")

        if matches[best_idx]:
            results.append({
                'name': known_names[best_idx],
                'id': known_ids[best_idx],
                'confidence': best_dist,
                'location': full_locations[i]
            })

    return results, len(face_locations)


def main():
    print("=" * 60)
    print("  ТЕСТ РАСПОЗНАВАНИЯ (с отладкой)")
    print("=" * 60)

    # Загружаем студентов
    encodings, names, ids = load_encodings()
    if not encodings:
        print("\n[!] В базе нет студентов. Зарегистрируйте через сайт.")
        return

    # Открываем камеру
    cam_id = find_camera()
    cap = cv2.VideoCapture(cam_id)
    if not cap.isOpened():
        print("[!] Камера не открылась")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("\n[*] Управление:")
    print("    ESC — выход")
    print("    ПРОБЕЛ — один тестовый кадр с выводом")
    print("    (по умолчанию тест каждые 5 кадров)\n")
    print("=" * 60)

    frame_counter = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        frame = cv2.flip(frame, 1)
        frame_counter += 1

        # Тест каждые 5 кадров или по пробелу
        key = cv2.waitKey(1) & 0xFF
        do_test = (frame_counter % 5 == 0) or (key == 32)

        if do_test:
            results, detected = test_single_frame(frame, encodings, names, ids)

            # Рисуем рамки
            display = frame.copy()
            if results:
                for r in results:
                    # Находим location для этого результата
                    pass

        # Показ
        display = frame.copy()

        # Быстрая детекция для визуализации
        small = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        face_locs = face_recognition.face_locations(rgb, model='hog')

        for top, right, bottom, left in face_locs:
            t = int(top / 0.25)
            r = int(right / 0.25)
            b = int(bottom / 0.25)
            l = int(left / 0.25)
            cv2.rectangle(display, (l, t), (r, b), (0, 255, 0), 2)

        # Распознанные имена
        if do_test and frame_counter % 5 == 0:
            results, _ = test_single_frame(frame, encodings, names, ids)
            if results:
                for ri, r in enumerate(results):
                    text = f"{r['name']} ({(1-r['confidence'])*100:.0f}%)"
                    # Рисуем подпись на кадре
                    small_rgb = cv2.cvtColor(cv2.resize(frame, (0,0), fx=SCALE, fy=SCALE), cv2.COLOR_BGR2RGB)
                    locs = face_recognition.face_locations(small_rgb, model='hog')
                    if ri < len(locs):
                        t, right, b, l = locs[ri]
                        t, right, b, l = int(t/SCALE), int(right/SCALE), int(b/SCALE), int(l/SCALE)
                        cv2.putText(display, text, (l, t - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        # Инфопанель
        cv2.putText(display, f"Faces: {len(face_locs)} | Students: {len(encodings)}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.putText(display, "ESC-Exit | SPACE-Test", (10, 470),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        cv2.imshow("TEST Recognition", display)

        if key == 27:  # ESC
            break

    cap.release()
    cv2.destroyAllWindows()
    print("\n[OK] Тест завершён")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n[!] Прервано")
        cv2.destroyAllWindows()
    except Exception as e:
        print(f"\n[!] Ошибка: {e}")
        import traceback
        traceback.print_exc()