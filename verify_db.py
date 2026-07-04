#!/usr/bin/env python3
"""
Скрипт проверки базы данных.
Показывает что внутри, проверяет корректность encodings, находит проблемы.
Запуск: python3 verify_db.py
"""

import pickle
import numpy as np
import sqlite3
from pathlib import Path
from contextlib import contextmanager

DATABASE_PATH = Path("attendance.db")


@contextmanager
def get_db():
    conn = sqlite3.connect(str(DATABASE_PATH))
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()


def check_students():
    """Проверка студентов."""
    print("=" * 60)
    print("1. ПРОВЕРКА СТУДЕНТОВ (таблица students)")
    print("=" * 60)

    with get_db() as conn:
        c = conn.cursor()
        c.execute("SELECT * FROM students ORDER BY id")
        rows = c.fetchall()

        if not rows:
            print("[!] ВНИМАНИЕ: Нет ни одного студента!")
            print("    Зарегистрируйте студентов через сайт /register-web")
            return 0

        print(f"[OK] Найдено {len(rows)} студентов:\n")

        for row in rows:
            sid = row['id']
            name = row['full_name']
            group = row['group_name']
            photo = row['photo_path']
            created = row['created_at']

            # Проверяем encoding
            enc_blob = row['encoding']
            enc_status = "OK"
            enc_shape = "N/A"
            enc_dtype = "N/A"

            try:
                enc = pickle.loads(enc_blob)
                if isinstance(enc, np.ndarray):
                    enc_shape = str(enc.shape)
                    enc_dtype = str(enc.dtype)
                    if enc.shape != (128,) and enc.shape != (128,):
                        enc_status = f"НЕВЕРНАЯ ФОРМА {enc_shape}"
                    elif enc.dtype != np.float64:
                        enc_status = f"НЕВЕРНЫЙ ТИП {enc_dtype}"
                else:
                    enc_status = f"НЕ ARRAY ({type(enc).__name__})"
            except Exception as e:
                enc_status = f"ОШИБКА: {e}"

            # Проверяем файл фото
            photo_exists = Path(photo).exists() if photo else False

            print(f"  ID: {sid}")
            print(f"  ФИО: {name}")
            print(f"  Группа: {group}")
            print(f"  Encoding: {enc_status} | shape={enc_shape} | dtype={enc_dtype}")
            print(f"  Фото: {photo}")
            print(f"  Фото файл существует: {'ДА' if photo_exists else 'НЕТ'}")
            print(f"  Зарегистрирован: {created}")
            print(f"  {'─' * 50}")

        return len(rows)


def check_face_encodings_cache():
    """Проверка кэша face_encodings."""
    print("\n" + "=" * 60)
    print("2. ПРОВЕРКА КЭША face_encodings")
    print("=" * 60)

    with get_db() as conn:
        c = conn.cursor()

        # Проверяем есть ли таблица
        c.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='face_encodings'")
        if not c.fetchone():
            print("[!] Таблица face_encodings НЕ СУЩЕСТВУЕТ")
            return 0

        c.execute("SELECT fe.*, s.full_name FROM face_encodings fe JOIN students s ON fe.student_id = s.id ORDER BY fe.student_id")
        rows = c.fetchall()

        if not rows:
            print("[!] Кэш face_encodings ПУСТ")
            print("    Запустите: python3 -c \"from database import rebuild_encodings_cache; rebuild_encodings_cache()\"")
            return 0

        print(f"[OK] Кэш: {len(rows)} записей\n")

        for row in rows:
            sid = row['student_id']
            name = row['full_name']
            source = row['source']

            try:
                enc = pickle.loads(row['encoding'])
                status = f"OK shape={enc.shape} dtype={enc.dtype}"
            except Exception as e:
                status = f"ОШИБКА: {e}"

            print(f"  ID={sid} | {name} | {source} | {status}")

        return len(rows)


def compare_test():
    """Тест сравнения encodings между собой."""
    print("\n" + "=" * 60)
    print("3. ТЕСТ СРАВНЕНИЯ (расстояния между студентами)")
    print("=" * 60)

    try:
        import face_recognition
    except ImportError:
        print("[!] face_recognition не установлен")
        return

    with get_db() as conn:
        c = conn.cursor()
        c.execute("SELECT id, full_name, encoding FROM students ORDER BY id")
        rows = c.fetchall()

        encodings = []
        names = []
        for row in rows:
            try:
                enc = pickle.loads(row['encoding'])
                if isinstance(enc, np.ndarray) and enc.shape == (128,):
                    encodings.append(enc)
                    names.append(row['full_name'])
            except Exception:
                pass

        if len(encodings) < 2:
            print(f"[!] Нужно минимум 2 студента для сравнения (найдено {len(encodings)})")
            return

        print(f"[OK] Сравниваем {len(encodings)} студентов:\n")

        for i in range(len(encodings)):
            distances = face_recognition.face_distance(encodings, encodings[i])
            print(f"  {names[i]}:")
            for j in range(len(encodings)):
                marker = " <--- САМ СЕБЯ" if i == j else (" <--- ПОХОЖ" if distances[j] < 0.6 and i != j else "")
                print(f"    vs {names[j]}: {distances[j]:.4f}{marker}")

        print(f"\n  Порог tolerance=0.6:")
        print(f"    < 0.6 = похоже (совпадение)")
        print(f"    > 0.6 = разные люди")


def test_photo_quality():
    """Проверка качества фото."""
    print("\n" + "=" * 60)
    print("4. ПРОВЕРКА ФОТОГРАФИЙ")
    print("=" * 60)

    try:
        import cv2
        import face_recognition
    except ImportError:
        print("[!] cv2 или face_recognition не установлены")
        return

    with get_db() as conn:
        c = conn.cursor()
        c.execute("SELECT id, full_name, photo_path FROM students ORDER BY id")
        rows = c.fetchall()

        for row in rows:
            name = row['full_name']
            photo_path = row['photo_path']

            if not photo_path or not Path(photo_path).exists():
                print(f"  [!] {name}: фото не найдено: {photo_path}")
                continue

            try:
                img = face_recognition.load_image_file(str(photo_path))
                locations = face_recognition.face_locations(img)
                encodings = face_recognition.face_encodings(img, locations)

                if not locations:
                    print(f"  [!] {name}: ЛИЦО НЕ НАЙДЕНО на фото")
                elif len(locations) > 1:
                    print(f"  [!] {name}: Найдено {len(locations)} лиц (должно быть 1)")
                else:
                    print(f"  [OK] {name}: Лицо найдено, encoding OK ({len(encodings[0])} значений)")
            except Exception as e:
                print(f"  [!] {name}: Ошибка обработки фото: {e}")


def check_attendance_logs():
    """Проверка логов посещаемости."""
    print("\n" + "=" * 60)
    print("5. ЛОГИ ПОСЕЩАЕМОСТИ")
    print("=" * 60)

    with get_db() as conn:
        c = conn.cursor()
        c.execute("SELECT COUNT(*) as cnt FROM attendance_logs")
        count = c.fetchone()['cnt']
        print(f"[OK] Всего записей: {count}")

        if count > 0:
            c.execute("SELECT * FROM attendance_logs ORDER BY entry_time DESC LIMIT 5")
            rows = c.fetchall()
            print("  Последние 5 записей:")
            for row in rows:
                print(f"    {row['entry_time']} | {row['student_name']} | confidence={row['confidence']}")


def main():
    print("\n" + "=" * 60)
    print("  ДИАГНОСТИКА БАЗЫ ДАННЫХ")
    print("=" * 60)

    if not DATABASE_PATH.exists():
        print(f"[!] База данных НЕ НАЙДЕНА: {DATABASE_PATH}")
        return

    print(f"[*] База данных: {DATABASE_PATH}")
    print(f"[*] Размер: {DATABASE_PATH.stat().st_size / 1024:.1f} KB\n")

    student_count = check_students()
    check_face_encodings_cache()
    test_photo_quality()
    compare_test()
    check_attendance_logs()

    print("\n" + "=" * 60)
    print("  ВЫВОДЫ")
    print("=" * 60)

    if student_count == 0:
        print("[!] БАЗА ПУСТАЯ. Зарегистрируйте студентов через /register-web")
    else:
        print(f"[OK] В базе {student_count} студентов")
        print("[*] Если распознавание не работает:")
        print("    1. Убедитесь что у всех студентов [OK] в проверке encodings")
        print("    2. Убедитесь что на фото найдено лицо (пункт 4)")
        print("    3. Проверьте расстояния в пункте 3 — они должны быть < 0.6")
        print("    4. Запустите: python3 test_recognition.py для теста с камерой")

    print("")


if __name__ == "__main__":
    main()