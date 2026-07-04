#!/usr/bin/env python3
"""
Синхронизация фото из known_faces/ в базу данных.
Запуск: python sync_known_faces.py

Сканирует папку known_faces/:
  known_faces/
    Иванов_Иван/
      photo_1.jpg
      photo_2.jpg
      ...
    Петров_Петр/
      photo_1.jpg
      ...

Для каждой подпапки:
  1. Создаёт студента в БД (или обновляет существующего)
  2. Извлекает face encodings из ВСЕХ фото
  3. Сохраняет encodings в face_encodings

После запуска перезагрузите recognition_engine:
  - Остановите распознавание на сайте
  - Нажмите СТАРТ заново
"""

import os
import sys
import pickle
import argparse
from pathlib import Path
from datetime import datetime

import numpy as np

# Проверяем зависимости
try:
    import cv2
    import face_recognition
except ImportError as e:
    print(f"[!] Не установлена библиотека: {e.name}")
    print("    Установите: pip install opencv-python face-recognition")
    sys.exit(1)

from database import (
    get_db_connection,
    add_student,
    get_all_students,
    save_face_encoding,
    clear_student_encodings,
    init_database,
)


KNOWN_FACES_DIR = Path("known_faces")


def extract_encodings_from_photo(photo_path):
    """Извлечь face encodings из фото. Возвращает список encodings."""
    try:
        img = cv2.imread(str(photo_path))
        if img is None:
            print(f"  [!] Не удалось прочитать: {photo_path}")
            return []

        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        face_locs = face_recognition.face_locations(rgb, model='hog')
        if not face_locs:
            print(f"  [!] Лицо не найдено: {photo_path.name}")
            return []

        encodings = face_recognition.face_encodings(rgb, face_locs, num_jitters=1)
        return encodings
    except Exception as e:
        print(f"  [!] Ошибка обработки {photo_path.name}: {e}")
        return []


def find_photo_folders():
    """Найти все папки с фото в known_faces/."""
    if not KNOWN_FACES_DIR.exists():
        print(f"[!] Папка {KNOWN_FACES_DIR} не найдена!")
        return []

    folders = []
    for item in sorted(KNOWN_FACES_DIR.iterdir()):
        if item.is_dir():
            photos = sorted([
                f for f in item.iterdir()
                if f.suffix.lower() in ('.jpg', '.jpeg', '.png', '.bmp', '.webp')
            ])
            if photos:
                folders.append((item.name, photos))
            else:
                print(f"  [i] {item.name} — нет фото, пропускаем")

    return folders


def sync_student(folder_name, photos, group_name='Не указана'):
    """Синхронизировать одного студента."""
    # Преобразуем имя папки в ФИО
    full_name = folder_name.replace('_', ' ').strip()

    print(f"\n[+] {full_name} ({len(photos)} фото)")

    # Извлекаем encodings из всех фото
    all_encodings = []
    for i, photo_path in enumerate(photos, 1):
        encs = extract_encodings_from_photo(photo_path)
        if encs:
            all_encodings.append(encs[0])
            print(f"    {i}. {photo_path.name} — OK ({len(encs)} лиц)")
        else:
            print(f"    {i}. {photo_path.name} — FAIL")

    if not all_encodings:
        print(f"  [!] Ни одного лица не найдено — пропускаем")
        return False

    # Средний encoding
    avg_encoding = np.mean(all_encodings, axis=0)

    # Проверяем есть ли уже в БД
    existing = get_all_students()
    existing_id = None
    for student in existing:
        if student['full_name'].lower() == full_name.lower():
            existing_id = student['id']
            break

    try:
        if existing_id:
            # Обновляем — удаляем старые encodings
            print(f"  [i] Студент уже в БД (ID={existing_id}), обновляем...")
            clear_student_encodings(existing_id)
            # Обновляем основной encoding
            with get_db_connection() as conn:
                c = conn.cursor()
                enc_blob = pickle.dumps(avg_encoding.astype(np.float64))
                main_photo = str(photos[0]) if photos else ''
                c.execute(
                    "UPDATE students SET encoding=?, photo_path=? WHERE id=?",
                    (enc_blob, main_photo, existing_id)
                )
            student_id = existing_id
        else:
            # Создаём нового
            main_photo = str(photos[0]) if photos else ''
            student_id = add_student(full_name, group_name, avg_encoding, main_photo)
            print(f"  [+] Создан студент ID={student_id}")

        # Сохраняем ВСЕ encodings
        for i, enc in enumerate(all_encodings):
            save_face_encoding(student_id, enc, source=f'folder_{folder_name}', photo_number=i+1)

        # Средний encoding
        save_face_encoding(student_id, avg_encoding, source='folder_avg', photo_number=0)

        print(f"  [+] Сохранено {len(all_encodings)} encodings")
        return True

    except Exception as e:
        print(f"  [!] Ошибка БД: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    parser = argparse.ArgumentParser(
        description='Синхронизация фото из known_faces/ в БД'
    )
    parser.add_argument('--group', default='Не указана',
                        help='Группа для новых студентов (по умолчанию: Не указана)')
    parser.add_argument('--clear', action='store_true',
                        help='Очистить face_encodings перед синхронизацией')
    parser.add_argument('--delete', action='store_true',
                        help='Удалить студентов которых нет в папках')
    args = parser.parse_args()

    print("=" * 50)
    print("  Синхронизация known_faces/ с базой данных")
    print("=" * 50)

    # Проверяем/создаём БД
    if not Path("attendance.db").exists():
        print("[*] Создаём базу данных...")
        init_database()

    # Очистка если запрошена
    if args.clear:
        print("[!] Очищаем face_encodings...")
        with get_db_connection() as conn:
            c = conn.cursor()
            c.execute("DELETE FROM face_encodings")
            print(f"    Удалено {c.rowcount} записей")

    # Находим папки
    folders = find_photo_folders()
    if not folders:
        print("[!] Нет папок с фото в known_faces/")
        sys.exit(1)

    print(f"\n[*] Найдено {len(folders)} папок с фото")

    # Синхронизируем
    success_count = 0
    for folder_name, photos in folders:
        ok = sync_student(folder_name, photos, args.group)
        if ok:
            success_count += 1

    # Удаление студентов которых нет в папках
    if args.delete:
        print("\n[*] Проверяем удалённые папки...")
        folder_names = {f[0].replace('_', ' ').strip().lower() for f in folders}
        existing = get_all_students()
        removed = 0
        for student in existing:
            if student['full_name'].strip().lower() not in folder_names:
                from database import delete_student
                delete_student(student['id'])
                print(f"    Удалён: {student['full_name']}")
                removed += 1
        if removed == 0:
            print("    Нет лишних студентов")

    print(f"\n{'=' * 50}")
    print(f"  Готово: {success_count}/{len(folders)} студентов синхронизировано")
    print(f"  Перезапустите распознавание на сайте!")
    print(f"{'=' * 50}")


if __name__ == "__main__":
    main()
