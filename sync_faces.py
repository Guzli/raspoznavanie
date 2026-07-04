#!/usr/bin/env python3
"""
Скрипт синхронизации лиц из папки known_faces/ в базу данных.

Позволяет загрузить готовые фотографии студентов без использования камеры.
Поддерживает:
- Автосканирование папки known_faces/
- Импорт из произвольной папки
- Пересоздание базы данных
- Проверка корректности фото
"""

import os
import sys
import cv2
import argparse
import numpy as np
import face_recognition
from pathlib import Path
from collections import defaultdict

from database import (
    init_database,
    get_all_students,
    add_student,
    delete_student,
    get_student_by_id,
    save_face_encoding,
    clear_student_encodings
)
from face_utils import KNOWN_FACES_DIR, check_face_on_photo


def scan_photos_folder(folder_path=None):
    """
    Сканирование папки с фото студентов.
    Ожидается структура: folder/ФИО/фото.jpg

    Args:
        folder_path: Путь к папке (None = known_faces/)

    Returns:
        Словарь {full_name: [photo_paths]}
    """
    if folder_path is None:
        folder_path = KNOWN_FACES_DIR

    folder_path = Path(folder_path)

    if not folder_path.exists():
        print(f"[!] Папка не найдена: {folder_path}")
        print(f"[*] Создаю: {folder_path}")
        folder_path.mkdir(parents=True, exist_ok=True)
        return {}

    print(f"[*] Сканирование папки: {folder_path.absolute()}")

    # Ищем все подпапки (имена студентов)
    students_photos = {}

    # Поддерживаемые форматы
    extensions = ('*.jpg', '*.jpeg', '*.png', '*.bmp', '*.webp')

    for student_dir in sorted(folder_path.iterdir()):
        if not student_dir.is_dir():
            continue

        # Имя студента из названия папки
        full_name = student_dir.name.replace('_', ' ')

        # Ищем фото
        photos = []
        for ext in extensions:
            photos.extend(student_dir.glob(ext))
            photos.extend(student_dir.glob(ext.upper()))

        # Убираем дубликаты
        photos = sorted(set(photos))

        if photos:
            students_photos[full_name] = photos
            print(f"  [+] {full_name}: {len(photos)} фото")
        else:
            print(f"  [!] {full_name}: нет фото (пустая папка)")

    return students_photos


def extract_encodings(photo_paths):
    """
    Извлечение face encodings из списка фото.

    Args:
        photo_paths: Список путей к фотографиям

    Returns:
        Кортеж (encodings_list, valid_photos, failed_photos)
    """
    encodings = []
    valid = []
    failed = []

    for photo_path in photo_paths:
        has_face, encoding = check_face_on_photo(photo_path)

        if has_face and encoding is not None:
            encodings.append(encoding)
            valid.append(photo_path)
            print(f"      [OK] {photo_path.name}")
        else:
            failed.append(photo_path)
            print(f"      [!!] {photo_path.name} — ЛИЦО НЕ НАЙДЕНО!")

    return encodings, valid, failed


def sync_student(full_name, group_name, photo_paths, force=False):
    """
    Синхронизация одного студента: извлечь encodings и сохранить в БД.

    Args:
        full_name: ФИО студента
        group_name: Название группы
        photo_paths: Список путей к фото
        force: Перезаписать если уже существует

    Returns:
        True в случае успеха
    """
    # Проверяем существующего студента
    existing = get_all_students()
    existing_ids = [s['id'] for s in existing if s['full_name'] == full_name]

    if existing_ids and not force:
        print(f"  [!] {full_name} уже в базе (ID: {existing_ids[0]}). Пропуск.")
        print(f"      Используйте --force для перезаписи.")
        return False

    if existing_ids and force:
        print(f"  [*] Очистка старых encodings {full_name} (ID: {existing_ids[0]})")
        for sid in existing_ids:
            clear_student_encodings(sid)
        # Удаляем из existing_ids чтобы создать новую запись
        existing_ids = []

    # Извлекаем encodings
    print(f"  [*] Анализ фото для {full_name}...")
    encodings, valid, failed = extract_encodings(photo_paths)

    if not encodings:
        print(f"  [!!] {full_name}: Не удалось извлечь лицо ни с одного фото!")
        if failed:
            print(f"      Проверьте качество фото: {[p.name for p in failed[:3]]}")
        return False

    # Усредняем encodings
    avg_encoding = np.mean(encodings, axis=0)

    # Основное фото — первое валидное
    main_photo = str(valid[0]) if valid else str(photo_paths[0])

    try:
        student_id = add_student(full_name, group_name, avg_encoding, main_photo)

        # Сохраняем ВСЕ encodings в кэш
        for i, enc in enumerate(encodings):
            save_face_encoding(student_id, enc, source=f'sync_photo_{i+1}')
        save_face_encoding(student_id, avg_encoding, source='sync_avg')

        print(f"  [+] {full_name} добавлен (ID: {student_id}, encodings: {len(encodings) + 1} в кэше)")
        return True
    except Exception as e:
        print(f"  [!!] Ошибка БД для {full_name}: {e}")
        return False


def sync_all(folder_path=None, group_name="Не указана", force=False, dry_run=False):
    """
    Полная синхронизация всех фото из папки.

    Args:
        folder_path: Путь к папке с фото
        group_name: Группа по умолчанию
        force: Перезаписать существующих
        dry_run: Только проверка без записи
    """
    students_photos = scan_photos_folder(folder_path)

    if not students_photos:
        print("\n[!] Нет фото для синхронизации.")
        print("[*] Ожидаемая структура:")
        print("    known_faces/")
        print("    ├── Иван Иванов/")
        print("    │   ├── photo1.jpg")
        print("    │   └── photo2.jpg")
        print("    └── Мария Петрова/")
        print("        └── face.png")
        return

    print(f"\n[*] Найдено {len(students_photos)} студентов")
    print("-" * 50)

    if dry_run:
        print("[*] РЕЖИМ ПРОВЕРКИ (без записи в БД)")

    success_count = 0
    failed_count = 0

    for full_name, photos in sorted(students_photos.items()):
        print(f"\n[*] Обработка: {full_name}")

        if dry_run:
            # Только проверяем фото
            encodings, valid, failed = extract_encodings(photos)
            if encodings:
                print(f"  [OK] Готово к импорту: {len(encodings)} encodings")
                success_count += 1
            else:
                print(f"  [!!] Невозможно импортировать")
                failed_count += 1
        else:
            # Реальный импорт
            # Спросить группу если не указана
            current_group = group_name
            if current_group == "Не указана":
                group_input = input(
                    f"  Группа для '{full_name}' (Enter='{current_group}'): ").strip()
                if group_input:
                    current_group = group_input

            if sync_student(full_name, current_group, photos, force):
                success_count += 1
            else:
                failed_count += 1

    print("\n" + "=" * 50)
    print(f"Результат: {success_count} успешно, {failed_count} с ошибками")

    if not dry_run:
        total = len(get_all_students())
        print(f"Всего в базе: {total} студентов")


def rebuild_database(folder_path=None, group_name="Не указана"):
    """
    Полное пересоздание БД из фото.
    ВНИМАНИЕ: Удаляет все существующие записи!
    """
    print("\n" + "!" * 60)
    print("  ВНИМАНИЕ: Будет удалена текущая база данных!")
    print("  Все существующие записи посещений будут потеряны!")
    print("!" * 60)

    confirm = input("\nВведите 'YES' для подтверждения: ").strip()
    if confirm != "YES":
        print("[*] Отменено.")
        return

    # Удаляем старую БД
    db_path = Path("attendance.db")
    if db_path.exists():
        db_path.unlink()
        print("[+] Старая база данных удалена.")

    # Создаем новую
    init_database()
    print("[+] Новая база данных создана.")

    # Синхронизация
    sync_all(folder_path, group_name, force=False, dry_run=False)


def interactive_import():
    """Интерактивный режим импорта."""
    print("\n" + "=" * 60)
    print("  ИМПОРТ СТУДЕНТОВ ИЗ ФОТОГРАФИЙ")
    print("=" * 60)

    # Проверяем папку known_faces
    if not KNOWN_FACES_DIR.exists():
        print(f"\n[*] Создаю папку {KNOWN_FACES_DIR}/")
        KNOWN_FACES_DIR.mkdir(parents=True, exist_ok=True)

    print("\n[*] Текущее содержимое папки:")
    students_photos = scan_photos_folder()

    if not students_photos:
        print("  (папка пуста)")
        print("\n[*] Поместите фото студентов в папку:")
        print(f"    {KNOWN_FACES_DIR.absolute()}/")
        print("\n[*] Структура:")
        print("    known_faces/")
        print("    ├── 'Фамилия Имя'/")
        print("    │   ├── photo1.jpg")
        print("    │   └── photo2.jpg")
        print("    └── 'Фамилия2 Имя2'/")
        print("        └── face.png")
        return

    print(f"\n[*] Найдено {len(students_photos)} студентов с фото")
    print("[*] Начинаю импорт...\n")

    # Инициализация БД если нужно
    if not Path("attendance.db").exists():
        init_database()

    sync_all(force=False, dry_run=False)


def main():
    """Точка входа."""
    parser = argparse.ArgumentParser(
        description="Синхронизация лиц из фото в базу данных"
    )
    parser.add_argument(
        "--folder",
        type=str,
        default=None,
        help="Путь к папке с фото (по умолчанию: known_faces/)"
    )
    parser.add_argument(
        "--group",
        type=str,
        default="Не указана",
        help="Группа по умолчанию"
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Перезаписать существующих студентов"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Только проверить фото, не записывать в БД"
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Полное пересоздание БД (ВНИМАНИЕ: удаляет все данные!)"
    )
    parser.add_argument(
        "--scan",
        action="store_true",
        help="Только показать что найдено"
    )

    args = parser.parse_args()

    try:
        if args.scan:
            scan_photos_folder(args.folder)
        elif args.rebuild:
            rebuild_database(args.folder, args.group)
        elif args.folder or args.force or args.dry_run:
            sync_all(args.folder, args.group, args.force, args.dry_run)
        else:
            interactive_import()
    except KeyboardInterrupt:
        print("\n\n[!] Прервано пользователем.")
        sys.exit(0)
    except Exception as e:
        print(f"\n[!] Ошибка: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()