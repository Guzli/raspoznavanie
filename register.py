#!/usr/bin/env python3
"""
Скрипт регистрации нового студента.
Запрашивает ФИО и группу, делает снимки с камеры, сохраняет в БД.
"""

import os
import sys
import cv2
import numpy as np
import face_recognition
from pathlib import Path
from datetime import datetime

import argparse
from database import (
    add_student,
    init_database,
    save_face_encoding,
    clear_student_encodings,
    get_all_students
)
from face_utils import (
    KNOWN_FACES_DIR,
    capture_photo,
    get_face_encoding_from_frame,
    check_face_on_photo
)
from camera_utils import select_camera

# Количество фото для регистрации
PHOTOS_COUNT = 5
# Задержка между снимками (сек)
CAPTURE_DELAY = 2


def validate_name(name):
    """Проверка корректности ФИО."""
    if not name or len(name.strip()) < 3:
        return False, "ФИО должно содержать минимум 3 символа."

    # Проверка на недопустимые символы для пути
    invalid_chars = '<>:"/\\|?*'
    for char in invalid_chars:
        if char in name:
            return False, f"ФИО содержит недопустимый символ: '{char}'"

    return True, ""


def get_student_info():
    """Запрос информации о студенте."""
    print("\n" + "=" * 60)
    print("РЕГИСТРАЦИЯ НОВОГО СТУДЕНТА")
    print("=" * 60)

    while True:
        full_name = input("\nВведите ФИО студента: ").strip()
        valid, error = validate_name(full_name)
        if valid:
            break
        print(f"[!] Ошибка: {error}")

    group_name = input("Введите название группы (опционально): ").strip()
    if not group_name:
        group_name = "Не указана"

    return full_name, group_name


def capture_student_photos(full_name, group_name, camera_id=None):
    """
    Захват фото студента с камеры.

    Args:
        full_name: ФИО студента
        group_name: Название группы
        camera_id: ID камеры (None — выбрать автоматически)

    Returns:
        Кортеж (success, photo_paths, encodings)
    """
    # Выбор камеры
    if camera_id is None:
        camera_id = select_camera()

    # Создаем папку для фото
    safe_name = full_name.replace(" ", "_").replace("/", "_")
    student_folder = KNOWN_FACES_DIR / safe_name
    student_folder.mkdir(parents=True, exist_ok=True)

    print(f"\n[*] Папка для фото: {student_folder}")
    print(f"[*] Необходимо сделать {PHOTOS_COUNT} снимков.")
    print("[*] Инструкция:")
    print("   - Смотрите прямо в камеру")
    print("   - Меняйте положение головы между снимками")
    print("   - Нажмите ПРОБЕЛ для съемки")
    print("   - Нажмите ESC для отмены")
    print("-" * 60)

    # Открываем камеру
    print(f"\n[*] Открытие камеры #{camera_id}...")
    cap = cv2.VideoCapture(camera_id)

    if not cap.isOpened():
        print(f"[!] ОШИБКА: Не удалось открыть камеру #{camera_id}!")
        print("[!] Проверьте подключение.")
        print("[*] Попробуйте: python camera_utils.py")
        return False, [], []

    # Настройка камеры
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    photo_paths = []
    encodings = []
    current_photo = 0

    print(f"\n[+] Камера открыта. Приготовьтесь...")

    while current_photo < PHOTOS_COUNT:
        ret, frame = cap.read()
        if not ret:
            print("[!] Ошибка чтения кадра с камеры.")
            break

        # Отзеркаливаем для естественного отображения
        frame = cv2.flip(frame, 1)

        # Детекция лица для визуальной подсказки
        display_frame = frame.copy()
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        face_locations = face_recognition.face_locations(rgb_frame)

        # Рисуем рамку вокруг лица
        if face_locations:
            top, right, bottom, left = face_locations[0]
            cv2.rectangle(display_frame, (left, top), (right, bottom), (0, 255, 0), 2)
            status_text = "Лицо обнаружено"
            status_color = (0, 255, 0)
        else:
            status_text = "Лицо НЕ обнаружено"
            status_color = (0, 0, 255)

        # Информационная панель
        info_text = f"Фото: {current_photo}/{PHOTOS_COUNT} | {status_text}"
        cv2.putText(display_frame, info_text, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)

        # Подсказка
        cv2.putText(display_frame, "ПРОБЕЛ - сделать снимок | ESC - отмена", (10, 470),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        cv2.imshow("Регистрация студента", display_frame)

        key = cv2.waitKey(1) & 0xFF

        if key == 27:  # ESC
            print("\n[!] Регистрация отменена пользователем.")
            cap.release()
            cv2.destroyAllWindows()
            return False, [], []

        elif key == 32:  # Пробел
            if not face_locations:
                print(f"[!] Фото {current_photo + 1}: Лицо не обнаружено! Попробуйте еще.")
                continue

            # Сохраняем фото
            photo_path = capture_photo(frame, student_folder, current_photo + 1)

            # Проверяем и получаем encoding
            has_face, encoding = check_face_on_photo(photo_path)

            if not has_face:
                print(f"[!] Фото {current_photo + 1}: Не удалось извлечь кодировку лица.")
                os.remove(photo_path)
                continue

            photo_paths.append(photo_path)
            encodings.append(encoding)
            current_photo += 1

            print(f"[+] Фото {current_photo}/{PHOTOS_COUNT} сохранено: {photo_path}")

    cap.release()
    cv2.destroyAllWindows()

    if len(encodings) == 0:
        print("[!] Не удалось получить ни одной кодировки лица.")
        return False, [], []

    return True, photo_paths, encodings


def import_from_disk(full_name=None, group_name=None, folder_path=None):
    """
    Импорт студента из фотографий на диске (без камеры).

    Args:
        full_name: ФИО студента (None — запросить)
        group_name: Группа (None — запросить)
        folder_path: Путь к папке с фото (None — запросить)
    """
    print("\n" + "=" * 60)
    print("ИМПОРТ СТУДЕНТА ИЗ ФОТО НА ДИСКЕ")
    print("=" * 60)

    # Запрос данных
    if not full_name:
        while True:
            full_name = input("\nВведите ФИО студента: ").strip()
            valid, error = validate_name(full_name)
            if valid:
                break
            print(f"[!] Ошибка: {error}")

    if not group_name:
        group_name = input("Введите название группы (опционально): ").strip()
        if not group_name:
            group_name = "Не указана"

    if not folder_path:
        folder_path = input(f"\nПуть к папке с фото [Enter={KNOWN_FACES_DIR}/ФИО]: ").strip()

    if not folder_path:
        safe_name = full_name.replace(" ", "_").replace("/", "_")
        folder_path = KNOWN_FACES_DIR / safe_name

    folder_path = Path(folder_path)

    if not folder_path.exists():
        print(f"[!] Папка не найдена: {folder_path}")
        print("[*] Создаю папку... Положите туда фото и запустите снова.")
        folder_path.mkdir(parents=True, exist_ok=True)
        return False

    # Ищем фото
    extensions = ('*.jpg', '*.jpeg', '*.png', '*.bmp', '*.webp')
    photos = []
    for ext in extensions:
        photos.extend(folder_path.glob(ext))
        photos.extend(folder_path.glob(ext.upper()))
    photos = sorted(set(photos))

    if not photos:
        print(f"[!] В папке {folder_path} нет фото!")
        return False

    print(f"\n[*] Найдено {len(photos)} фото в {folder_path}")

    # Извлекаем encodings
    from face_utils import check_face_on_photo
    encodings = []
    valid_photos = []

    for photo_path in photos:
        has_face, encoding = check_face_on_photo(photo_path)
        if has_face and encoding is not None:
            encodings.append(encoding)
            valid_photos.append(photo_path)
            print(f"  [OK] {photo_path.name}")
        else:
            print(f"  [!!] {photo_path.name} — лицо не найдено")

    if not encodings:
        print("\n[!] Не удалось извлечь лицо ни с одного фото!")
        print("[*] Убедитесь, что:")
        print("    - На фото видно лицо хорошего качества")
        print("    - Лицо не перекрыто и не слишком маленькое")
        print("    - Фото в обычной ориентации (не перевернуто)")
        return False

    # Усредняем encodings
    avg_encoding = np.mean(encodings, axis=0)
    main_photo = str(valid_photos[0])

    # Сохраняем в БД
    try:
        student_id = add_student(full_name, group_name, avg_encoding, main_photo)

        # Сохраняем ВСЕ encodings в кэш
        print(f"[*] Сохранение {len(encodings)} encodings в кэш...")
        for i, enc in enumerate(encodings):
            save_face_encoding(student_id, enc, source=f'import_photo_{i+1}')
        save_face_encoding(student_id, avg_encoding, source='import_avg')

        print(f"\n[+] Студент импортирован!")
        print(f"    ID: {student_id}")
        print(f"    ФИО: {full_name}")
        print(f"    Группа: {group_name}")
        print(f"    Фото обработано: {len(photos)} (успешно: {len(encodings)})")
        print(f"    Encodings: {len(encodings) + 1} в кэше")
    except Exception as e:
        print(f"\n[!] Ошибка БД: {e}")
        return False

    return True


def register_student(camera_id=None, from_disk=False):
    """Основная функция регистрации студента."""
    # Инициализация БД если нужно
    if not Path("attendance.db").exists():
        print("[*] Инициализация базы данных...")
        init_database()

    # Режим импорта с диска
    if from_disk:
        return import_from_disk()

    # Получаем данные студента
    full_name, group_name = get_student_info()

    # Проверяем, нет ли уже такого студента
    existing = get_all_students()
    existing_id = None
    for student in existing:
        if student['full_name'].lower() == full_name.lower():
            print(f"\n[!] Студент '{full_name}' уже зарегистрирован!")
            overwrite = input("Перезаписать данные? (y/n): ").strip().lower()
            if overwrite != 'y':
                print("[*] Регистрация отменена.")
                return
            existing_id = student['id']
            break

    # Очищаем старые encodings если перезаписываем
    if existing_id:
        clear_student_encodings(existing_id)

    # Захват фото
    success, photo_paths, encodings = capture_student_photos(full_name, group_name, camera_id)

    if not success or not encodings:
        print("\n[!] Регистрация не завершена.")
        print("[*] Альтернатива: положите фото в known_faces/ и запустите:")
        print("    python sync_faces.py")
        return

    # Усредняем encodings для лучшей точности
    avg_encoding = np.mean(encodings, axis=0)

    # Сохраняем первое фото как основное
    main_photo = photo_paths[0] if photo_paths else None

    # Добавляем в БД
    try:
        student_id = add_student(full_name, group_name, avg_encoding, main_photo)

        # Сохраняем ВСЕ encodings в кэш-таблицу
        print(f"[*] Сохранение {len(encodings)} encodings в кэш...")
        for i, enc in enumerate(encodings):
            save_face_encoding(student_id, enc, source=f'registration_photo_{i+1}')
        # И усреднённый тоже
        save_face_encoding(student_id, avg_encoding, source='registration_avg')

        print(f"\n[+] Студент успешно зарегистрирован!")
        print(f"    ID: {student_id}")
        print(f"    ФИО: {full_name}")
        print(f"    Группа: {group_name}")
        print(f"    Фото: {len(photo_paths)} шт.")
        print(f"    Encodings: {len(encodings) + 1} в кэше")
        print(f"    Папка: {Path(main_photo).parent}")
    except Exception as e:
        print(f"\n[!] Ошибка при сохранении в БД: {e}")
        return

    print("\n" + "=" * 60)
    print("Регистрация завершена!")
    print("Теперь можно запустить распознавание: python main.py")
    print("=" * 60)


def main():
    """Точка входа с аргументами командной строки."""
    parser = argparse.ArgumentParser(
        description="Регистрация студентов через камеру или импорт с диска"
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=None,
        help="ID камеры (0=первая, 1=вторая)"
    )
    parser.add_argument(
        "--from-disk",
        action="store_true",
        help="Импорт фото с диска (без камеры)"
    )
    parser.add_argument(
        "--name",
        type=str,
        default=None,
        help="ФИО студента (для --from-disk)"
    )
    parser.add_argument(
        "--group",
        type=str,
        default=None,
        help="Группа студента"
    )
    parser.add_argument(
        "--photos",
        type=str,
        default=None,
        help="Путь к папке с фото (для --from-disk)"
    )

    args = parser.parse_args()

    try:
        if args.from_disk:
            import_from_disk(args.name, args.group, args.photos)
        else:
            register_student(camera_id=args.camera)
    except KeyboardInterrupt:
        print("\n\n[!] Прервано пользователем.")
        cv2.destroyAllWindows()
        sys.exit(0)
    except Exception as e:
        print(f"\n[!] Ошибка: {e}")
        cv2.destroyAllWindows()
        sys.exit(1)


if __name__ == "__main__":
    main()