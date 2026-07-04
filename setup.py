#!/usr/bin/env python3
"""
Скрипт первоначальной настройки системы учета посещаемости.
Создает структуру директорий и инициализирует базу данных.
"""

import os
import sys
from database import init_database


def setup_project():
    """Создание необходимых директорий и инициализация БД."""
    directories = [
        'known_faces',
        'screenshots',
        'templates',
        'static/css',
        'static/js',
    ]

    print("=" * 60)
    print("Настройка системы учета посещаемости колледжа")
    print("=" * 60)

    for directory in directories:
        if not os.path.exists(directory):
            os.makedirs(directory)
            print(f"[+] Создана директория: {directory}")
        else:
            print(f"[*] Директория уже существует: {directory}")

    print("\n[+] Инициализация базы данных...")
    init_database()
    print("[+] База данных готова!\n")

    print("=" * 60)
    print("Настройка завершена!")
    print("Следующие шаги:")
    print("  1. Регистрация студентов: python register.py")
    print("  2. Запуск распознавания:  python main.py")
    print("  3. Просмотр журнала:      python main.py --report")
    print("  4. Веб-интерфейс:         python main.py --web")
    print("=" * 60)


if __name__ == "__main__":
    try:
        setup_project()
    except KeyboardInterrupt:
        print("\n\n[!] Настройка прервана пользователем.")
        sys.exit(0)
    except Exception as e:
        print(f"\n[!] Ошибка при настройке: {e}")
        sys.exit(1)