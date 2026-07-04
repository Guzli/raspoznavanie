#!/usr/bin/env python3
"""
Модуль работы с базой данных SQLite.
Содержит функции для управления таблицами students и attendance_logs.
"""

import sqlite3
import pickle
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path
from contextlib import contextmanager

DATABASE_PATH = Path("attendance.db")


@contextmanager
def get_db_connection():
    """Контекстный менеджер для подключения к БД."""
    conn = sqlite3.connect(str(DATABASE_PATH))
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception as e:
        conn.rollback()
        raise e
    finally:
        conn.close()


def init_database():
    """Инициализация базы данных — создание таблиц."""
    with get_db_connection() as conn:
        cursor = conn.cursor()

        # Таблица студентов
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS students (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                full_name TEXT NOT NULL,
                group_name TEXT,
                encoding BLOB NOT NULL,
                photo_path TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # Таблица логов посещаемости
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS attendance_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id INTEGER,
                student_name TEXT NOT NULL,
                entry_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                confidence REAL,
                screenshot_path TEXT,
                FOREIGN KEY (student_id) REFERENCES students (id)
            )
        """)

        # Таблица кэша векторов лиц (face embeddings cache)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS face_encodings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id INTEGER NOT NULL,
                encoding BLOB NOT NULL,
                source TEXT DEFAULT 'registration',
                photo_number INTEGER DEFAULT 1,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (student_id) REFERENCES students (id) ON DELETE CASCADE
            )
        """)

        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_encodings_student 
            ON face_encodings(student_id)
        """)

        # Индекс для быстрого поиска по времени
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_logs_time 
            ON attendance_logs(entry_time)
        """)

        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_logs_student 
            ON attendance_logs(student_id)
        """)

        # === Миграция: добавить photo_number если его нет (старые базы) ===
        try:
            cursor.execute("SELECT photo_number FROM face_encodings LIMIT 1")
        except sqlite3.OperationalError:
            print("[*] Миграция: добавляю photo_number в face_encodings...")
            cursor.execute("ALTER TABLE face_encodings ADD COLUMN photo_number INTEGER DEFAULT 1")
            print("[+] photo_number добавлен")

        conn.commit()
        print("[+] Таблицы students, attendance_logs, face_encodings созданы/проверены.")


def add_student(full_name, group_name, encoding, photo_path):
    """
    Добавление нового студента в базу данных.

    Args:
        full_name: ФИО студента
        group_name: Название группы
        encoding: numpy array с face encoding
        photo_path: Путь к фотографии

    Returns:
        id добавленного студента
    """
    # Сериализация encoding в BLOB
    encoding_blob = pickle.dumps(encoding.astype(np.float64))

    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO students (full_name, group_name, encoding, photo_path)
            VALUES (?, ?, ?, ?)
        """, (full_name, group_name, encoding_blob, str(photo_path)))

        return cursor.lastrowid


def get_all_students():
    """
    Получение всех студентов с их encodings.

    Returns:
        Список словарей с данными студентов
    """
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM students ORDER BY full_name")
        rows = cursor.fetchall()

        students = []
        for row in rows:
            student = dict(row)
            # Десериализация encoding из BLOB
            try:
                student['encoding'] = pickle.loads(student['encoding'])
            except Exception:
                student['encoding'] = None
            students.append(student)

        return students


def get_student_by_id(student_id):
    """Получение студента по ID."""
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM students WHERE id = ?", (student_id,))
        row = cursor.fetchone()

        if row:
            student = dict(row)
            try:
                student['encoding'] = pickle.loads(student['encoding'])
            except Exception:
                student['encoding'] = None
            return student
        return None


def log_attendance(student_id, student_name, confidence=None, screenshot_path=None):
    """
    Запись посещения в лог.

    Args:
        student_id: ID студента
        student_name: ФИО студента
        confidence: Точность распознавания (расстояние)
        screenshot_path: Путь к скриншоту момента входа

    Returns:
        True если запись добавлена, False если дубль (в течение 5 минут)
    """
    with get_db_connection() as conn:
        cursor = conn.cursor()

        # Проверка на дублирование — последний вход этого студента
        cursor.execute("""
            SELECT entry_time FROM attendance_logs 
            WHERE student_id = ? 
            ORDER BY entry_time DESC 
            LIMIT 1
        """, (student_id,))

        last_entry = cursor.fetchone()

        if last_entry:
            last_time = datetime.strptime(last_entry['entry_time'], '%Y-%m-%d %H:%M:%S')
            if datetime.now() - last_time < timedelta(minutes=5):
                return False  # Дубль, пропускаем

        # Добавляем новую запись (время явно — чтобы совпадало с локальным)
        now_str = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        cursor.execute("""
            INSERT INTO attendance_logs (student_id, student_name, entry_time, confidence, screenshot_path)
            VALUES (?, ?, ?, ?, ?)
        """, (student_id, student_name, now_str, confidence,
              str(screenshot_path) if screenshot_path else None))

        return True


def get_attendance_logs(date=None, group_name=None, student_name=None, limit=500):
    """
    Получение журнала посещений с фильтрацией.

    Args:
        date: Фильтр по дате (YYYY-MM-DD)
        group_name: Фильтр по группе
        student_name: Фильтр по ФИО
        limit: Максимальное количество записей

    Returns:
        Список словарей с записями посещений
    """
    with get_db_connection() as conn:
        cursor = conn.cursor()

        query = """
            SELECT al.*, s.group_name 
            FROM attendance_logs al
            LEFT JOIN students s ON al.student_id = s.id
            WHERE 1=1
        """
        params = []

        if date:
            query += " AND DATE(al.entry_time) = ?"
            params.append(date)

        if group_name:
            query += " AND s.group_name = ?"
            params.append(group_name)

        if student_name:
            query += " AND al.student_name LIKE ?"
            params.append(f"%{student_name}%")

        query += " ORDER BY al.entry_time DESC LIMIT ?"
        params.append(limit)

        cursor.execute(query, params)
        rows = cursor.fetchall()

        return [dict(row) for row in rows]


def get_attendance_stats(date=None):
    """
    Получение статистики посещений.

    Args:
        date: Дата для фильтрации (YYYY-MM-DD)

    Returns:
        Словарь со статистикой
    """
    with get_db_connection() as conn:
        cursor = conn.cursor()

        # Общее количество студентов
        cursor.execute("SELECT COUNT(*) as total FROM students")
        total_students = cursor.fetchone()['total']

        # Уникальные посетители за день
        if date:
            cursor.execute("""
                SELECT COUNT(DISTINCT student_id) as unique_visitors
                FROM attendance_logs
                WHERE DATE(entry_time) = ?
            """, (date,))
        else:
            cursor.execute("""
                SELECT COUNT(DISTINCT student_id) as unique_visitors
                FROM attendance_logs
            """)

        unique_visitors = cursor.fetchone()['unique_visitors'] or 0

        # Всего записей за день
        if date:
            cursor.execute("""
                SELECT COUNT(*) as total_entries
                FROM attendance_logs
                WHERE DATE(entry_time) = ?
            """, (date,))
        else:
            cursor.execute("SELECT COUNT(*) as total_entries FROM attendance_logs")

        total_entries = cursor.fetchone()['total_entries'] or 0

        # Посещения по группам
        if date:
            cursor.execute("""
                SELECT s.group_name, COUNT(DISTINCT al.student_id) as count
                FROM attendance_logs al
                JOIN students s ON al.student_id = s.id
                WHERE DATE(al.entry_time) = ?
                GROUP BY s.group_name
            """, (date,))
        else:
            cursor.execute("""
                SELECT s.group_name, COUNT(DISTINCT al.student_id) as count
                FROM attendance_logs al
                JOIN students s ON al.student_id = s.id
                GROUP BY s.group_name
            """)

        group_stats = {row['group_name']: row['count'] for row in cursor.fetchall()}

        return {
            'total_students': total_students,
            'unique_visitors': unique_visitors,
            'total_entries': total_entries,
            'group_stats': group_stats,
            'attendance_rate': (unique_visitors / total_students * 100) if total_students > 0 else 0
        }


def save_face_encoding(student_id, encoding, source='registration', photo_number=1):
    """
    Сохранение face encoding в таблицу face_encodings.

    Args:
        student_id: ID студента
        encoding: numpy array с face encoding
        source: источник encoding ('registration', 'sync', etc.)
        photo_number: номер фото (1-5)

    Returns:
        id добавленной записи
    """
    encoding_blob = pickle.dumps(encoding.astype(np.float64))

    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO face_encodings (student_id, encoding, source, photo_number)
            VALUES (?, ?, ?, ?)
        """, (student_id, encoding_blob, source, photo_number))
        return cursor.lastrowid


def get_all_face_encodings():
    """
    Получение всех face encodings из кэша для загрузки в память.

    Returns:
        Список словарей {student_id, encoding, student_name, group_name}
    """
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("""
            SELECT fe.id, fe.student_id, fe.encoding, fe.source,
                   s.full_name, s.group_name
            FROM face_encodings fe
            JOIN students s ON fe.student_id = s.id
            ORDER BY s.full_name
        """)
        rows = cursor.fetchall()

        encodings = []
        for row in rows:
            enc = dict(row)
            try:
                enc['encoding'] = pickle.loads(enc['encoding'])
            except Exception:
                enc['encoding'] = None
            encodings.append(enc)

        return encodings


def clear_student_encodings(student_id):
    """Удаление всех encodings студента (при перерегистрации)."""
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("DELETE FROM face_encodings WHERE student_id = ?", (student_id,))
        return cursor.rowcount


def rebuild_encodings_cache():
    """
    Пересоздание кэша encodings из таблицы students.
    Используется при миграции или восстановлении.

    Returns:
        Количество добавленных записей
    """
    with get_db_connection() as conn:
        cursor = conn.cursor()

        # Очищаем старый кэш
        cursor.execute("DELETE FROM face_encodings")

        # Загружаем encodings из students
        cursor.execute("SELECT id, full_name, encoding FROM students")
        rows = cursor.fetchall()

        count = 0
        for row in rows:
            try:
                enc = pickle.loads(row['encoding'])
                enc_blob = pickle.dumps(enc.astype(np.float64))
                cursor.execute("""
                    INSERT INTO face_encodings (student_id, encoding, source)
                    VALUES (?, ?, 'migration')
                """, (row['id'], enc_blob))
                count += 1
            except Exception:
                print(f"  [!] Пропущен студент {row['full_name']} — поврежден encoding")
                continue

        conn.commit()
        print(f"[+] Кэш пересоздан: {count} encodings")
        return count


def load_encodings_cache():
    """
    Загрузка кэша encodings в память ОДИН РАЗ.
    Основная функция для main.py — возвращает структуры для быстрого сравнения.

    Returns:
        Кортеж (encodings_list, names_list, ids_list, info_list)
    """
    cached = get_all_face_encodings()

    if not cached:
        # Кэш пуст — пробуем пересоздать из students
        print("[*] Кэш encodings пуст, пересоздание из students...")
        rebuild_encodings_cache()
        cached = get_all_face_encodings()

    encodings_list = []
    names_list = []
    ids_list = []
    info_list = []

    for record in cached:
        if record['encoding'] is not None:
            encodings_list.append(record['encoding'])
            names_list.append(record['full_name'])
            ids_list.append(record['student_id'])
            info_list.append({
                'student_id': record['student_id'],
                'name': record['full_name'],
                'group': record['group_name']
            })

    print(f"[+] Кэш загружен: {len(encodings_list)} encodings в памяти")
    return encodings_list, names_list, ids_list, info_list


def delete_student(student_id):
    """Удаление студента и всех его логов."""
    with get_db_connection() as conn:
        cursor = conn.cursor()
        # Удаляем encodings
        cursor.execute("DELETE FROM face_encodings WHERE student_id = ?", (student_id,))
        # Удаляем логи
        cursor.execute("DELETE FROM attendance_logs WHERE student_id = ?", (student_id,))
        # Удаляем студента
        cursor.execute("DELETE FROM students WHERE id = ?", (student_id,))
        return cursor.rowcount > 0


def delete_log(log_id):
    """Удаление одной записи из журнала по ID."""
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("DELETE FROM attendance_logs WHERE id = ?", (log_id,))
        return cursor.rowcount > 0


if __name__ == "__main__":
    print("[*] Инициализация базы данных...")
    init_database()
    print("[+] Готово! База данных создана.")