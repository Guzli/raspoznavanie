#!/usr/bin/env python3
"""
Движок распознавания лиц — 65% порог, мгновенный лог.
Оптимизирован: resize кадра до 320px, num_jitters=0, каждый 3-й кадр.
1 или 2 камеры: потоки создаются ТОЛЬКО для работающих камер.
Encodings общие — любая камера распознает любого зарегистрированного студента.
"""

import time
import threading
import pickle
from datetime import datetime, timedelta
from collections import deque

cv2 = None
face_recognition = None
np = None

# face_recognition (dlib) не thread-safe — глобальный lock для всех face-операций
_face_lock = threading.Lock()

def _import_libs():
    global cv2, face_recognition, np
    if cv2 is None:
        import cv2 as _c
        cv2 = _c
    if face_recognition is None:
        import face_recognition as _f
        face_recognition = _f
    if np is None:
        import numpy as _n
        np = _n


# ====== КОНФИГУРАЦИЯ ======

# Порог: distance < 0.35 -> (1-0.35)*100 = 65%
CONFIDENCE_DISTANCE_THRESHOLD = 0.35
COMPARE_FACES_TOLERANCE = 0.65
DEBOUNCE_MINUTES = 5

# Оптимизация: размер кадра для распознавания (меньше = быстрее)
RECOGNITION_WIDTH = 320  # px, оригинал масштабируется до этой ширины


# ====== СОСТОЯНИЕ ======

class State:
    def __init__(self):
        self.running = False
        self.threads = []           # Потоки только для РАБОТАЮЩИХ камер
        self.encodings = []
        self.names = []
        self.ids = []
        self.last_seen = {}
        self.result = None          # Последний результат (любой камеры)
        self.result_cam = None      # Какая камера распознала
        self.per_cam_results = {}   # {cam_label: result}
        self.logs = deque(maxlen=100)
        self.debug = deque(maxlen=50)
        self.error = None
        self.no_face_frames = {}    # {cam_label: count}
        self.active_cameras = []    # Список работающих камер [1] или [1,2]


state = State()


def _log(msg):
    ts = datetime.now().strftime("%H:%M:%S")
    line = f"[{ts}] {msg}"
    state.debug.append(line)
    print(f"[RE] {line}")


def _load_encodings():
    from database import get_db_connection
    state.encodings = []
    state.names = []
    state.ids = []

    try:
        with get_db_connection() as conn:
            c = conn.cursor()
            c.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='face_encodings'")
            if not c.fetchone():
                state.error = "База не инициализирована"
                return False

            # Проверяем наличие столбца photo_number (для совместимости со старыми базами)
            has_photo_number = False
            try:
                c.execute("SELECT photo_number FROM face_encodings LIMIT 1")
                has_photo_number = True
            except Exception:
                pass

            # Запрос с ORDER BY photo_number если есть, иначе без него
            if has_photo_number:
                c.execute("""
                    SELECT fe.student_id, fe.encoding, s.full_name, fe.photo_number
                    FROM face_encodings fe
                    JOIN students s ON fe.student_id = s.id
                    ORDER BY s.full_name, fe.photo_number
                """)
            else:
                c.execute("""
                    SELECT fe.student_id, fe.encoding, s.full_name
                    FROM face_encodings fe
                    JOIN students s ON fe.student_id = s.id
                    ORDER BY s.full_name
                """)
            rows = c.fetchall()
            if not rows:
                state.error = "Нет студентов. Зарегистрируйте через сайт."
                return False

            loaded = 0
            for row in rows:
                try:
                    enc = pickle.loads(row['encoding'])
                    if isinstance(enc, np.ndarray) and enc.shape == (128,):
                        state.encodings.append(enc)
                        state.names.append(row['full_name'])
                        state.ids.append(row['student_id'])
                        loaded += 1
                except Exception:
                    pass

            _log(f"Загружено {loaded} encodings ({len(set(state.names))} студентов)")
            for n in sorted(set(state.names)):
                cnt = state.names.count(n)
                _log(f"  - {n} ({cnt} фото)")

            if loaded == 0:
                state.error = "Encodings повреждены"
                return False
            state.error = None
            return True

    except Exception as e:
        _log(f"[!] Ошибка БД: {e}")
        state.error = str(e)
        return False


def _get_camera(num=1):
    """Получить камеру по номеру."""
    import camera_stream
    return camera_stream.get_camera(num)


def _recognize(frame):
    """Распознать лицо. Оптимизировано: resize до 320px, num_jitters=0. Thread-safe."""
    if not state.encodings:
        return None, None, None

    # Проверка кадра
    if frame is None or frame.size == 0:
        return None, None, None

    with _face_lock:
        # Оптимизация: уменьшаем кадр для быстрого распознавания
        h, w = frame.shape[:2]
        if w > RECOGNITION_WIDTH:
            scale = RECOGNITION_WIDTH / w
            new_w = RECOGNITION_WIDTH
            new_h = int(h * scale)
            small = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
        else:
            small = frame

        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        face_locs = face_recognition.face_locations(rgb, model='hog')
        if not face_locs:
            return None, None, None

        # num_jitters=0 — быстрее, достаточно для распознавания
        encs = face_recognition.face_encodings(rgb, face_locs, num_jitters=0)
        if not encs:
            return None, None, None

        face_enc = encs[0]
        distances = face_recognition.face_distance(state.encodings, face_enc)

        best = np.argmin(distances)
        best_dist = float(distances[best])

        matches = face_recognition.compare_faces(
            state.encodings, face_enc, tolerance=COMPARE_FACES_TOLERANCE
        )

        if matches[best] and best_dist < CONFIDENCE_DISTANCE_THRESHOLD:
            return state.names[best], state.ids[best], best_dist

        return 'Unknown', None, best_dist


def _log_to_db(student_id, name, confidence):
    """Записать в attendance_logs (1 раз в 5 минут)."""
    from database import log_attendance
    now = datetime.now()
    last = state.last_seen.get(student_id)
    if last and (now - last) < timedelta(minutes=DEBOUNCE_MINUTES):
        return False

    success = log_attendance(student_id, name, confidence, None)
    if success:
        state.last_seen[student_id] = now
        conf_pct = (1 - confidence) * 100
        entry = {
            'name': name,
            'student_id': student_id,
            'time': now.strftime("%H:%M:%S"),
            'confidence': f"{conf_pct:.1f}%"
        }
        state.logs.appendleft(entry)
        _log(f"В ЖУРНАЛ: {name} {entry['time']}")
    return success


def _update_result(name, sid, conf, cam_label):
    conf_pct = (1 - conf) * 100
    now_str = datetime.now().strftime("%H:%M:%S")

    if name == 'Unknown':
        res = {
            'name': 'Unknown',
            'confidence': f"{conf_pct:.1f}% - не в базе",
            'status': 'unknown',
            'cam': cam_label,
            'time': now_str
        }
    else:
        _log(f"РАСПОЗНАН: {name} ({conf_pct:.0f}%) [{cam_label}]")
        res = {
            'name': name,
            'student_id': sid,
            'confidence': f"{conf_pct:.1f}%",
            'status': 'recognized',
            'cam': cam_label,
            'time': now_str
        }
        _log_to_db(sid, name, conf)

    state.per_cam_results[cam_label] = res
    # Глобальный результат - от камеры которая распознала known face
    if name != 'Unknown':
        state.result = res
        state.result_cam = cam_label


def _cam_loop(cam_num):
    """Цикл распознавания для одной камеры. Выходит если камера не работает 30 сек."""
    _import_libs()
    cam = _get_camera(cam_num)
    cam_label = cam.label if cam else f"Cam{cam_num}"
    state.no_face_frames[cam_label] = 0

    _log(f"Поток {cam_label} запущен")
    frame_count = 0
    offline_count = 0  # Счетчик кадров когда камера offline

    try:
        while state.running:
            if cam is None or not cam.running:
                offline_count += 1
                if offline_count > 600:  # ~30 сек (по 0.05с)
                    _log(f"{cam_label} offline 30сек - поток завершается")
                    break
                time.sleep(0.05)
                continue

            offline_count = 0  # Сброс счетчика

            frame = cam.get_frame_for_save()
            if frame is None:
                time.sleep(0.005)
                continue

            # Оптимизация: распознаём каждый 3-й кадр (~10-15 FPS вместо 30)
            frame_count += 1
            if frame_count % 3 == 0:
                try:
                    name, sid, conf = _recognize(frame)
                    if name is None:
                        state.no_face_frames[cam_label] = state.no_face_frames.get(cam_label, 0) + 1
                        if state.no_face_frames[cam_label] >= 30:
                            if cam_label in state.per_cam_results:
                                del state.per_cam_results[cam_label]
                            if state.result_cam == cam_label:
                                state.result = None
                                state.result_cam = None
                            state.no_face_frames[cam_label] = 0
                    else:
                        state.no_face_frames[cam_label] = 0
                        _update_result(name, sid, conf, cam_label)
                except Exception as e:
                    _log(f"Ошибка {cam_label}: {e}")

            time.sleep(0.003)
    except Exception as e:
        _log(f"[!] Поток {cam_label} упал: {e}")
    finally:
        _log(f"Поток {cam_label} остановлен")


def _try_start_camera(cam_num):
    """Попытаться запустить одну камеру. Возвращает True если запущена."""
    try:
        import camera_config as cfg
        import camera_stream as cs
        cam = _get_camera(cam_num)
        if cam.running:
            _log(f"Камера #{cam_num} уже работает")
            return True

        cam_cfg = cfg.get_camera_config(cam_num)
        _log(f"Поиск камеры #{cam_num} ({cam_cfg.get('type', '?')})...")
        found = cs.find_camera_for_config(cam_cfg)
        if found:
            ok = cam.start(found)
            if ok:
                _log(f"Камера #{cam_num} запущена ({found.get('type','?')})")
                return True
            else:
                _log(f"Камера #{cam_num} не запустилась (start=False)")
                return False
        else:
            _log(f"Камера #{cam_num} не найдена в сети - пропускаем")
            return False
    except Exception as e:
        _log(f"[!] Ошибка запуска камеры #{cam_num}: {e}")
        return False


# ====== API ======

def start(camera_id=None):
    """Запустить распознавание. Работает с 1 или 2 камерами."""
    if state.running:
        return True, "Уже работает"
    _import_libs()
    if not _load_encodings():
        return False, state.error or "Нет студентов"

    # Пробуем запустить камеры, собираем список работающих
    working_cams = []
    for cam_num in [1, 2]:
        ok = _try_start_camera(cam_num)
        if ok:
            working_cams.append(cam_num)
        time.sleep(0.2)

    if not working_cams:
        return False, "Ни одна камера не найдена. Проверьте подключение и camera_config.py"

    state.active_cameras = working_cams
    state.running = True
    state.threads = []
    state.per_cam_results = {}
    state.no_face_frames = {}

    # Создаем потоки ТОЛЬКО для работающих камер
    for cam_num in working_cams:
        t = threading.Thread(target=_cam_loop, args=(cam_num,), daemon=True)
        t.start()
        state.threads.append(t)
        time.sleep(0.1)

    cam_names = ', '.join([f"#{c}" for c in working_cams])
    _log(f"Порог: < {CONFIDENCE_DISTANCE_THRESHOLD} ({(1-CONFIDENCE_DISTANCE_THRESHOLD)*100:.0f}%) — распознавание от 65%")
    _log(f"Камеры: {cam_names}")
    _log(f"Жду {len(set(state.names))} студентов ({len(state.names)} encodings)...")
    return True, f"Запущено ({len(working_cams)} камер: {cam_names})"


def stop():
    """Остановить распознавание."""
    state.running = False
    for t in state.threads:
        if t:
            t.join(timeout=2)
    state.threads = []
    state.result = None
    state.result_cam = None
    state.per_cam_results = {}
    state.no_face_frames = {}
    state.active_cameras = []
    return True, "Остановлено"


def get_status():
    from database import get_attendance_logs
    today = datetime.now().strftime("%Y-%m-%d")
    db_logs = []
    try:
        db_logs = get_attendance_logs(date=today, limit=20)
    except Exception:
        pass

    cam_status = {}
    for cam_num in [1, 2]:
        try:
            cam = _get_camera(cam_num)
            cam_status[f"cam{cam_num}"] = cam.running if cam else False
        except Exception:
            cam_status[f"cam{cam_num}"] = False

    return {
        'running': state.running,
        'active_cameras': state.active_cameras,
        'students_count': len(set(state.names)),
        'encodings_count': len(state.names),
        'names': sorted(set(state.names)),
        'result': state.result,
        'result_cam': state.result_cam,
        'cameras': cam_status,
        'today_logs': list(state.logs),
        'db_logs': db_logs,
        'debug': list(state.debug),
        'error': state.error
    }


def clear_log_buffer(student_id=None):
    if student_id is None:
        state.logs.clear()
        state.last_seen.clear()
        state.per_cam_results.clear()
        _log("Буферы очищены")
        return True
    else:
        removed = False
        state.logs = deque([l for l in state.logs if l.get('student_id') != student_id], maxlen=100)
        if student_id in state.last_seen:
            del state.last_seen[student_id]
            removed = True
        return removed
