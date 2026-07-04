#!/usr/bin/python3
"""
Веб-интерфейс для системы учета посещаемости.
Flask-приложение: дашборд, журнал, камера, регистрация через сайт.
Windows: DirectShow (CAP_DSHOW). Linux: V4L2.
2 камеры: Hikvision RTSP + USB, работают одновременно.
"""

import os
import io
import base64
import pickle
import threading
import time
from pathlib import Path
from datetime import datetime
from flask import Flask, render_template, jsonify, request, send_from_directory, Response

# numpy нужен для error frames
import numpy as np

# База данных (импортируется всегда — чистый Python)
from database import (
    get_db_connection,
    get_attendance_logs,
    get_attendance_stats,
    get_all_students,
    get_student_by_id,
    delete_student,
    delete_log,
    add_student,
    save_face_encoding,
    clear_student_encodings,
    init_database,
    load_encodings_cache
)

# === Ленивый импорт camera_stream ===
_camera_stream_module = None
def _get_camera_stream():
    global _camera_stream_module
    if _camera_stream_module is None:
        import camera_stream as _cs
        _camera_stream_module = _cs
    return _camera_stream_module


def _get_camera(cam_num=1):
    """Получить камеру по номеру (лениво)."""
    return _get_camera_stream().get_camera(cam_num)


def _generate_mjpeg_frames(cam):
    """Генератор MJPEG."""
    return _get_camera_stream().generate_mjpeg_frames(cam)


app = Flask(__name__)
app.config['JSON_AS_ASCII'] = False
app.config['SECRET_KEY'] = os.urandom(24)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

KNOWN_FACES_DIR = Path("known_faces")


# ==================== СТРАНИЦЫ ====================

@app.route("/")
def index():
    today = datetime.now().strftime("%Y-%m-%d")
    stats = get_attendance_stats(today)
    recent_logs = get_attendance_logs(date=today, limit=20)
    students = get_all_students()
    return render_template("index.html", stats=stats, logs=recent_logs,
                           students=students, today=today)


@app.route("/logs")
def logs_page():
    date = request.args.get('date', '')
    group = request.args.get('group', '')
    search = request.args.get('search', '')
    logs = get_attendance_logs(
        date=date if date else None,
        group_name=group if group else None,
        student_name=search if search else None,
        limit=500
    )
    students = get_all_students()
    groups = sorted(set(s.get('group_name', '') for s in students
                        if s.get('group_name')))
    return render_template("logs.html", logs=logs, groups=groups,
                           date=date, group=group, search=search)


@app.route("/students")
def students_page():
    students = get_all_students()
    return render_template("students.html", students=students)


@app.route("/students/<int:student_id>")
def student_detail(student_id):
    student = get_student_by_id(student_id)
    if not student:
        return render_template("error.html", message="Студент не найден"), 404
    logs = get_attendance_logs(student_name=student['full_name'], limit=100)

    # Получаем ВСЕ фото студента из known_faces/
    import os as _os
    import re as _re
    photos = []
    if student.get('full_name'):
        safe_name = student['full_name'].replace(' ', '_').replace('/', '_')
        photo_dir = _os.path.join('known_faces', safe_name)
        if _os.path.isdir(photo_dir):
            for f in sorted(_os.listdir(photo_dir)):
                if f.lower().endswith(('.jpg', '.jpeg', '.png')):
                    m = _re.search(r'(\d+)', f)
                    num = int(m.group(1)) if m else len(photos) + 1
                    photos.append({'path': _os.path.join(photo_dir, f), 'number': num})

    # Получаем ВСЕ encodings для студента
    encodings_info = []
    try:
        with get_db_connection() as conn:
            c = conn.cursor()
            c.execute(
                "SELECT id, photo_number, created_at FROM face_encodings WHERE student_id = ? ORDER BY photo_number",
                (student_id,)
            )
            for row in c.fetchall():
                encodings_info.append(dict(row))
    except Exception:
        pass

    # Связываем фото с encodings
    for i, photo in enumerate(photos):
        if i < len(encodings_info):
            photo['encoding_id'] = encodings_info[i]['id']

    return render_template("student_detail.html",
                           student=student,
                           logs=logs,
                           photos=photos,
                           photo_count=len(photos),
                           encodings_count=len(encodings_info))


@app.route("/camera")
def camera_page():
    """Страница камеры — данные из camera_config.py (без попытки подключения)."""
    import camera_config as cfg
    cameras = []
    try:
        from urllib.parse import urlparse
        for i in [1, 2]:
            cam_cfg = cfg.get_camera_config(i)
            info = {
                'cam_num': i,
                'cam_type': cam_cfg['type'],
                'label': cam_cfg['label'],
                'source': cam_cfg.get('rtsp_url' if cam_cfg['type'] == 'rtsp' else 'usb_index', ''),
            }
            if cam_cfg['type'] == 'rtsp' and cam_cfg.get('rtsp_url'):
                parsed = urlparse(cam_cfg['rtsp_url'])
                channel = '101'
                path = parsed.path or ''
                if 'Channels' in path:
                    parts = path.split('/')
                    for p in parts:
                        if p.isdigit():
                            channel = p
                            break
                info.update({
                    'host': parsed.hostname or 'unknown',
                    'port': parsed.port or 554,
                    'channel': channel,
                    'rtsp_url': cam_cfg['rtsp_url']
                })
            cameras.append(info)
    except Exception:
        pass
    return render_template("camera.html", cameras=cameras)


@app.route("/register-web")
def register_web_page():
    students = get_all_students()
    groups = sorted(set(
        s.get('group_name', '') for s in students
        if s.get('group_name') and s.get('group_name') != 'Не указана'
    ))
    return render_template("register_web.html", groups=groups)


# ==================== REST API ====================

@app.route("/api/logs")
def api_logs():
    date = request.args.get('date')
    group = request.args.get('group')
    limit = request.args.get('limit', 500, type=int)
    logs = get_attendance_logs(date=date, group_name=group, limit=limit)
    return jsonify({'status': 'success', 'count': len(logs), 'data': logs})


@app.route("/api/logs/<int:log_id>", methods=['DELETE'])
def api_delete_log(log_id):
    """Удалить одну запись из журнала."""
    try:
        # Удаляем из БД
        deleted = delete_log(log_id)
        if deleted:
            return jsonify({'status': 'success', 'message': 'Запись удалена'})
        else:
            return jsonify({'status': 'error', 'message': 'Запись не найдена'}), 404
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'status': 'error', 'message': str(e)}), 500


@app.route("/api/logs/clear", methods=['POST'])
def api_clear_logs():
    """Очистить все записи журнала за указанную дату (или все)."""
    try:
        data = request.get_json(silent=True) or {}
        date = data.get('date')

        with get_db_connection() as conn:
            c = conn.cursor()
            if date:
                c.execute("DELETE FROM attendance_logs WHERE DATE(entry_time) = ?",
                          (date,))
            else:
                c.execute("DELETE FROM attendance_logs")
            count = c.rowcount

        # Очищаем внутренние буферы recognition_engine
        try:
            re = _get_recognition_engine()
            if hasattr(re, 'clear_log_buffer'):
                re.clear_log_buffer()
        except Exception:
            pass

        return jsonify({'status': 'success', 'message': f'Удалено {count} записей'})
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'status': 'error', 'message': str(e)}), 500


@app.route("/api/camera/detect")
def api_camera_detect():
    """Определить доступные камеры."""
    try:
        cs = _get_camera_stream()
        cameras = cs.detect_cameras()
        return jsonify({'status': 'success', 'cameras': cameras})
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'status': 'error', 'message': str(e)}), 500


@app.route("/api/camera/select", methods=['POST'])
def api_camera_select():
    """Сохранить выбор камеры."""
    try:
        import camera_config as cfg
        data = request.get_json(silent=True) or {}
        cam_num = int(data.get('cam_num', 1))
        cam_type = data.get('type', 'rtsp')
        cs = _get_camera_stream()
        cam = cs.get_camera(cam_num)

        if cam_type == 'rtsp':
            cam_cfg = cfg.get_camera_config(cam_num)
            cam.cam_info = {'type': 'rtsp', 'source': cam_cfg.get('rtsp_url', cfg.CAM1_RTSP_URL)}
        else:
            usb_idx = data.get('usb_index', -1)
            if usb_idx >= 0:
                cam.cam_info = {'type': 'usb', 'source': int(usb_idx)}
            else:
                usb_id = cs.find_working_usb_camera()
                if usb_id is None:
                    return jsonify({'status': 'error', 'message': f'USB камера #{cam_num} не найдена'}), 400
                cam.cam_info = {'type': 'usb', 'source': usb_id}

        was_running = cam.running
        return jsonify({
            'status': 'success',
            'message': f"Камера #{cam_num} {cam_type} выбрана" + (". Нажмите СТОП затем СТАРТ." if was_running else ""),
            'need_restart': was_running
        })
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'status': 'error', 'message': str(e)}), 500


@app.route("/api/stats")
def api_stats():
    date = request.args.get('date')
    stats = get_attendance_stats(date)
    return jsonify({'status': 'success', 'data': stats})


@app.route("/api/students")
def api_students():
    students = get_all_students()
    safe_students = []
    for s in students:
        safe = {k: v for k, v in s.items() if k != 'encoding'}
        safe_students.append(safe)
    return jsonify({'status': 'success', 'count': len(safe_students),
                    'data': safe_students})


@app.route("/api/students/<int:student_id>/logs")
def api_student_logs(student_id):
    student = get_student_by_id(student_id)
    if not student:
        return jsonify({'status': 'error', 'message': 'Студент не найден'}), 404
    logs = get_attendance_logs(student_name=student['full_name'], limit=200)
    return jsonify({'status': 'success', 'student': student['full_name'],
                    'count': len(logs), 'data': logs})


@app.route("/api/students/<int:student_id>", methods=['DELETE'])
def api_delete_student(student_id):
    student = get_student_by_id(student_id)
    if not student:
        return jsonify({'status': 'error', 'message': 'Студент не найден'}), 404
    delete_student(student_id)
    return jsonify({'status': 'success',
                    'message': f'Студент {student["full_name"]} удален'})


# ==================== ВИДЕОПОТОК ====================

def _make_error_frame(text_lines):
    """Создать MJPEG с текстом ошибки."""
    import cv2
    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    y = 180
    for line in text_lines:
        cv2.putText(blank, line, (40, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        y += 40
    ret, jpeg = cv2.imencode('.jpg', blank)
    if ret:
        fb = jpeg.tobytes()
        return (b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: '
                + str(len(fb)).encode() + b'\r\n\r\n' + fb + b'\r\n')
    return b''


@app.route("/api/video_feed/<int:cam_num>")
def video_feed(cam_num=1):
    """MJPEG видеопоток для камеры 1 или 2. Запускает камеру сразу без блокирующего теста."""
    try:
        import camera_config as cfg
        cam = _get_camera(cam_num)

        if not cam.running:
            cs = _get_camera_stream()
            cam_cfg = cfg.get_camera_config(cam_num)
            # НЕ тестируем камеру — запускаем сразу по конфигу
            if cam_cfg['type'] == 'rtsp':
                source_info = {'type': 'rtsp', 'source': cam_cfg['rtsp_url']}
            else:
                usb_idx = cam_cfg.get('usb_index', -1)
                if usb_idx >= 0:
                    source_info = {'type': 'usb', 'source': usb_idx}
                else:
                    # Автопоиск USB
                    usb_id = cs.find_working_usb_camera()
                    if usb_id is None:
                        return Response(
                            iter([_make_error_frame([
                                f"Camera #{cam_num} not found",
                                "Check camera_config.py",
                                "USB camera unavailable"
                            ])]),
                            mimetype='multipart/x-mixed-replace; boundary=frame'
                        )
                    source_info = {'type': 'usb', 'source': usb_id}

            ok = cam.start(source_info)
            if not ok:
                return Response(
                    iter([_make_error_frame([
                        f"Camera #{cam_num} failed to start",
                        f"Type: {cam_cfg.get('type', '?')}",
                        "Check connection and config"
                    ])]),
                    mimetype='multipart/x-mixed-replace; boundary=frame'
                )

        return Response(
            _generate_mjpeg_frames(cam),
            mimetype='multipart/x-mixed-replace; boundary=frame'
        )
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"[VIDEO_FEED] CRASH: {e}")
        return Response(
            iter([_make_error_frame([
                "SERVER ERROR 500",
                str(e)[:50]
            ])]),
            mimetype='multipart/x-mixed-replace; boundary=frame'
        )


# Legacy endpoint
@app.route("/api/video_feed")
def video_feed_legacy():
    return video_feed(cam_num=1)


@app.route("/api/camera/snapshot", methods=['POST'])
def camera_snapshot():
    """Сделать снимок с выбранной камеры (1 или 2)."""
    try:
        import camera_config as cfg
        data = request.get_json(silent=True) or {}
        cam_num = int(data.get('cam_num', 1))
        camera_type = data.get('camera_type', 'rtsp')

        cam = _get_camera(cam_num)
        cs = _get_camera_stream()

        # Сохраняем выбор
        cam_cfg = cfg.get_camera_config(cam_num)
        if camera_type == 'rtsp':
            cam.cam_info = {'type': 'rtsp', 'source': cam_cfg.get('rtsp_url', cfg.CAM1_RTSP_URL)}
        else:
            usb_idx = data.get('usb_index', -1)
            if usb_idx >= 0:
                cam.cam_info = {'type': 'usb', 'source': int(usb_idx)}
            else:
                usb_id = cs.find_working_usb_camera()
                if usb_id is None:
                    return jsonify({'status': 'error', 'message': f'USB камера #{cam_num} не найдена'}), 400
                cam.cam_info = {'type': 'usb', 'source': usb_id}

        # Запускаем если не запущена
        if not cam.running:
            ok = cam.start(cam.cam_info)
            if not ok:
                return jsonify({'status': 'error', 'message': f'Камера #{cam_num} не запустилась'}), 500
            time.sleep(0.5)

        frame = cam.get_frame_for_save()
        if frame is None:
            return jsonify({'status': 'error', 'message': 'Нет кадра'}), 500

        ret, jpeg = np_cv2_encode(frame)
        if not ret:
            return jsonify({'status': 'error', 'message': 'Ошибка кодирования'}), 500

        img_b64 = base64.b64encode(jpeg).decode('utf-8')
        return jsonify({'status': 'success',
                        'image': f'data:image/jpeg;base64,{img_b64}',
                        'cam': cam_num})
    except RuntimeError as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'status': 'error', 'message': f'Ошибка: {str(e)}'}), 500


def np_cv2_encode(frame):
    """Кодирование кадра в JPEG через cv2."""
    import cv2
    ret, jpeg = cv2.imencode('.jpg', frame,
                              [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    return ret, jpeg.tobytes() if ret else None


# ==================== РЕГИСТРАЦИЯ ЧЕРЕЗ САЙТ ====================

@app.route("/api/register", methods=['POST'])
def api_register_student():
    """
    Регистрация студента через сайт.
    Принимает: name, group, photos[] (base64)
    Thread-safe: использует _face_lock из recognition_engine.
    """
    try:
        data = request.get_json()
        if not data:
            return jsonify({'status': 'error', 'message': 'Нет данных'}), 400

        full_name = data.get('name', '').strip()
        group_name = data.get('group', '').strip() or 'Не указана'
        photos_b64 = data.get('photos', [])

        # Валидация входных
        if not full_name or len(full_name) < 3:
            return jsonify({'status': 'error', 'message': 'ФИО минимум 3 символа'}), 400
        if not isinstance(photos_b64, list) or len(photos_b64) == 0:
            return jsonify({'status': 'error', 'message': 'Загрузите фото (массив base64)'}), 400

        # Проверяем библиотеки
        try:
            import cv2
            import face_recognition
            import numpy as np
        except ImportError as e:
            return jsonify({
                'status': 'error',
                'message': f'Библиотека не установлена: {e.name}',
                'fix': 'pip install -r requirements.txt'
            }), 500

        # Thread-safe lock для face_recognition (dlib не thread-safe)
        try:
            import recognition_engine as _re
            _face_lock = _re._face_lock
        except Exception:
            import threading
            _face_lock = threading.Lock()

        safe_name = full_name.replace(' ', '_').replace('/', '_')
        student_folder = KNOWN_FACES_DIR / safe_name
        student_folder.mkdir(parents=True, exist_ok=True)

        encodings = []
        saved_paths = []

        for i, photo_b64 in enumerate(photos_b64):
            if not isinstance(photo_b64, str):
                continue
            try:
                if ',' in photo_b64:
                    photo_b64 = photo_b64.split(',')[1]
                img_data = base64.b64decode(photo_b64)
                if len(img_data) == 0:
                    continue
                img_array = np.frombuffer(img_data, dtype=np.uint8)
                img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
                if img is None or img.size == 0:
                    continue

                timestamp = datetime.now().strftime("%H%M%S")
                filename = f"photo_{i+1}_{timestamp}.jpg"
                filepath = student_folder / filename
                cv2.imwrite(str(filepath), img)
                saved_paths.append(str(filepath))

                # Thread-safe face_recognition
                with _face_lock:
                    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    face_locs = face_recognition.face_locations(rgb, model='hog')
                    if face_locs:
                        face_encs = face_recognition.face_encodings(rgb, face_locs, num_jitters=0)
                        if face_encs:
                            encodings.append(face_encs[0])
            except Exception:
                continue

        if not encodings:
            return jsonify({
                'status': 'error',
                'message': 'Не удалось извлечь лицо ни с одного фото'
            }), 400

        avg_encoding = np.mean(encodings, axis=0)
        main_photo = saved_paths[0] if saved_paths else None

        existing = get_all_students()
        for student in existing:
            if student['full_name'].lower() == full_name.lower():
                clear_student_encodings(student['id'])
                break

        student_id = add_student(full_name, group_name, avg_encoding, main_photo)

        for i, enc in enumerate(encodings):
            save_face_encoding(student_id, enc, source=f'web_photo_{i+1}')
        save_face_encoding(student_id, avg_encoding, source='web_avg')

        return jsonify({
            'status': 'success',
            'message': 'Студент зарегистрирован',
            'student': {
                'id': student_id,
                'full_name': full_name,
                'group_name': group_name,
                'photos': len(photos_b64),
                'encodings': len(encodings)
            }
        })
    except Exception as e:
        return jsonify({'status': 'error', 'message': f'Ошибка БД: {str(e)}'}), 500


@app.route("/api/register-from-camera", methods=['POST'])
def api_register_from_camera():
    """Регистрация со снимков выбранной камеры. Thread-safe через _face_lock."""
    import camera_config as cfg
    data = request.get_json()
    if not data:
        return jsonify({'status': 'error', 'message': 'Нет данных'}), 400

    full_name = data.get('name', '').strip()
    group_name = data.get('group', '').strip() or 'Не указана'
    snapshot_count = min(int(data.get('snapshot_count', 3)), 10)
    cam_num = int(data.get('cam_num', 1))

    if not full_name or len(full_name) < 3:
        return jsonify({'status': 'error', 'message': 'ФИО минимум 3 символа'}), 400

    try:
        import cv2
        import face_recognition
        import numpy as np
    except ImportError as e:
        return jsonify({
            'status': 'error',
            'message': f'Библиотека не установлена: {e.name}',
            'fix': 'pip install -r requirements.txt'
        }), 500

    # Thread-safe lock для face_recognition (dlib не thread-safe)
    try:
        import recognition_engine as _re
        _face_lock = _re._face_lock
    except Exception:
        import threading
        _face_lock = threading.Lock()

    try:
        cam = _get_camera(cam_num)
        if not cam.running:
            cam_cfg = cfg.get_camera_config(cam_num)
            cs = _get_camera_stream()
            found = cs.find_camera_for_config(cam_cfg)
            if found is None:
                return jsonify({'status': 'error',
                                'message': f'Камера #{cam_num} не найдена'}), 500
            cam.start(found)
            time.sleep(0.5)
    except RuntimeError as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500

    safe_name = full_name.replace(' ', '_').replace('/', '_')
    student_folder = KNOWN_FACES_DIR / safe_name
    student_folder.mkdir(parents=True, exist_ok=True)

    encodings = []
    saved_paths = []

    for i in range(snapshot_count):
        try:
            frame = cam.get_frame_for_save()
            if frame is None or frame.size == 0:
                time.sleep(0.1)
                continue

            timestamp = datetime.now().strftime("%H%M%S")
            filename = f"camera_{i+1}_{timestamp}.jpg"
            filepath = student_folder / filename
            cv2.imwrite(str(filepath), frame)
            saved_paths.append(str(filepath))

            # Thread-safe face_recognition
            with _face_lock:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                face_locs = face_recognition.face_locations(rgb, model='hog')
                if face_locs:
                    face_encs = face_recognition.face_encodings(rgb, face_locs, num_jitters=0)
                    if face_encs:
                        encodings.append(face_encs[0])
        except Exception:
            pass

        time.sleep(0.5)

    if not encodings:
        return jsonify({
            'status': 'error',
            'message': 'Не удалось извлечь лицо'
        }), 400

    avg_encoding = np.mean(encodings, axis=0)
    main_photo = saved_paths[0] if saved_paths else None

    try:
        existing = get_all_students()
        for student in existing:
            if student['full_name'].lower() == full_name.lower():
                clear_student_encodings(student['id'])
                break

        student_id = add_student(full_name, group_name, avg_encoding, main_photo)

        for i, enc in enumerate(encodings):
            save_face_encoding(student_id, enc, source=f'webcam_{i+1}')
        save_face_encoding(student_id, avg_encoding, source='webcam_avg')

        return jsonify({
            'status': 'success',
            'student': {
                'id': student_id,
                'full_name': full_name,
                'group_name': group_name,
                'snapshots': len(saved_paths),
                'encodings': len(encodings)
            }
        })
    except Exception as e:
        return jsonify({'status': 'error', 'message': f'Ошибка БД: {str(e)}'}), 500


# ==================== СТАТИКА ====================

@app.route("/screenshots/<path:filename>")
def serve_screenshot(filename):
    return send_from_directory('screenshots', filename)


@app.route("/known_faces/<path:filename>")
def serve_photo(filename):
    return send_from_directory('known_faces', filename)


# ==================== ОШИБКИ ====================

@app.errorhandler(404)
def not_found(e):
    return render_template("error.html", message="Страница не найдена"), 404


@app.errorhandler(500)
def server_error(e):
    return render_template("error.html", message="Внутренняя ошибка сервера"), 500


# ==================== РАСПОЗНАВАНИЕ В РЕАЛЬНОМ ВРЕМЕНИ ====================

# Ленивый импорт recognition_engine
_recognition_engine = None

def _get_recognition_engine():
    global _recognition_engine
    if _recognition_engine is None:
        import recognition_engine as _re
        _recognition_engine = _re
    return _recognition_engine


@app.route("/recognition")
def recognition_page():
    """Страница распознавания в реальном времени."""
    students = get_all_students()
    return render_template("recognition.html", students_count=len(students))


@app.route("/api/recognition/start", methods=['POST'])
def api_recognition_start():
    """API: запустить распознавание. recognition_engine сам найдет и запустит доступные камеры."""
    try:
        re = _get_recognition_engine()
        success, message = re.start()
        if success:
            return jsonify({'status': 'success', 'message': message})
        else:
            return jsonify({'status': 'error', 'message': message}), 400
    except RuntimeError as e:
        return jsonify({
            'status': 'error',
            'message': str(e),
            'fix': 'Установите зависимости: pip install -r requirements.txt'
        }), 500
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'status': 'error', 'message': str(e)}), 500


@app.route("/api/recognition/reload", methods=['POST'])
def api_recognition_reload():
    """API: перезагрузить студентов."""
    try:
        re = _get_recognition_engine()
        if hasattr(re, '_load_encodings'):
            ok = re._load_encodings()
            return jsonify({'status': 'success' if ok else 'error'})
        return jsonify({'status': 'success', 'message': 'reload not needed'})
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500


@app.route("/api/recognition/stop", methods=['POST'])
def api_recognition_stop():
    """API: остановить распознавание и обе камеры."""
    try:
        re = _get_recognition_engine()
        success, message = re.stop()
        # Останавливаем обе камеры
        cs = _get_camera_stream()
        cs.stop_all_cameras()
        return jsonify({'status': 'success', 'message': message})
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'status': 'error', 'message': str(e)}), 500


@app.route("/api/recognition/status")
def api_recognition_status():
    """API: статус распознавания."""
    try:
        re = _get_recognition_engine()
        status = re.get_status()
        return jsonify({'status': 'success', 'data': status})
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'status': 'error', 'message': str(e)}), 500


# ==================== ЗАПУСК ====================

if __name__ == "__main__":
    print("=" * 50)
    print("  FaceAttendance — Веб-интерфейс")
    print("=" * 50)

    # Проверка Flask
    try:
        from flask import Flask
        print("[OK] Flask установлен")
    except ImportError:
        print("[!!] Flask НЕ установлен!")
        print("    Установите: pip3 install Flask")
        exit(1)

    # Проверка cv2 (предупреждение, не ошибка)
    try:
        import cv2
        print(f"[OK] OpenCV {cv2.__version__}")
    except ImportError:
        print("[!!] OpenCV НЕ установлен — камера не будет работать")
        print("    Установите: sudo apt-get install python3-opencv")
        print("    Или: bash install.sh")

    # Проверка БД + миграция
    if not Path("attendance.db").exists():
        print("[*] Создаю базу данных...")
        init_database()
    else:
        # Запускаем миграцию для существующей базы (добавляет photo_number если нужно)
        try:
            init_database()
        except Exception:
            pass

    print("")
    print("[+] Сайт:     http://127.0.0.1:5000")
    print("[+] Камера:   http://127.0.0.1:5000/camera")
    print("[+] Регистр.: http://127.0.0.1:5000/register-web")
    print("")

    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)