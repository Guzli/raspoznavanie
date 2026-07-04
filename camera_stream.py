#!/usr/bin/env python3
"""
2 камеры: Hikvision RTSP + USB. Windows/Linux.
Защита от segfault: каждая камера — отдельный VideoCapture в своём потоке.
FFmpeg операции (read/release) под глобальным локом.
"""

import os
import sys
import glob
import subprocess
import re
import threading
import time
import gc
import ctypes
from datetime import datetime
import platform

import camera_config as cfg

cv2 = None
IS_WINDOWS = platform.system() == "Windows"

# Глобальный лок ТОЛЬКО для cap.read() и cap.release()
# cv2.VideoCapture() создание — без лока (иначе deadlock)
_ffmpeg_lock = threading.Lock()


def _ensure_cv2():
    global cv2
    if cv2 is None:
        import cv2 as _cv2
        cv2 = _cv2
    return cv2


def _suppress_stderr():
    """Перенаправить stderr в /dev/null (Linux). Безопасно."""
    try:
        libc = ctypes.CDLL(None)
        libc.freopen(b"/dev/null", b"w", ctypes.c_void_p.in_dll(libc, "stderr"))
    except Exception:
        pass


# ====== ОБНАРУЖЕНИЕ КАМЕР ======

def get_usb_backend():
    if IS_WINDOWS:
        return cv2.CAP_DSHOW
    return cv2.CAP_V4L2


def test_rtsp_camera(rtsp_url, timeout_sec=5):
    cv2 = _ensure_cv2()
    _suppress_stderr()
    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
        "rtsp_transport;tcp|stimeout;2000000|max_delay;50000|"
        "fflags;discardcorrupt|flags;low_delay|err_detect;ignore_err|"
        "rw_timeout;5000000"
    )
    cap = cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)
    if not cap.isOpened():
        print(f"[CameraTest] Не открылось: {rtsp_url[:60]}...")
        return False, 0, 0
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    t0 = time.time()
    ok = False
    while time.time() - t0 < timeout_sec:
        with _ffmpeg_lock:
            ret, f = cap.read()
        if ret and f is not None and f.size > 0:
            h, w = f.shape[:2]
            cap.release(); gc.collect()
            return True, w, h
        time.sleep(0.2)
    cap.release(); gc.collect()
    print(f"[CameraTest] Таймаут: {rtsp_url[:60]}...")
    return False, 0, 0


def test_usb_camera(cam_id, timeout=3):
    cv2 = _ensure_cv2()
    backend = get_usb_backend()
    cap = cv2.VideoCapture(cam_id, backend)
    if not cap.isOpened():
        cap = cv2.VideoCapture(cam_id)
    if not cap.isOpened():
        return False, 0, 0
    t0 = time.time()
    while time.time() - t0 < timeout:
        with _ffmpeg_lock:
            ret, f = cap.read()
        if ret and f is not None and f.size > 0:
            h, w = f.shape[:2]
            cap.release(); gc.collect()
            return True, w, h
        time.sleep(0.1)
    cap.release(); gc.collect()
    return False, 0, 0


def find_working_usb_camera(exclude_indices=None):
    if exclude_indices is None: exclude_indices = []
    for idx in range(0, 5):
        if idx in exclude_indices:
            continue
        ok, w, h = test_usb_camera(idx, timeout=2)
        if ok:
            return idx
    return None


def find_camera_for_config(cam_config, exclude_usb=None):
    cam_type = cam_config.get('type', 'rtsp')
    if cam_type == 'rtsp':
        url = cam_config.get('rtsp_url', cfg.CAM1_RTSP_URL)
        ok, w, h = test_rtsp_camera(url)
        if ok:
            return {'type': 'rtsp', 'source': url, 'width': w, 'height': h}
    else:
        usb_idx = cam_config.get('usb_index', -1)
        if usb_idx >= 0:
            ok, w, h = test_usb_camera(usb_idx)
            if ok:
                return {'type': 'usb', 'source': usb_idx}
        idx = find_working_usb_camera(exclude_indices=exclude_usb or [])
        if idx is not None:
            return {'type': 'usb', 'source': idx}
    return None


def detect_cameras():
    result = []
    configs = cfg.get_all_cameras_config()
    used_usb = []
    for i, cam_cfg in enumerate(configs, 1):
        info = find_camera_for_config(cam_cfg, exclude_usb=used_usb)
        result.append({
            'id': cam_cfg['short'],
            'type': info['type'] if info else cam_cfg['type'],
            'name': cam_cfg['label'],
            'available': info is not None,
            'source': info['source'] if info else None,
            'resolution': f"{info['width']}x{info['height']}" if info else None,
            'config_type': cam_cfg['type']
        })
        if info and info['type'] == 'usb':
            used_usb.append(info['source'])
    return result


# ====== ПОТОКОВАЯ КАМЕРА ======

class CameraStream:
    """Одна камера. Все cap.read() под глобальным локом — защита от segfault."""

    def __init__(self, label="Camera"):
        self.label = label
        self.cap = None
        self.current_frame = None
        self.running = False
        self.thread = None
        self._frame_lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._cv2 = None
        self._fail_count = 0
        self.cam_info = {'type': 'unknown', 'source': 'none'}
        self._flip = True

    def _get_cv2(self):
        if self._cv2 is None:
            self._cv2 = _ensure_cv2()
        return self._cv2

    def _destroy_cap(self):
        if self.cap is not None:
            with _ffmpeg_lock:
                try:
                    self.cap.release()
                except Exception:
                    pass
            self.cap = None
            gc.collect()
            time.sleep(0.3)

    def _open_capture(self, cam_info):
        cv2 = self._get_cv2()
        ct = cam_info.get('type', 'usb')
        src = cam_info.get('source', 0)
        self.cam_info = cam_info

        if ct == 'rtsp':
            _suppress_stderr()
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
                "rtsp_transport;tcp|stimeout;2000000|max_delay;50000|"
                "fflags;discardcorrupt|flags;low_delay|err_detect;ignore_err|"
                "rw_timeout;5000000"
            )
            # VideoCapture БЕЗ лока — создание экземпляра, не чтение
            self.cap = cv2.VideoCapture(src, cv2.CAP_FFMPEG)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            self._flip = False
            print(f"[{self.label}] RTSP: {str(src)[:60]}...")
        else:
            cid = src if isinstance(src, int) else 0
            backend = get_usb_backend()
            self.cap = cv2.VideoCapture(cid, backend)
            if not self.cap.isOpened():
                self.cap = cv2.VideoCapture(cid)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            self._flip = True
            print(f"[{self.label}] USB: index={cid}")

        if not self.cap or not self.cap.isOpened():
            print(f"[{self.label}] VideoCapture не открылся")
            return False

        # Ждем первый кадр (под локом)
        t0 = time.time()
        while time.time() - t0 < 10.0:
            with _ffmpeg_lock:
                ret, f = self.cap.read()
            if ret and f is not None and f.size > 0:
                h, w = f.shape[:2]
                print(f"[{self.label}] Кадр: {w}x{h}")
                return True
            time.sleep(0.15)

        # Не получили кадр
        self._destroy_cap()
        print(f"[{self.label}] Нет кадра за 10 сек")
        return False

    def start(self, camera_source=None):
        if self.running:
            return True
        self._destroy_cap()
        if not camera_source:
            return False
        self.cam_info = camera_source
        ok = self._open_capture(camera_source)
        if not ok:
            return False

        self._stop_evt.clear()
        self._fail_count = 0
        self.current_frame = None
        self.running = True
        self.thread = threading.Thread(target=self._capture_loop, daemon=True)
        self.thread.start()
        print(f"[{self.label}] Работает ({self.cam_info['type']})")
        return True

    def _capture_loop(self):
        cv2 = self._get_cv2()
        no_frame_count = 0
        while self.running and not self._stop_evt.is_set():
            try:
                if self.cap is None:
                    break

                # ДРОП старых кадров: читаем 3 подряд, оставляем последний
                # Это убирает задержку буфера
                frame = None
                for _ in range(3):
                    with _ffmpeg_lock:
                        if self.cap and self.cap.isOpened():
                            ret, f = self.cap.read()
                            if ret and f is not None and f.size > 0:
                                frame = f
                        else:
                            break

                if frame is None:
                    no_frame_count += 1
                    if no_frame_count > 100:
                        no_frame_count = 0
                        print(f"[{self.label}] Потеря связи, переподключаем...")
                        self._reconnect()
                    time.sleep(0.05)
                    continue

                no_frame_count = 0

                # Resize до 640x480 для стабильности
                h, w = frame.shape[:2]
                if w > 640 or h > 480:
                    frame = cv2.resize(frame, (640, 480), interpolation=cv2.INTER_AREA)

                if self._flip:
                    frame = cv2.flip(frame, 1)

                # Overlay
                try:
                    ts = datetime.now().strftime("%H:%M:%S")
                    cv2.putText(frame, ts, (10, 25),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
                    cv2.putText(frame, f"[{self.label}]", (10, frame.shape[0] - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (128, 128, 255), 1)
                except Exception:
                    pass

                with self._frame_lock:
                    self.current_frame = frame

            except Exception:
                time.sleep(0.05)

    def _reconnect(self):
        try:
            src = self.cam_info.get('source', '')
            ct = self.cam_info.get('type', 'rtsp')
            cv2 = self._get_cv2()
            self._destroy_cap()
            if ct == 'rtsp':
                _suppress_stderr()
                os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
                    "rtsp_transport;tcp|max_delay;50000|"
                    "fflags;discardcorrupt|err_detect;ignore_err"
                )
                self.cap = cv2.VideoCapture(src, cv2.CAP_FFMPEG)
            else:
                backend = get_usb_backend()
                self.cap = cv2.VideoCapture(src, backend)
        except Exception:
            pass

    def get_frame_bytes(self):
        cv2 = self._get_cv2()
        with self._frame_lock:
            if self.current_frame is None:
                return None
            try:
                ret, jpeg = cv2.imencode('.jpg', self.current_frame,
                                          [int(cv2.IMWRITE_JPEG_QUALITY), 70])
                return jpeg.tobytes() if ret else None
            except Exception:
                return None

    def get_frame_for_save(self):
        with self._frame_lock:
            if self.current_frame is None:
                return None
            try:
                return self.current_frame.copy()
            except Exception:
                return None

    def stop(self):
        self.running = False
        self._stop_evt.set()
        if self.thread:
            self.thread.join(timeout=3)
            self.thread = None
        self._destroy_cap()
        with self._frame_lock:
            self.current_frame = None
        print(f"[{self.label}] Остановлена.")


def generate_mjpeg_frames(camera_stream):
    """Генератор MJPEG. Быстрый — ~25 FPS, с дропом дубликатов."""
    boundary = b'frame'
    error_count = 0
    last_hash = None  # Дропаем дублирующиеся кадры
    while camera_stream.running:
        try:
            fb = camera_stream.get_frame_bytes()
            if fb is None:
                error_count += 1
                if error_count > 100:
                    break
                time.sleep(0.02)
                continue

            # Дроп дубликатов (одинаковые кадры — камера зависла)
            h = hash(fb[:1024]) if len(fb) > 1024 else hash(fb)
            if h == last_hash:
                time.sleep(0.01)
                continue
            last_hash = h
            error_count = 0

            yield (b'--' + boundary + b'\r\n'
                   b'Content-Type: image/jpeg\r\n'
                   b'Content-Length: ' + str(len(fb)).encode() + b'\r\n\r\n'
                   + fb + b'\r\n')
            time.sleep(0.02)  # ~50 FPS max
        except Exception:
            break


# ====== ДВЕ КАМЕРЫ ======
_cam1 = None
_cam2 = None
_lock1 = threading.Lock()
_lock2 = threading.Lock()


def get_camera(num=1):
    global _cam1, _cam2
    if num == 1:
        if _cam1 is None:
            with _lock1:
                if _cam1 is None:
                    _cam1 = CameraStream(label="Cam1")
        return _cam1
    else:
        if _cam2 is None:
            with _lock2:
                if _cam2 is None:
                    _cam2 = CameraStream(label="Cam2")
        return _cam2


def stop_all_cameras():
    global _cam1, _cam2
    if _cam1:
        _cam1.stop()
        _cam1 = None
    if _cam2:
        _cam2.stop()
        _cam2 = None


def stop_camera(num=1):
    global _cam1, _cam2
    if num == 1 and _cam1:
        _cam1.stop()
        _cam1 = None
    if num == 2 and _cam2:
        _cam2.stop()
        _cam2 = None
