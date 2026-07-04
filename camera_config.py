#!/usr/bin/env python3
"""
Конфигурация камер — Windows + 2 камеры.

Камера 1: Основная (Hikvision RTSP или USB)
Камера 2: Дополнительная (USB или RTSP)

Для смены настроек — редактируйте этот файл и перезапустите web_app.py
"""

import platform

# ==================== КАМЕРА 1 (основная) ====================

# Тип камеры 1: "rtsp" или "usb"
CAM1_TYPE = "rtsp"

# Для RTSP — URL
CAM1_RTSP_URL = "rtsp://admin:mishaiilya2151@10.179.100.64:554/Streaming/Channels/101"

# Для USB — индекс устройства (0, 1, 2...)
# -1 = автопоиск
CAM1_USB_INDEX = -1

# ==================== КАМЕРА 2 (дополнительная) ====================

# Тип камеры 2: "rtsp" или "usb"
CAM2_TYPE = "rtsp"

# Вторая Hikvision — другой IP
CAM2_RTSP_URL = "rtsp://admin:mishaiilya2151@10.179.100.61:554/Streaming/Channels/101"

# Для USB — индекс устройства
# -1 = автопоиск (выберет следующую после Cam1)
CAM2_USB_INDEX = -1

# ==================== ОБЩИЕ НАСТРОЙКИ ====================

# Операционная система (auto-detect)
IS_WINDOWS = platform.system() == "Windows"
IS_LINUX = platform.system() == "Linux"

# Backend для USB камер
# Windows: cv2.CAP_DSHOW (DirectShow — стабильнее)
# Linux: cv2.CAP_V4L2
USB_BACKEND = "CAP_DSHOW" if IS_WINDOWS else "CAP_V4L2"

# Приоритет подключения при автопоиске
CAMERA_PRIORITY = ["rtsp", "usb"]

# USB ID (Linux only, для точного поиска)
TARGET_USB_ID = ""


def get_camera_config(cam_num=1):
    """Получить конфигурацию камеры по номеру."""
    if cam_num == 1:
        return {
            'type': CAM1_TYPE,
            'rtsp_url': CAM1_RTSP_URL,
            'usb_index': CAM1_USB_INDEX,
            'label': 'Камера 1',
            'short': 'cam1'
        }
    else:
        return {
            'type': CAM2_TYPE,
            'rtsp_url': CAM2_RTSP_URL,
            'usb_index': CAM2_USB_INDEX,
            'label': 'Камера 2',
            'short': 'cam2'
        }


def get_all_cameras_config():
    """Получить конфигурацию обеих камер."""
    return [get_camera_config(1), get_camera_config(2)]


def set_rtsp_url(cam_num, url):
    """Изменить RTSP URL для камеры."""
    global CAM1_RTSP_URL, CAM2_RTSP_URL
    if cam_num == 1:
        CAM1_RTSP_URL = url
    else:
        CAM2_RTSP_URL = url
    print(f"[CameraConfig] Cam{cam_num} RTSP URL: {url}")


if __name__ == "__main__":
    print(f"=== Конфигурация камер ({platform.system()}) ===")
    for cfg in get_all_cameras_config():
        print(f"\n  {cfg['label']}:")
        print(f"    Тип: {cfg['type']}")
        if cfg['type'] == 'rtsp':
            print(f"    URL: {cfg['rtsp_url']}")
        else:
            print(f"    USB индекс: {cfg['usb_index']}")
