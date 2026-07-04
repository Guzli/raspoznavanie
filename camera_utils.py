#!/usr/bin/env python3
"""
Утилиты для работы с камерами.
Сканирование доступных камер, выбор устройства, тест видеопотока.
"""

import cv2
import time
import platform


def scan_cameras(max_cameras=10, timeout=2):
    """
    Сканирование всех доступных камер.

    Args:
        max_cameras: Максимальное количество камер для проверки
        timeout: Таймаут ожидания кадра (сек)

    Returns:
        Список словарей с информацией о найденных камерах
    """
    available_cameras = []

    print(f"[*] Сканирование камер (0-{max_cameras - 1})...")
    print("-" * 50)

    for cam_id in range(max_cameras):
        cap = cv2.VideoCapture(cam_id)

        if not cap.isOpened():
            continue

        # Пробуем прочитать кадр
        start_time = time.time()
        ret, frame = cap.read()
        elapsed = time.time() - start_time

        if ret and frame is not None:
            h, w = frame.shape[:2]
            fps = cap.get(cv2.CAP_PROP_FPS)

            # Определяем имя камеры
            cam_name = get_camera_name(cam_id, cap)

            camera_info = {
                'id': cam_id,
                'name': cam_name,
                'width': int(w),
                'height': int(h),
                'fps': int(fps) if fps > 0 else 30,
                'working': True,
                'response_time': f"{elapsed:.2f}s"
            }
            available_cameras.append(camera_info)

            print(f"  [+] Камера #{cam_id}: {cam_name}")
            print(f"      Разрешение: {w}x{h}, FPS: {fps:.0f}")
        else:
            print(f"  [-] Камера #{cam_id}: не отвечает")

        cap.release()

    print("-" * 50)

    if not available_cameras:
        print("[!] РАБОЧИХ КАМЕР НЕ НАЙДЕНО!")
        print("[*] Советы:")
        print("    - Проверьте подключение USB-камеры")
        print("    - Закройте другие программы (Zoom, Skype)")
        print("    - Попробуйте переподключить камеру")
        print("    - Проверьте драйверы в Диспетчере устройств")
    else:
        print(f"[+] Найдено рабочих камер: {len(available_cameras)}")

    return available_cameras


def get_camera_name(cam_id, cap=None):
    """
    Получение имени камеры.

    Args:
        cam_id: ID камеры
        cap: Объект VideoCapture (опционально)

    Returns:
        Имя камеры
    """
    system = platform.system()

    # Пытаемся получить имя через OpenCV backend
    if cap is not None:
        try:
            # DirectShow на Windows может давать имя
            name = cap.getBackendName()
            if name:
                return f"{name} (ID: {cam_id})"
        except Exception:
            pass

    # Стандартные имена по системе
    if system == "Windows":
        if cam_id == 0:
            return f"Основная камера (ID: {cam_id})"
        return f"USB Камера / Внешняя (ID: {cam_id})"
    elif system == "Linux":
        return f"/dev/video{cam_id}"
    elif system == "Darwin":  # macOS
        return f"Камера macOS (ID: {cam_id})"

    return f"Камера #{cam_id}"


def select_camera(preferred_id=None):
    """
    Выбор камеры для использования.

    Args:
        preferred_id: Предпочтительный ID камеры

    Returns:
        ID выбранной камеры
    """
    cameras = scan_cameras()

    if not cameras:
        print("\n[!] Нет доступных камер!")
        print("[*] Будет использован ID=0 (стандартный)")
        return 0

    # Если указан предпочтительный ID — используем его
    if preferred_id is not None:
        for cam in cameras:
            if cam['id'] == preferred_id:
                print(f"\n[+] Используем камера #{preferred_id}: {cam['name']}")
                return preferred_id

        print(f"\n[!] Камера #{preferred_id} не найдена среди рабочих!")
        print("[*] Доступные камеры:")
        for cam in cameras:
            print(f"    #{cam['id']}: {cam['name']} ({cam['width']}x{cam['height']})")

    # Если камера одна — используем её
    if len(cameras) == 1:
        cam = cameras[0]
        print(f"\n[+] Используем единственную камеру #{cam['id']}: {cam['name']}")
        return cam['id']

    # Несколько камер — предложить выбор
    print("\n[*] Выберите камеру:")
    for i, cam in enumerate(cameras):
        marker = " [рекомендуется]" if cam['width'] >= 640 else ""
        print(f"    [{cam['id']}] {cam['name']} — {cam['width']}x{cam['height']}{marker}")

    while True:
        try:
            choice = input(f"\nВведите ID камеры (0-{cameras[-1]['id']}): ").strip()
            cam_id = int(choice)
            if any(c['id'] == cam_id for c in cameras):
                print(f"[+] Выбрана камера #{cam_id}")
                return cam_id
            print("[!] Неверный ID. Попробуйте снова.")
        except ValueError:
            print("[!] Введите число.")
        except KeyboardInterrupt:
            print("\n[!] Отменено.")
            return cameras[0]['id']


def test_camera(cam_id=0, duration=5):
    """
    Тестирование камеры — показ видеопотока.

    Args:
        cam_id: ID камеры
        duration: Длительность теста (сек), 0 = до нажатия ESC

    Returns:
        True если камера работает
    """
    print(f"\n[*] Тестирование камеры #{cam_id}...")
    print("[*] ESC — выход")

    cap = cv2.VideoCapture(cam_id)

    if not cap.isOpened():
        print(f"[!] Не удалось открыть камеру #{cam_id}")
        return False

    # Настройка разрешения
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    start_time = time.time()
    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            print("[!] Ошибка чтения кадра!")
            break

        frame_count += 1
        elapsed = time.time() - start_time

        # Отзеркаливаем
        frame = cv2.flip(frame, 1)

        # Инфопанель
        h, w = frame.shape[:2]
        cv2.putText(frame, f"Camera #{cam_id} | {w}x{h} | ESC to exit",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        if duration > 0:
            remaining = max(0, duration - int(elapsed))
            cv2.putText(frame, f"Auto-close: {remaining}s",
                        (10, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        cv2.imshow(f"Camera Test #{cam_id}", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # ESC
            break

        if duration > 0 and elapsed >= duration:
            break

    cap.release()
    cv2.destroyAllWindows()

    if frame_count > 0:
        actual_fps = frame_count / max(elapsed, 0.001)
        print(f"[+] Тест завершен: {frame_count} кадров, ~{actual_fps:.1f} FPS")
        return True

    return False


def get_best_camera():
    """
    Автоматический выбор лучшей камеры (по разрешению).

    Returns:
        ID лучшей камеры или 0
    """
    cameras = scan_cameras()

    if not cameras:
        return 0

    # Сортируем по разрешению (ширина * высота)
    cameras.sort(key=lambda c: c['width'] * c['height'], reverse=True)

    best = cameras[0]
    print(f"\n[+] Автовыбор: Камера #{best['id']} ({best['width']}x{best['height']})")
    return best['id']


if __name__ == "__main__":
    print("=" * 60)
    print("  УТИЛИТА ПРОВЕРКИ КАМЕР")
    print("=" * 60)

    cameras = scan_cameras()

    if cameras:
        print(f"\n[*] Найдено {len(cameras)} рабочих камер")

        if len(cameras) == 1:
            cam_id = cameras[0]['id']
        else:
            cam_id = select_camera()

        test_camera(cam_id, duration=0)
    else:
        print("\n[!] Нет доступных камер для тестирования.")