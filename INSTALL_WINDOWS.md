# Установка на Windows

## 1. Установка Python

1. Скачайте Python 3.10-3.11 с [python.org](https://www.python.org/downloads/)
2. **Важно**: при установке поставьте галочку **"Add Python to PATH"**
3. Проверьте: откройте CMD и введите:
   ```cmd
   python --version
   pip --version
   ```

## 2. Установка зависимостей

Откройте CMD в папке проекта и выполните по очереди:

```cmd
pip install flask
pip install opencv-python
pip install numpy
pip install face-recognition
pip install pillow
pip install dlib
```

> **Примечание**: `face-recognition` требует `dlib`. Если dlib не ставится:
> ```cmd
> pip install dlib-bin
> ```
> Или скачайте готовый wheel с [github.com/jloh02/dlib-wheels](https://github.com/jloh02/dlib-wheels/releases)

## 3. Настройка камер

Откройте файл `camera_config.py` и укажите ваши параметры:

```python
# Камера 1 — Hikvision RTSP
CAM1_TYPE = "rtsp"
CAM1_RTSP_URL = "rtsp://admin:ВАШ_ПАРОЛЬ@10.179.100.64:554/Streaming/Channels/101"

# Камера 2 — USB или вторая RTSP
CAM2_TYPE = "usb"        # или "rtsp" если вторая Hikvision
CAM2_RTSP_URL = "rtsp://admin:ВАШ_ПАРОЛЬ@10.179.100.64:554/Streaming/Channels/102"
```

### Параметры камер:

| Параметр | Описание |
|----------|----------|
| `CAM1_TYPE` | Тип первой камеры: `rtsp` или `usb` |
| `CAM1_RTSP_URL` | RTSP-адрес первой камеры |
| `CAM1_USB_INDEX` | Индекс USB камеры (-1 = авто) |
| `CAM2_TYPE` | Тип второй камеры: `rtsp` или `usb` |
| `CAM2_RTSP_URL` | RTSP-адрес второй камеры (если RTSP) |
| `CAM2_USB_INDEX` | Индекс USB камеры (-1 = авто) |

## 4. Запуск

```cmd
cd C:\Path\To\college-attendance
python web_app.py
```

Сайт откроется по адресам:
- **Главная**: http://127.0.0.1:5000
- **Камеры**: http://127.0.0.1:5000/camera
- **Регистрация**: http://127.0.0.1:5000/register-web
- **Распознавание**: http://127.0.0.1:5000/recognition
- **Журнал**: http://127.0.0.1:5000/logs

## 5. Открытие доступа по сети

Чтобы открыть сайт для других компьютеров в сети:

1. Откройте `web_app.py`, найдите внизу:
   ```python
   app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)
   ```
2. Замените `host='0.0.0.0'` на IP вашего компьютера:
   ```python
   app.run(host='192.168.1.100', port=5000, debug=False, threaded=True)
   ```
3. Откройте порт 5000 в брандмауэре Windows

## 6. Устранение проблем

### "No module named 'cv2'"
```cmd
pip install opencv-python
```

### "No module named 'face_recognition'"
```cmd
pip install face-recognition
```

### Ошибка dlib
```cmd
pip install cmake
pip install dlib-bin
```

Если не помогло — скачайте `.whl` файл для вашей версии Python с:
https://github.com/jloh02/dlib-wheels/releases

И установите:
```cmd
pip install dlib-...-win_amd64.whl
```

### Камера не подключается
1. Проверьте что VLC открывает поток:
   ```
   vlc rtsp://admin:пароль@10.179.100.64:554/Streaming/Channels/101
   ```
2. Проверьте что пароль правильный (спецсимволы закодируйте: `@` → `%40`)
3. Для USB камеры проверьте в Диспетчере устройств

### Зелёный квадрат не появляется при распознавании
Это нормально — зелёный квадрат Haar Cascade только для визуализации. Распознавание работает через face_recognition (dlib) и результат показывается в блоке "Кого видим".

## 7. Автозапуск (опционально)

Создайте файл `start.bat`:
```bat
@echo off
cd /d C:\Path\To\college-attendance
python web_app.py
pause
```

Для автозапуска при входе в Windows:
1. Нажмите `Win + R`, введите `shell:startup`
2. Поместите туда ярлык на `start.bat`

## 8. Структура проекта

```
college-attendance/
  camera_config.py      — настройки камер
  camera_stream.py      — потоковое видео (2 камеры)
  recognition_engine.py — распознавание лиц (60% порог)
  web_app.py            — Flask веб-сервер
  database.py           — SQLite база данных
  templates/            — HTML страницы
    index.html          — главная
    recognition.html    — распознавание (2 камеры)
    camera.html         — просмотр камер
    register_web.html   — регистрация студентов
    logs.html           — журнал
    students.html       — список студентов
  known_faces/          — фото студентов
  attendance.db         — база данных (создаётся автоматически)
```
