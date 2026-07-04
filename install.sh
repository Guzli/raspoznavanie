#!/bin/bash
# ============================================================
# Установщик для Ред ОС / Astra Linux
# Устанавливает все зависимости системы учета посещаемости
# ============================================================

set -e

echo "=========================================="
echo "  Установка FaceAttendance"
echo "  Ред ОС / Astra Linux"
echo "=========================================="

# Проверка прав
if [ "$EUID" -ne 0 ]; then
    echo "[*] Запуск без root — будет запрошен sudo"
    SUDO="sudo"
else
    SUDO=""
fi

# Обновление
echo ""
echo "[1/9] Обновление пакетов..."
$SUDO apt-get update -y || $SUDO yum update -y || true

# Python3 и pip
echo ""
echo "[2/9] Установка Python3 и pip..."
$SUDO apt-get install -y python3 python3-pip python3-venv python3-dev || \
$SUDO yum install -y python3 python3-pip python3-devel || true

# Системные библиотеки для OpenCV и dlib
echo ""
echo "[3/9] Установка системных библиотек..."
$SUDO apt-get install -y \
    cmake \
    build-essential \
    pkg-config \
    libdlib-dev \
    libopenblas-dev \
    liblapack-dev \
    libx11-dev \
    libgtk-3-dev \
    libboost-python-dev \
    libopencv-dev \
    python3-opencv \
    v4l-utils \
    libv4l-dev || \
$SUDO yum install -y \
    cmake \
    gcc-c++ \
    make \
    dlib-devel \
    opencv-python3 \
    v4l-utils || true

# V4L для камер
echo ""
echo "[4/9] Настройка видео (V4L2)..."
$SUDO modprobe v4l2_common 2>/dev/null || true
$SUDO usermod -a -G video "$USER" 2>/dev/null || true

# Python зависимости
echo ""
echo "[5/9] Установка Python пакетов..."

# Пробуем установить dlib из репозитория
pip3 install dlib --break-system-packages 2>/dev/null || \
pip3 install dlib --user 2>/dev/null || \
echo "[*] dlib нужно установить вручную (см. ниже)"

# Остальные pip пакеты
pip3 install \
    face-recognition==1.3.0 \
    numpy==1.26.4 \
    Flask==3.0.3 \
    Werkzeug==3.0.3 \
    Pillow==10.3.0 \
    click==8.1.7 \
    mediapipe==0.10.11 \
    --break-system-packages 2>/dev/null || \
pip3 install \
    face-recognition==1.3.0 \
    numpy==1.26.4 \
    Flask==3.0.3 \
    Werkzeug==3.0.3 \
    Pillow==10.3.0 \
    click==8.1.7 \
    mediapipe==0.10.11 \
    --user

# Проверка
echo ""
echo "[6/9] Проверка установки..."

python3 -c "import cv2; print('  [OK] OpenCV:', cv2.__version__)" || echo "  [!!] OpenCV НЕ установлен"
python3 -c "import flask; print('  [OK] Flask:', flask.__version__)" || echo "  [!!] Flask НЕ установлен"
python3 -c "import numpy; print('  [OK] NumPy:', numpy.__version__)" || echo "  [!!] NumPy НЕ установлен"
python3 -c "import face_recognition; print('  [OK] face_recognition')" || echo "  [!!] face_recognition НЕ установлен"
python3 -c "import dlib; print('  [OK] dlib')" || echo "  [!!] dlib НЕ установлен"
python3 -c "import PIL; print('  [OK] Pillow')" || echo "  [!!] Pillow НЕ установлен"

# Проверка камеры
echo ""
echo "[7/9] Проверка камер..."
$SUDO v4l2-ctl --list-devices 2>/dev/null || echo "  v4l2-ctl недоступен"

# Права на папки
echo ""
echo "[8/9] Создание папок..."
mkdir -p known_faces screenshots templates static/css static/js

# Инициализация БД
echo ""
echo "[9/9] Инициализация базы данных..."
python3 -c "from database import init_database; init_database()" || echo "  [!!] Нужно установить зависимости сначала"

echo ""
echo "=========================================="
echo "  Установка завершена!"
echo ""
echo "  Запуск веб-интерфейса:"
echo "    python3 web_app.py"
echo ""
echo "  Открыть в браузере:"
echo "    http://localhost:5000"
echo ""
echo "  Если OpenCV не установлен:"
echo "    sudo apt-get install python3-opencv"
echo "=========================================="