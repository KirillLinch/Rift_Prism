#!/usr/bin/env bash
set -e
echo "Установка зависимостей Rift Prism Engine..."
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.txt
echo "Готово!"
