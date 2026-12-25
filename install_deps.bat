@echo off
chcp 65001 >nul
echo Установка зависимостей Rift Prism Engine...
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
echo Готово!
pause
