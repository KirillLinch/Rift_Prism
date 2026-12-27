#!/bin/sh
set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$SCRIPT_DIR"

if command -v python3 >/dev/null 2>&1; then
    PYTHON=$(command -v python3)
elif command -v python >/dev/null 2>&1; then
    PYTHON=$(command -v python)
else
    echo "Python 3 не найден. Установите Python 3.10 или новее и повторите запуск." >&2
    exit 1
fi

"$PYTHON" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' || {
    echo "Нужен Python 3.10 или новее." >&2
    exit 1
}

echo "Создание виртуального окружения .venv..."
"$PYTHON" -m venv .venv
VENV_PYTHON="$SCRIPT_DIR/.venv/bin/python"
if [ ! -x "$VENV_PYTHON" ]; then
    echo "Не удалось создать виртуальное окружение Python в .venv." >&2
    exit 1
fi

echo "Установка зависимостей Rift Prism Engine..."
"$VENV_PYTHON" -m pip install --upgrade pip
"$VENV_PYTHON" -m pip install -r requirements.txt
echo "Готово. Запустите игру командой ./run_game.sh"
