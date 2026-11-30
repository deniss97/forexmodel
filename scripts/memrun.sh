#!/bin/sh
# Запуск тяжёлой команды под ограничением памяти (~/.claude/hooks/mem-guard.py) из сессий без шины systemd
# (cron, автономный обход банка): там хук оборачивает команду в свою «клетку» по памяти, а она не находит шину
# («Failed to connect to bus: No medium found») — здесь переменные шины выставляются сами.
#   scripts/memrun.sh [--cap=МБ] -- <команда…>
[ -z "$XDG_RUNTIME_DIR" ] && export XDG_RUNTIME_DIR="/run/user/$(id -u)"
[ -z "$DBUS_SESSION_BUS_ADDRESS" ] && export DBUS_SESSION_BUS_ADDRESS="unix:path=$XDG_RUNTIME_DIR/bus"
exec /usr/bin/python3 "$HOME/.claude/hooks/mem-guard.py" --run "$@"
