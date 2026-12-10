#!/bin/bash
# H105 на бумаге (решение Дениса 10.12.2026): «H96 1.5 ATR всегда + 1.0 ATR по модели», стоп 4 %, без заявок —
# сообщения в исследовательский чат. Подробно — scripts/h105_live.py. Вне торговых часов скрипт сразу выходит.
# cron (часы сервера +05 = МСК+2):  */2 * * * *  /home/dev/forexmodel/scripts/queues/h105_paper.sh
cd /home/dev/forexmodel || exit 1
LOG=reports/live/logs; mkdir -p $LOG
exec 9> reports/live/.h105.lock
flock -n 9 || exit 0
.venv/bin/python -W ignore scripts/h105_live.py run >> $LOG/h105-cron-$(date +%Y-%m).log 2>&1
