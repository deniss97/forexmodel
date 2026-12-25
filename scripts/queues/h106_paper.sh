#!/bin/bash
# H106 на бумаге, без денег (решение Дениса 22.12.2026): сильный ход + тренд + линейная модель, 24 часа, стоп 4 %.
# Подробно — scripts/h106_live.py. Раз в час после live_hourly (он в :00 дописывает минутки); вне торгов новых часов нет.
# cron:  4 * * * *  /home/dev/forexmodel/scripts/queues/h106_paper.sh
cd /home/dev/forexmodel || exit 1
LOG=reports/live/logs; mkdir -p $LOG
exec 9> reports/live/.h106.lock
flock -n 9 || exit 0
OUT=$LOG/h106-cron-$(date +%Y-%m).log
FAIL=reports/live/.h106.failed
if timeout 900 .venv/bin/python -W ignore scripts/h106_live.py run >> $OUT 2>&1; then
  rm -f $FAIL
elif [ ! -e $FAIL ]; then          # одно сообщение на поломку, а не каждый час
  touch $FAIL
  .venv/bin/python scripts/notify.py --research "⚠️ H106 (бумага): расчёт не прошёл — $(tail -n 1 $OUT | cut -c1-250)"
fi
