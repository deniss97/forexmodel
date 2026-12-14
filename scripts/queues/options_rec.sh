#!/bin/bash
# Доска опционов Мосбиржи раз в час → сразу на Яндекс Диск (yadisk:forexmodel/опционы/<год>/<дата>/<ЧЧ>_*.csv.gz),
# на сервере ничего не остаётся. Решение Дениса 10.12.2026. Подробно — scripts/options_rec.py.
# cron (часы сервера +05 = МСК+2): 5 12-23 * * 1-5 и 5 0,1 * * 2-6  (10:05–23:05 МСК, будни)
cd /home/dev/forexmodel || exit 1
LOG=reports/live; mkdir -p $LOG
exec 9> $LOG/.options.lock
flock -n 9 || exit 0
.venv/bin/python -W ignore scripts/options_rec.py >> $LOG/options-$(date +%Y-%m).log 2>&1
