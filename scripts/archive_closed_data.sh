#!/bin/bash
# Перенос данных закрытых гипотез на Я.Диск (решение Дениса 14.12.2026).
# rclone move удаляет локальный файл только после успешной загрузки;
# затем на место папки ставится ссылка на смонтированный Диск (как data/raw/moex/BR).
cd /home/dev/forexmodel
A=server-archive/forexmodel
for p in data/raw/moex_vadya data/derived/h78/bars data/raw/moex_trades_backup_2026-12-11_diskfull; do
  [ -L "$p" ] && { echo "$p уже ссылка"; continue; }
  rclone move "$p" "yadisk:$A/$p" --transfers 4 || { echo "$p ОШИБКА move"; continue; }
  left=$(find "$p" -type f | wc -l)
  if [ "$left" = 0 ]; then
    find "$p" -depth -type d -empty -delete
    ln -s "/home/dev/yadisk/$A/$p" "$p" && echo "$p перенесено, ссылка поставлена"
  else
    echo "$p осталось $left файлов"
  fi
done
df -h / | tail -1
