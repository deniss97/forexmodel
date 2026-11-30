#!/bin/sh
# H103: прогон расчёта по одной бумаге за раз под ограничением памяти (scripts/memrun.sh). На машине 8 ГБ и рядом
# работают другие задачи — сторож отказывает (код 75), когда бюджета мало; тогда ждём и пробуем снова.
#   scripts/h103_run.sh SBER GAZP ...
cd "$(dirname "$0")/.." || exit 1
for tk in "$@"; do
  i=0
  while [ $i -lt 90 ]; do
    scripts/memrun.sh --cap=420 -- .venv/bin/python scripts/h103_voids.py --tk "$tk"
    rc=$?
    [ $rc -ne 75 ] && break
    i=$((i + 1))
    sleep 20
  done
  [ $rc -ne 0 ] && { echo "$tk: код $rc" >&2; exit $rc; }
done
echo "готово: $*"
