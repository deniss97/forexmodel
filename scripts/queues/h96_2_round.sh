#!/bin/sh
# Очередь расчёта H96.2 («покупка после обвала», итерация 2): по одной бумаге за процесс, каждый шаг — в своём
# systemd-scope с потолком памяти (на машине свободно 1–2 ГБ; mem-guard отказывает, если бюджета нет, поэтому
# ждём память сами). Повторный запуск продолжает с места остановки: готовые parquet заново не считаются.
#
#   scripts/queues/h96_2_round.sh trades    # сделки сетки по всем инструментам
#   scripts/queues/h96_2_round.sh stage1    # сетка вариантов и выбор на 2021–2023 → pick.json
#   scripts/queues/h96_2_round.sh bars      # часовые и 5-минутные свечи для картинок и HTML
#   scripts/queues/h96_2_round.sh rnd       # скептик: случайные входы
#   scripts/queues/h96_2_round.sh full      # отчёт, таблицы, графики
#   scripts/queues/h96_2_round.sh html      # HTML-график входов 2025–2026
#   scripts/queues/h96_2_round.sh all       # всё по порядку
set -u
cd "$(dirname "$0")/../.." || exit 1
# в фоновом запуске переменных сессии нет, а без них systemd-run не находит шину пользователя
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
export DBUS_SESSION_BUS_ADDRESS="${DBUS_SESSION_BUS_ADDRESS:-unix:path=$XDG_RUNTIME_DIR/bus}"
CAP=${CAP:-700}                      # потолок памяти на процесс, МБ
PY=.venv/bin/python
GUARD="$HOME/.claude/hooks/mem-guard.py"
DER=data/derived/h96_2
LOG=${LOG:-$DER/round.log}
TICKERS="SBER GAZP LKOH TATN NVTK GMKN ROSN VTBR PLZL SNGSP IRAO CHMF NLMK MAGN RTKM TRNFP AFLT ALRS AFKS GOLD SILV MOEX"
mkdir -p "$DER"

say() { echo "$(date '+%H:%M:%S') $*" | tee -a "$LOG"; }

budget() { /usr/bin/env python3 "$GUARD" --status 2>/dev/null | head -1 | sed -n 's/.*budget \(-*[0-9]*\) MB.*/\1/p'; }

wait_mem() {
  i=0
  while :; do
    b=$(budget)
    [ -z "$b" ] && b=$CAP                       # нет mem-guard — считаем, что память есть
    [ "$b" -ge "$CAP" ] && return 0
    i=$((i + 1))
    if [ $i -gt 360 ]; then say "памяти нет 3 часа (бюджет $b МБ) — выходим"; exit 9; fi
    [ $((i % 10)) = 1 ] && say "ждём память: бюджет $b МБ, нужно $CAP МБ"
    sleep 30
  done
}

run() {                                          # run <команда...> — в своём scope с потолком памяти
  wait_mem
  if command -v systemd-run >/dev/null 2>&1; then
    systemd-run --user --scope --quiet --collect -p MemoryMax=${CAP}M -p MemorySwapMax=0 -- "$@" >>"$LOG" 2>&1
  else
    "$@" >>"$LOG" 2>&1
  fi
  rc=$?
  tail -3 "$LOG"
  return $rc
}

step_trades() {
  for tk in $TICKERS; do
    [ -f "$DER/$tk.parquet" ] && continue
    say "сделки $tk"
    run $PY scripts/h96_2_crash_buy.py --tk "$tk" || { say "сорвалось на $tk"; exit 1; }
  done
  say "сделки готовы"
}

step_stage1() { say "сетка и выбор варианта"; run $PY scripts/h96_2_report.py; }

step_bars() {
  show=$(/usr/bin/env python3 -c "import json;print(' '.join(json.load(open('$DER/pick.json'))['show']))")
  for tk in $show GOLD SILV; do
    [ -f "$DER/bars5m_$tk.parquet" ] && continue
    say "свечи $tk"
    run $PY scripts/h96_2_crash_buy.py --bars "$tk" || { say "сорвалось на свечах $tk"; exit 1; }
  done
  say "свечи готовы"
}

step_rnd() {
  for tag in main strict; do                     # главный ослабленный вариант и вход итерации 1
    for tk in $TICKERS; do
      [ "$tk" = MOEX ] && continue               # MOEX не входит в основной набор
      [ -f "$DER/rnd_${tag}_$tk.parquet" ] && continue
      say "скептик ($tag) $tk"
      run $PY scripts/h96_2_crash_buy.py --rnd "$tk" --tag "$tag" || { say "сорвалось на скептике $tag $tk"; exit 1; }
    done
  done
  say "скептик готов"
}

step_full() { say "отчёт и графики"; run $PY scripts/h96_2_report.py --full; }

step_html() { say "HTML-график входов"; run $PY scripts/h96_2_html.py; }

case "${1:-all}" in
  trades) step_trades ;;
  stage1) step_stage1 ;;
  bars) step_bars ;;
  rnd) step_rnd ;;
  full) step_full ;;
  html) step_html ;;
  all) step_trades; step_stage1; step_bars; step_rnd; step_full; step_html ;;
  *) echo "шаг: trades | stage1 | bars | rnd | full | html | all"; exit 2 ;;
esac
say "шаг ${1:-all} закончен"
