#!/bin/bash
# Правка банка из исследовательского чата (Денис, 16.12): research_ask.queue_edit кладёт bank_sync/edits/<имя>.json в
# ветку bank-sync и запускает этот скрипт: будильник облачного обхода (он внесёт правку в карточку и положит сообщение
# в outbox), затем до 40 минут ждём отметку bank_sync/edits_applied/<имя> и сразу шлём новые сообщения outbox в группу,
# не дожидаясь серверного обхода в :40 (список отправленного общий с bank_round.sh — дублей не будет).
# Рабочую копию ~/forexmodel-bank-sync не трогаем: читаем ветку через git show.
NAME="$1"
cd /home/dev/forexmodel || exit 1
LOG=reports/live; mkdir -p $LOG
exec >> $LOG/bank_round-$(date +%Y-%m).log 2>&1
echo "=== $(date '+%F %T') правка из чата $NAME"
scripts/queues/bank_round_kick.sh
PY=/home/dev/forexmodel/.venv/bin/python
SENT=$LOG/bank_outbox_sent.txt; touch $SENT
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
for i in $(seq 40); do
  sleep 60
  git fetch -q origin bank-sync 2>/dev/null || continue
  git cat-file -e "FETCH_HEAD:bank_sync/edits_applied/$NAME" 2>/dev/null || continue
  for f in $(git ls-tree --name-only FETCH_HEAD bank_sync/outbox/); do
    id=$(basename "$f")
    grep -qxF "$id" $SENT && continue
    git show "FETCH_HEAD:$f" > "$TMP/$id"
    $PY scripts/hyp_post.py note --file "$TMP/$id" && echo "$id" >> $SENT && echo "отправлено в группу: $id"
  done
  echo "правка $NAME внесена"
  exit 0
done
echo "правка $NAME: за 40 минут облачный обход её не отметил — придёт со следующим обходом"
