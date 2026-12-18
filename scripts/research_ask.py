"""/ask в исследовательском чате (Денис, 20.11: «разрешаю присылать архивы и файлы по нашему запросу через /ask»).

Вопрос → Claude Code на сервере (claude -p в папке проекта, только чтение файлов). Если просят файл, таблицу, картинку
или архив, Claude в конце ответа пишет строки «ФАЙЛ: путь/от/корня/проекта» (файл или папка). Бот проверяет пути и
отправляет: один файл до 45 МБ — как есть; несколько файлов или папка — одним .zip; больше 45 МБ (предел Telegram
для бота — 50 МБ) — на Яндекс Диск в forexmodel/для_чата/ и в чат ссылка.

Что никогда не отправляется: всё вне папки проекта, токены и ключи (configs/telegram.yaml, configs/tinvest_token,
configs/certs/, configs/account.yaml, файлы с token/secret/key/password/.env в имени), .git.

Из командной строки (проверка без Telegram):
    python scripts/research_ask.py "пришли таблицу случаев H94"
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "live" / "ask_out"
CLAUDE = shutil.which("claude") or str(Path.home() / ".local" / "bin" / "claude")
TG_LIMIT = 45 * 1024 ** 2
MAX_TOTAL = 3 * 1024 ** 3            # больше 3 ГБ за один запрос не собираем — диск сервера
YD_DIR = "yadisk:forexmodel/для_чата"
YD_LOCAL = Path.home() / "yadisk" / "server-archive" / "forexmodel"   # архив проекта на Диске (ссылки из data/, reports/)
DENY = re.compile(r"(^|/)(\.git|\.venv|certs)(/|$)|token|secret|passw|\.env$|\.env/|(^|/)\.ssh|\.key$|\.pem$|"
                  r"^configs/(telegram\.yaml|account\.yaml|tinvest_token)", re.I)
FILE_LINE = re.compile(r"^\s*ФАЙЛ:\s*(.+?)\s*$", re.M)

RULES = """Ты отвечаешь в Telegram, в исследовательском чате проекта forexmodel (Денис и Тимур): гипотезы, проверки,
данные, отчёты. Только читай файлы (Read, Grep, Glob) — ничего не меняй и не запускай. Отвечай по-русски, простыми
словами, коротко (до 1500 знаков), без таблиц и Markdown — Telegram покажет текст как есть. Цифры — только из файлов.

Где что лежит: docs/results/ (отчёты по гипотезам: <код>.md и папка с картинками и таблицами), docs/experiments/
(журнал экспериментов: catalog.yaml, README.md), docs/hypotheses.md и docs/hypothesis_bank/journal.json (банк),
docs/meetings/ (протоколы созвонов), data/raw/ (минутки: *_1m*.csv, moex/, moex/BR_1m_cont.csv — нефть Brent),
data/derived/ (промежуточные таблицы, например h94_events.parquet), data/calendar/ (EIA), scripts/ (код проверок),
reports/ (служебные отчёты).

ФАЙЛЫ. Если просят прислать файл, таблицу, картинку, код, данные или архив — найди нужное (Glob, Grep) и в самом конце
ответа напиши по строке на каждый путь от корня проекта:
ФАЙЛ: docs/results/h94/counts.csv
Можно указать папку — бот упакует её в архив; несколько строк — тоже один архив. Бот сам отправит, а если больше 45 МБ —
положит на Яндекс Диск и пришлёт ссылку. Не указывай токены, ключи, пароли, configs/telegram.yaml, configs/account.yaml,
configs/tinvest_token, configs/certs — их не отправляем никогда. Если файла нет — так и скажи, ничего не придумывай.
Если файлы не просили — строк ФАЙЛ: не пиши."""


def ask_claude(question: str, name: str) -> str:
    prompt = f"Вопрос из исследовательского чата от {name}: {question}"
    r = subprocess.run([CLAUDE, "-p", prompt, "--append-system-prompt", RULES, "--no-session-persistence", "--strict-mcp-config",
                        "--allowedTools", "Read,Grep,Glob", "--disallowedTools", "Bash,Edit,Write,NotebookEdit,WebFetch,WebSearch,Task",
                        "--output-format", "text"], cwd=ROOT, capture_output=True, text=True, timeout=600)
    return r.stdout.strip() or "Ответа нет: " + ((r.stderr.strip().splitlines() or ["пусто"])[-1])[:300]


BANK = Path.home() / "forexmodel-bank-sync" / "bank_sync"
CHATLOG = ROOT / "reports" / "live" / "research_chat.jsonl"
CALC = ROOT / "reports" / "ask_calc"
STREAM_TOOLS = ["Read", "Grep", "Glob", "WebSearch", "WebFetch",
                "Write(reports/ask_calc/**)", "Edit(reports/ask_calc/**)", "Bash(.venv/bin/python reports/ask_calc/*)"]
CALC_RULES = """

РАСЧЁТЫ (30.11). Если для ответа нужно посчитать (статистика, проверка на данных, таблица, график), напиши скрипт
в reports/ask_calc/<коротко>.py и запусти: .venv/bin/python reports/ask_calc/<файл>.py. Другие файлы проекта не меняй,
торговые скрипты (live_*, *_exec*, брокер, configs/) не импортируй и не запускай, к брокеру и счёту не обращайся.
Тяжёлые проверки гипотез (часы счёта) не делай здесь — скажи, что это задача для обхода банка.

ОЧЕРЕДЬ ГИПОТЕЗ. Про очередь, планы и что посчитано отвечай ТОЛЬКО по снимку «Очередь банка сейчас» ниже в вопросе
(он снят с диска в момент вопроса) и папке """ + str(Path.home() / "forexmodel-bank-sync" / "bank_sync") + """: queue/ — подтверждённые
задания, results/ — итоги, applied/ — отметки; гипотеза в queue без results = ещё не посчитана. Не делай вывод по
одному журналу обходов.

ПАМЯТЬ. Разговор продолжается между вопросами; в вопросе есть последние сообщения чата — учитывай их.

ПРАВКИ В БАНКЕ (16.12, разрешил Денис). Сам банк гипотез ты не видишь и не меняешь. Если Тимур или Денис просят
изменить описание, критерий или название гипотезы либо переписать её план проверки (под новое описание, добавить или
убрать шаг, поменять параметры, данные, вопросы), в самом конце ответа напиши строку
ПРАВКА: H109 — что изменить
по одной строке на гипотезу, в одну строку: суть просьбы полностью, с конкретикой из вопроса и чата; если человек
прислал новый текст описания — приведи его целиком. Бот передаст правку облачному обходу банка: тот прочитает карточку,
внесёт правку (план — заново со статусом «ждёт подтверждения») и напишет в этот чат, обычно за 5–15 минут. В ответе
коротко скажи, что правка передана и что изменится. Не пиши ПРАВКА для вопросов и справок, смены статуса, удаления
гипотез и подтверждения плана — план подтверждает автор кнопкой в карточке."""


def bank_snapshot() -> str:
    """Что сейчас в очереди обхода банка — подставляется в каждый вопрос, чтобы бот не путал «очередь пуста»."""
    if not BANK.exists():
        return "папки bank_sync нет"
    q = sorted(p.stem for p in (BANK / "queue").glob("*.json"))
    res = {p.stem for p in (BANK / "results").glob("*.json")}
    applied = sorted(p.stem for p in (BANK / "applied").glob("*.json")) if (BANK / "applied").exists() else []
    todo = [c for c in q if c not in res]
    lines = [f"ждут расчёта в очереди (по порядку, обход берёт по одной в 09:40 и 19:40 МСК): {', '.join(todo) or 'нет'}",
             f"в очереди и уже посчитаны: {', '.join(c for c in q if c in res) or 'нет'}",
             f"последние итоги: {', '.join(sorted(res, key=lambda c: (BANK / 'results' / (c + '.json')).stat().st_mtime)[-6:])}",
             f"папка applied: {', '.join(applied[-8:]) or 'нет'}"]
    log = sorted((ROOT / "reports" / "live").glob("bank_round-*.log"))
    if log:
        tail = [l for l in log[-1].read_text(errors="ignore").splitlines() if l.startswith(("===", "считаю", "заданий нет", "итог"))][-6:]
        lines.append("последние строки журнала обходов: " + " | ".join(tail))
    return "\n".join(lines)


def recent_chat(n: int = 14) -> str:
    if not CHATLOG.exists():
        return ""
    out = []
    for l in CHATLOG.read_text(errors="ignore").splitlines()[-n:]:
        try:
            r = json.loads(l)
        except ValueError:
            continue
        out.append(f"[{r.get('date', '')[5:16]}] {r.get('from')}: {(r.get('text') or '')[:400]}")
    return "\n".join(out)


def stage_of(block: dict) -> str | None:
    name, inp = block.get("name"), block.get("input") or {}
    path = str(inp.get("file_path") or inp.get("path") or inp.get("pattern") or "")
    if name == "WebSearch":
        return "🔎 Ищу: " + str(inp.get("query", ""))[:60]
    if name == "WebFetch":
        return "🌐 Читаю " + re.sub(r"^https?://(www\.)?([^/]+).*", r"\2", str(inp.get("url", "")))
    if name == "Bash":
        return "🧮 Считаю: " + str(inp.get("command", "")).split("ask_calc/")[-1][:50]
    if name in ("Write", "Edit"):
        return "✍️ Пишу расчёт " + path.rsplit("/", 1)[-1]
    if name in ("Read", "Grep", "Glob"):
        if "bank_sync" in path: return "🗂 Смотрю очередь банка"
        if "docs/results" in path: return "📄 Читаю отчёты гипотез"
        if "hypothes" in path or "catalog" in path: return "📚 Смотрю банк гипотез"
        if "data/" in path: return "📊 Смотрю данные"
        if "scripts/" in path: return "💻 Читаю код"
        if "meetings" in path: return "🗓 Читаю протоколы созвонов"
        return "📖 Читаю файлы проекта"
    return None


def ask_claude_stream(question: str, name: str, on_stage=None, session: str | None = None, timeout: int = 1800):
    """Вопрос → Claude (stream-json): on_stage(строка) на каждом шаге. → (ответ, session_id)."""
    CALC.mkdir(parents=True, exist_ok=True)
    prompt = (f"Вопрос из исследовательского чата от {name}: {question}\n\n"
              f"Очередь банка сейчас ({time.strftime('%d.%m %H:%M')}):\n{bank_snapshot()}\n\n"
              f"Последние сообщения чата:\n{recent_chat()}")
    args = [CLAUDE, "-p", prompt, "--append-system-prompt", RULES + CALC_RULES, "--strict-mcp-config",
            "--allowedTools", *STREAM_TOOLS, "--disallowedTools", "NotebookEdit,Task",
            "--output-format", "stream-json", "--verbose"]
    if session:
        args[1:1] = ["--resume", session]
    proc = subprocess.Popen(args, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
    t0, res, last = time.time(), {}, None
    try:
        for line in proc.stdout:
            if time.time() - t0 > timeout:
                proc.kill()
                raise subprocess.TimeoutExpired(args[:2], timeout)
            try:
                ev = json.loads(line)
            except ValueError:
                continue
            if ev.get("type") == "assistant" and on_stage:
                for b in (ev.get("message") or {}).get("content") or []:
                    if b.get("type") == "tool_use":
                        st = stage_of(b)
                        if st and st != last:
                            last = st
                            on_stage(st)
            elif ev.get("type") == "result":
                res = ev
        proc.wait(timeout=30)
    finally:
        if proc.poll() is None:
            proc.kill()
    answer = (res.get("result") or "").strip()
    if not answer:
        err = (proc.stderr.read() or "").strip().splitlines()
        answer = "Ответа нет: " + ((err or ["пусто"])[-1])[:300]
    return answer, res.get("session_id")


def safe(rel: str) -> tuple[Path | None, str]:
    """Путь от корня проекта → (путь, '') или (None, почему нельзя)."""
    rel = rel.strip().strip("`\"'«»")
    p = Path(os.path.normpath(ROOT / rel))          # без раскрытия ссылок: часть данных — ссылки на архив Диска
    try:
        r = p.relative_to(ROOT).as_posix()
    except ValueError:
        return None, f"{rel}: вне проекта"
    real = p.resolve()
    if not (real.is_relative_to(ROOT) or real.is_relative_to(YD_LOCAL)):
        return None, f"{rel}: ведёт вне проекта"
    if DENY.search(r):
        return None, f"{rel}: служебный файл с ключами — не отправляется"
    if not p.exists():
        return None, f"{rel}: нет такого файла"
    return p, ""


def walk(p: Path) -> list[Path]:
    if p.is_file():
        return [p]
    out = []
    for x in sorted(p.rglob("*")):
        if not x.is_file():
            continue
        rel = x.relative_to(ROOT).as_posix() if x.is_relative_to(ROOT) else None   # симлинк на Диск — по своему пути
        if rel is not None and not DENY.search(rel):
            out.append(x)
    return out


def package(paths: list[Path], name: str | None = None) -> tuple[Path, bool]:
    """→ (что отправить, временный ли это архив). name — имя архива без .zip (например «H94»); пути внутри — от корня
    проекта, чтобы было видно, где что лежит."""
    if len(paths) == 1 and paths[0].is_file() and not name:
        return paths[0], False
    OUT.mkdir(parents=True, exist_ok=True)
    name = name or (paths[0].name if len(paths) == 1 else "файлы_" + time.strftime("%Y%m%d_%H%M"))
    z = OUT / f"{name}.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in paths:
            for f in walk(p):
                zf.write(f, f.relative_to(ROOT).as_posix())
    return z, True


def yadisk_link(path: Path) -> str | None:
    """Большой файл → Яндекс Диск (forexmodel/для_чата/) и публичная ссылка."""
    try:
        subprocess.run(["rclone", "copy", str(path), YD_DIR], check=True, capture_output=True, timeout=3600)
        r = subprocess.run(["rclone", "link", f"{YD_DIR}/{path.name}"], check=True, capture_output=True, text=True, timeout=300)
        return r.stdout.strip() or None
    except Exception:
        return None


def send_document(token: str, chat: int, path: Path, caption: str = "") -> bool:
    boundary = "----forexmodel" + str(int(time.time() * 1000))
    head = (f'--{boundary}\r\nContent-Disposition: form-data; name="chat_id"\r\n\r\n{chat}\r\n'
            f'--{boundary}\r\nContent-Disposition: form-data; name="caption"\r\n\r\n{caption[:1024]}\r\n'
            f'--{boundary}\r\nContent-Disposition: form-data; name="document"; filename="{path.name}"\r\n'
            f'Content-Type: application/octet-stream\r\n\r\n').encode()
    body = head + path.read_bytes() + f"\r\n--{boundary}--\r\n".encode()
    req = urllib.request.Request(f"https://api.telegram.org/bot{token}/sendDocument", body,
                                 {"Content-Type": f"multipart/form-data; boundary={boundary}"})
    for k in range(3):
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                return bool(json.load(r).get("ok"))
        except Exception:
            time.sleep(5 * (k + 1))
    return False


def deliver(rels: list[str], send_file, say, name: str | None = None) -> None:
    """Пути из ответа → файлы в чат (send_file(path, caption) -> bool, say(text))."""
    ok, bad = [], []
    for rel in rels:
        p, why = safe(rel)
        (ok.append(p) if p else bad.append(why))
    if bad:
        say("Не отправляю: " + "; ".join(bad))
    if not ok:
        return
    total = sum(f.stat().st_size for p in ok for f in walk(p))
    if total > MAX_TOTAL:
        say(f"Слишком много: {total / 1024 ** 3:.1f} ГБ за раз. Попросите часть (бумагу, год) — или Денис выгрузит с сервера.")
        return
    if name or len(ok) > 1 or ok[0].is_dir() or total > TG_LIMIT:
        say(f"📦 Собираю {'архив' if (len(ok) > 1 or ok[0].is_dir()) else 'файл'} ({total / 1024 ** 2:.1f} МБ)…")
    out, tmp = package(ok, name)
    size = out.stat().st_size
    try:
        if size <= TG_LIMIT:
            if not send_file(out, f"{out.name} · {size / 1024 ** 2:.1f} МБ"):
                say(f"Не получилось отправить {out.name} — попробуйте ещё раз.")
        else:
            say(f"{out.name} — {size / 1024 ** 2:.0f} МБ, больше предела Telegram. Кладу на Яндекс Диск…")
            link = yadisk_link(out)
            say(f"🔗 {out.name}: {link}" if link else "Не получилось положить на Яндекс Диск — напишите Денису.")
    finally:
        if tmp:
            out.unlink(missing_ok=True)


def result_paths(code: str) -> list[str]:
    """Всё по гипотезе для архива с результатом: отчёт и папки docs/results/<код>*, скрипты scripts/<код>*.py."""
    out = []
    for c in dict.fromkeys([code.lower(), code.lower().replace(".", "_")]):   # итерации: H96.3 → файлы h96_3*
        out += [p for p in sorted((ROOT / "docs" / "results").glob(f"{c}*")) if p.name == c or p.name[len(c):len(c) + 1] in "._"]
        out += [p for p in sorted((ROOT / "scripts").glob(f"{c}*.py")) if p.stem == c or p.stem[len(c):len(c) + 1] == "_"]
    return [p.relative_to(ROOT).as_posix() for p in dict.fromkeys(out)]


EDIT_LINE = re.compile(r"^\s*ПРАВКА:\s*(H\d+(?:\.\d+)?)\s*[—–:-]+\s*(.+?)\s*$", re.M | re.I)
EDITORS = ("@TimurMez", "@dlanovenko")     # кто может править банк из чата (Тимур, Денис)
FOLLOW = ROOT / "scripts" / "queues" / "bank_edit_follow.sh"   # будильник облака + доставка его ответа в чат


def split_edits(answer: str) -> tuple[str, list[tuple[str, str]]]:
    """Строки «ПРАВКА: Hxx — что изменить» из ответа /ask → (текст без них, [(код, просьба)])."""
    edits = [(c.upper().split(".")[0], w) for c, w in EDIT_LINE.findall(answer)]
    return EDIT_LINE.sub("", answer).strip(), edits


def queue_edit(code: str, what: str, by: str, question: str, msg_id: int | None) -> str | None:
    """Правка банка из чата → bank_sync/edits/<время>-<код>.json в ветке bank-sync (коммит через временный индекс,
    рабочую копию обхода не трогаем) + запуск облачного обхода, который внесёт её в карточку. → имя файла или None."""
    if not any(e in by for e in EDITORS):
        return None
    name = f"{time.strftime('%Y%m%d-%H%M%S')}-{code}.json"
    rec = {"code": code, "request": what, "question": question, "by": by, "msg_id": msg_id,
           "at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    env = dict(os.environ, GIT_INDEX_FILE=str(OUT / ".edit_index"))
    OUT.mkdir(parents=True, exist_ok=True)

    def git(*a, inp=None):
        return subprocess.run(["git", *a], cwd=ROOT, env=env, input=inp, capture_output=True, text=True, timeout=120, check=True).stdout.strip()

    for _ in range(4):                      # облако и сервер тоже пушат в bank-sync — при гонке повторяем
        try:
            git("fetch", "-q", "origin", "bank-sync")
            base = git("rev-parse", "FETCH_HEAD")
            git("read-tree", base)
            blob = git("hash-object", "-w", "--stdin", inp=json.dumps(rec, ensure_ascii=False, indent=1) + "\n")
            git("update-index", "--add", "--cacheinfo", f"100644,{blob},bank_sync/edits/{name}")
            commit = git("commit-tree", git("write-tree"), "-p", base, "-m", f"bank-sync: правка {code} из чата ({by})")
            git("push", "-q", "origin", f"{commit}:refs/heads/bank-sync")
            break
        except subprocess.CalledProcessError:
            time.sleep(5)
    else:
        return None
    (OUT / ".edit_index").unlink(missing_ok=True)
    subprocess.Popen([str(FOLLOW), name], cwd=ROOT, start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return name


def split_answer(answer: str) -> tuple[str, list[str]]:
    rels = FILE_LINE.findall(answer)
    return FILE_LINE.sub("", answer).strip(), rels


if __name__ == "__main__":
    a = ask_claude(" ".join(sys.argv[1:]), "проверка")
    text, rels = split_answer(a)
    print(text)
    print("файлы:", rels, [safe(r)[1] or "ok" for r in rels])
