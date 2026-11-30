"""TLS-контекст для запросов к ISS Мосбиржи (iss.moex.com).

С 23.11.2026 (~23:35 по серверу) ISS отдаёт сертификат *.moex.com от «Russian Trusted Sub CA» Минцифры; системного
доверия к этому корню на сервере нет → CERTIFICATE_VERIFY_FAILED, лента сделок не собиралась. Как и в
forexmodel/broker/tinvest.py, корень (configs/certs/russian_trusted_root_ca.pem, SHA-256 D2:6D:2D:02:…:CA:8E:CF:31 —
совпадает с Госуслугами и с корнем в цепочке ISS) передаётся только запросам к ISS:
urlopen(url, context=iss_tls.CONTEXT). Глобально ничего не меняется.
"""
from __future__ import annotations

import ssl
from pathlib import Path

ROOT_CA = Path(__file__).resolve().parents[1] / "configs" / "certs" / "russian_trusted_root_ca.pem"

CONTEXT = ssl.create_default_context(cafile=str(ROOT_CA))
