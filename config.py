"""Ключ 2ГИС берём из переменной среды DGIS_API_KEY (или из файла .env рядом с этим файлом).
Ключ нигде не печатается: dgis_get() вырезает его из текста ошибок (requests кладёт полный URL с key=... в
сообщение об ошибке)."""
import os
import time
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"

try:
    from dotenv import load_dotenv
    load_dotenv(HERE / ".env")
except ImportError:
    pass


def dgis_key():
    key = os.environ.get("DGIS_API_KEY", "").strip()
    if not key:
        raise RuntimeError("Нет DGIS_API_KEY: создайте файл .env со строкой DGIS_API_KEY=... "
                           "или задайте переменную среды и перезапустите VS Code")
    return key


def _scrub(text):
    key = os.environ.get("DGIS_API_KEY", "")
    return text.replace(key, "***") if key else text


def direct_session():
    """requests.Session мимо прокси: в среде задан HTTPS_PROXY=127.0.0.1:10808 (v2rayN), а российские сайты
    (2ГИС, ГИС ЖКХ) ходим напрямую (решение владельца 2026-11-17). trust_env=False игнорирует *_PROXY."""
    s = requests.Session()
    s.trust_env = False
    return s


def dgis_get(url, params, session=None, timeout=30, retries=5):
    """GET к API 2ГИС с подставленным ключом. Возвращает (HTTP-статус, JSON); ошибки без ключа в тексте.
    Сетевые обрывы повторяются (пауза 5, 10, 20... с); ответы API (в т.ч. 403/429) возвращаются как есть."""
    s = session or direct_session()
    for attempt in range(retries + 1):
        try:
            r = s.get(url, params={**params, "key": dgis_key()}, timeout=timeout)
            return r.status_code, r.json()
        except (requests.ConnectionError, requests.Timeout) as e:
            if attempt == retries:
                raise RuntimeError(_scrub(f"{type(e).__name__}: {e}")) from None
            time.sleep(5 * 2 ** attempt)
        except Exception as e:
            raise RuntimeError(_scrub(f"{type(e).__name__}: {e}")) from None


def key_status():
    """Для проверки без раскрытия: есть ли ключ и какой длины."""
    key = os.environ.get("DGIS_API_KEY", "")
    return f"DGIS_API_KEY: {'задан' if key else 'НЕ задан'}, длина {len(key)}"
