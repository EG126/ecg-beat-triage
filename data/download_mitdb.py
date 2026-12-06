"""Download MIT-BIH Arrhythmia Database (mitdb) from the PhysioNet archive mirror.

官方记录页:   https://physionet.org/content/mitdb/1.0.0/
实际下载源:   https://archive.physionet.org/physiobank/database/mitdb/
            （PhysioNet 官方归档站，文件与 physionet.org/content/mitdb/1.0.0/ 一致）

本机网络下 physionet.org 的 TLS 握手被中断（SSLEOFError），
故改用同一官方站点的归档域名；单连接被限速 ~11 KB/s，因此使用多线程 + Range 断点续传。

用法: python data/download_mitdb.py
"""
from __future__ import annotations

import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

BASE = "https://archive.physionet.org/physiobank/database/mitdb/"
OUT = Path(__file__).resolve().parent / "raw" / "mitdb"
EXT = (".hea", ".dat", ".atr")
WORKERS = 16

# 目录索引（实测抓取）给出的 48 条记录；索引请求失败时作为兜底清单。
RECORDS = [
    "100", "101", "102", "103", "104", "105", "106", "107", "108", "109",
    "111", "112", "113", "114", "115", "116", "117", "118", "119",
    "121", "122", "123", "124",
    "200", "201", "202", "203", "205", "207", "208", "209", "210", "212",
    "213", "214", "215", "217", "219", "220", "221", "222", "223",
    "228", "230", "231", "232", "233", "234",
]


def new_session() -> requests.Session:
    s = requests.Session()
    s.trust_env = False  # 绕过本机失效的代理配置，直连
    s.headers["User-Agent"] = "mitdb-prep/1.0 (research use)"
    return s


def get(s: requests.Session, url: str, headers: dict | None = None,
        timeout: int = 180, tries: int = 5) -> requests.Response:
    last: Exception | None = None
    for i in range(tries):
        try:
            r = s.get(url, headers=headers, timeout=timeout, stream=True)
            if r.status_code == 416:  # 已经下完
                return r
            r.raise_for_status()
            return r
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(1.5 * (i + 1))
    raise RuntimeError(f"GET failed: {url}") from last


def list_records(s: requests.Session) -> list[str]:
    try:
        r = get(s, BASE, timeout=60)
        found = sorted(set(re.findall(r'href="(\d{3})\.dat"', r.text)))
        r.close()
        return found or RECORDS
    except Exception as exc:  # noqa: BLE001
        print(f"  index listing failed ({exc}); using known list", file=sys.stderr)
        return RECORDS


def fetch(name: str, dest: Path) -> int:
    if dest.exists() and dest.stat().st_size > 0:
        return dest.stat().st_size
    part = dest.with_suffix(dest.suffix + ".part")
    s = new_session()
    for _ in range(6):  # 整文件级重试
        have = part.stat().st_size if part.exists() else 0
        headers = {"Range": f"bytes={have}-"} if have else {}
        try:
            r = get(s, BASE + name, headers=headers)
            if r.status_code == 416:
                break
            mode = "ab" if (have and r.status_code == 206) else "wb"
            with open(part, mode) as fh:
                for chunk in r.iter_content(65536):
                    fh.write(chunk)
            r.close()
            total = r.headers.get("Content-Range", "").rpartition("/")[2]
            if total.isdigit() and part.stat().st_size >= int(total):
                break
            if not total and r.status_code == 200:
                break  # 无 Content-Length，单次即完整
        except Exception as exc:  # noqa: BLE001
            print(f"  {name}: {type(exc).__name__}, retrying", file=sys.stderr)
            time.sleep(2)
    part.replace(dest)
    return dest.stat().st_size


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    records = list_records(new_session())
    print(f"records: {len(records)}")
    tasks = [OUT / f"{r}{e}" for r in records for e in EXT]
    t0 = time.time()
    done = 0
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futs = {ex.submit(fetch, p.name, p): p for p in tasks}
        for fut in as_completed(futs):
            p = futs[fut]
            try:
                size = fut.result()
            except Exception as exc:  # noqa: BLE001
                print(f"FAILED {p.name}: {exc}", file=sys.stderr)
                continue
            done += 1
            if done % 10 == 0 or done == len(tasks):
                mb = sum(f.stat().st_size for f in tasks if f.exists()) / 1e6
                print(f"  {done}/{len(tasks)} files, {mb:.1f} MB, "
                      f"{time.time() - t0:.0f}s")
    missing = [p.name for p in tasks if not p.exists() or p.stat().st_size == 0]
    total = sum(p.stat().st_size for p in tasks if p.exists())
    print(f"done: {len(tasks) - len(missing)}/{len(tasks)} files, "
          f"{total / 1e6:.1f} MB in {time.time() - t0:.0f}s")
    if missing:
        print("missing:", missing, file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
