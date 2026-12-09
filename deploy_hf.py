#!/usr/bin/env python
"""把仓库推成一个 Hugging Face Space。

为什么需要这个脚本：Space 的 SDK 类型、入口文件、Python 版本必须写在 README.md 顶部的
YAML front-matter 里，而 GitHub 会把那段 front-matter 渲染成首页的一张表格。为了让 GitHub
上的 README 保持干净，仓库里的 README.md 不含元数据，由本脚本在推送前把元数据注入到
一份临时副本；仓库本身与 GitHub 上的内容保持一致，不产生只为部署服务的提交。

用法：
    pip install huggingface_hub           # 只在部署机上需要，不写进 requirements.txt
    export HF_TOKEN=hf_xxx                # Windows: set HF_TOKEN=hf_xxx

    python deploy_hf.py --repo <用户名>/ecg-beat-triage --dry-run   # 先看会推哪些文件
    python deploy_hf.py --repo <用户名>/ecg-beat-triage --watch     # 推送并等构建结束
    python deploy_hf.py --repo <用户名>/ecg-beat-triage --private   # 建私有 Space（默认公开）

推送内容是 `git archive HEAD` 的结果，因此和 GitHub 上 main 分支完全一致（未提交的改动不会
被带上；工作树不干净时脚本会先提醒）。
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# Space 元数据的唯一来源。改这里，不要往 README.md 里加 front-matter。
SPACE_FRONT_MATTER = """\
---
title: 心电心拍辅助判读 · MIT-BIH AAMI 五分类
emoji: 🫀
colorFrom: gray
colorTo: teal
license: MIT
domain:
  - medical
  - time-series
tags:
  - ecg
  - mit-bih
  - aami
  - grad-cam
  - probability-calibration
sdk: gradio
sdk_version: 5.49.1
app_file: app.py
python_version: "3.11"
pinned: false
---

"""

FAILED_STAGES = {"BUILD_ERROR", "RUNTIME_ERROR", "CONFIG_ERROR", "DELETING", "PAUSED"}


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=ROOT, check=True, capture_output=True, text=True, encoding="utf-8"
    ).stdout


def _worktree_dirty() -> bool:
    return bool(_git("status", "--porcelain").strip())


def _stage_copy(dest: Path) -> list[Path]:
    """把 HEAD 的内容展开到 dest，并把元数据注入 README.md。"""
    tar_path = dest.parent / "repo.tar"
    subprocess.run(
        ["git", "archive", "HEAD", "--format=tar", "-o", str(tar_path)],
        cwd=ROOT,
        check=True,
    )
    with tarfile.open(tar_path) as tf:
        try:
            tf.extractall(dest, filter="data")
        except TypeError:  # Python < 3.12
            tf.extractall(dest)
    tar_path.unlink()

    readme = dest / "README.md"
    body = readme.read_text(encoding="utf-8")
    if body.lstrip().startswith("---"):
        raise SystemExit(
            "README.md 顶部已经有 YAML front-matter，会和注入的元数据打架。"
            "请确认仓库版 README 保持干净。"
        )
    readme.write_text(SPACE_FRONT_MATTER + body, encoding="utf-8")

    files = sorted(p for p in dest.rglob("*") if p.is_file())
    return [p.relative_to(dest) for p in files]


def _human_size(total: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if total < 1024:
            return f"{total:.1f} {unit}"
        total /= 1024
    return f"{total:.1f} TB"


def _watch(api, repo_id: str, timeout: int) -> int:
    deadline = time.time() + timeout
    last = None
    while time.time() < deadline:
        runtime = api.get_space_runtime(repo_id)
        stage = str(runtime.stage).split(".")[-1]
        if stage != last:
            print(f"[构建] {stage}")
            last = stage
        if stage == "RUNNING":
            print(f"[完成] https://huggingface.co/spaces/{repo_id}")
            return 0
        if stage in FAILED_STAGES:
            print(f"[失败] 构建停在 {stage}，看日志：https://huggingface.co/spaces/{repo_id}/logs")
            return 1
        time.sleep(10)
    print(f"[超时] {timeout}s 内没有进入 RUNNING，去日志页看进度。")
    return 1


def main() -> int:
    ap = argparse.ArgumentParser(description="把本仓库推成 Hugging Face Space")
    ap.add_argument("--repo", default=os.environ.get("HF_REPO"), help="<用户名>/<Space 名>")
    ap.add_argument("--private", action="store_true", help="建私有 Space，默认公开")
    ap.add_argument("--dry-run", action="store_true", help="只列出将要推送的文件，不联网")
    ap.add_argument("--watch", action="store_true", help="推送后轮询构建状态")
    ap.add_argument("--timeout", type=int, default=900, help="--watch 的最长等待秒数")
    ap.add_argument("--allow-dirty", action="store_true", help="工作树有未提交改动也继续")
    ap.add_argument("--message", default="sync from GitHub main", help="HF 侧提交信息")
    args = ap.parse_args()

    if not args.dry_run and not args.repo:
        print("缺 --repo <用户名>/<Space 名>（或设环境变量 HF_REPO）。", file=sys.stderr)
        return 2
    if args.repo and args.repo.count("/") != 1:
        print(f"--repo 应形如 用户名/空间名，收到的是 {args.repo!r}。", file=sys.stderr)
        return 2

    if _worktree_dirty() and not args.allow_dirty:
        print("工作树有未提交的改动，推送的会是 HEAD 的内容，不是你现在看到的样子。")
        print("先提交，或加 --allow-dirty 明确接受。")
        return 3

    with tempfile.TemporaryDirectory(prefix="hf_space_") as tmp:
        dest = Path(tmp) / "space"
        dest.mkdir()
        files = _stage_copy(dest)
        total = sum((dest / f).stat().st_size for f in files)

        print(f"[暂存] {len(files)} 个文件，{_human_size(total)}（来自 git archive HEAD）")
        for f in files:
            print(f"        {f.as_posix()}")

        if args.dry_run:
            print("[dry-run] 不联网、不上传。README 顶部将注入的元数据：")
            print("\n".join(SPACE_FRONT_MATTER.rstrip().splitlines()[:8]))
            print("        ...（完整内容见 deploy_hf.py 的 SPACE_FRONT_MATTER）")
            return 0

        token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        if not token:
            print("找不到 HF_TOKEN。到 https://huggingface.co/settings/tokens 建一个 Write 令牌，"
                  "设成环境变量再跑。", file=sys.stderr)
            return 2

        try:
            from huggingface_hub import HfApi
        except ImportError:
            print("缺 huggingface_hub：pip install huggingface_hub", file=sys.stderr)
            return 2

        api = HfApi(token=token)
        try:
            who = api.whoami()
        except Exception as exc:  # noqa: BLE001 - 令牌问题的报错形态很多，原样抛出
            print(f"令牌校验失败：{type(exc).__name__}: {exc}", file=sys.stderr)
            return 2
        print(f"[账号] {who.get('name')}")

        owner = args.repo.split("/")[0]
        if who.get("name") and str(who["name"]).lower() != owner.lower():
            print(f"注意：令牌属于 {who.get('name')}，目标仓库在 {owner} 名下。"
                  "需要组织写权限，或把 --repo 改成自己的用户名。")

        url = api.create_repo(
            repo_id=args.repo,
            repo_type="space",
            space_sdk="gradio",
            private=args.private,
            exist_ok=True,
        )
        print(f"[仓库] {url}（{'私有' if args.private else '公开'}）")

        api.upload_folder(
            repo_id=args.repo,
            repo_type="space",
            folder_path=str(dest),
            commit_message=args.message,
            delete_patterns="*",  # HF 侧不留旧文件，保持与本次推送一致
        )
        print("[推送] 完成")

    if args.watch:
        return _watch(api, args.repo, args.timeout)
    print(f"[提示] 构建进度：https://huggingface.co/spaces/{args.repo}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
