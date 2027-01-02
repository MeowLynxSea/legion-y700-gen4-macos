# SPDX-License-Identifier: BSD-2-Clause-Patent
"""Prepare the pinned source tree and apply the board patch series."""
from __future__ import annotations

import gzip
import hashlib
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import tarfile
import tempfile
from typing import Callable
import zlib

from .console import c_cyan, c_green, run_cmd
from .network import (
    _download_github_with_fallback, build_network_env, candidate_mirror_modes,
    mirror_status_label, rewrite_github_url,
)
from .state import REPO_ROOT, WizardState

UPSTREAM_GIT_URL = "https://github.com/yzddmr6/onepluspad-2pro-macos.git"
UPSTREAM_PINNED_COMMIT = "7e6ee045c7da64aacc8f24fb7ec8e6a7ea2e34e0"
UPSTREAM_TREE_SHA256 = "c82d81559649fbc61c36458e1b3ff092c00ddfcb35cd13ecd9cfa73bcda8cb78"
UPSTREAM_TARBALL_URL = (
    f"https://github.com/yzddmr6/onepluspad-2pro-macos/archive/{UPSTREAM_PINNED_COMMIT}.tar.gz"
)
PATCH_SERIES_DIR = REPO_ROOT / "patches/v1.1.0-elden"


def _has_working_git() -> bool:
    git_bin = shutil.which("git")
    if not git_bin:
        return False
    try:
        res = subprocess.run([git_bin, "--version"], capture_output=True, timeout=5)
        return res.returncode == 0
    except Exception:
        return False


def _pinned_upstream_tarball(path: Path, *, extract_to: Path | None = None) -> bool:
    """Pin paths, Git executable bits and file bytes across GitHub and local repacks."""
    try:
        with tarfile.open(path, "r:gz") as archive:
            root = None
            files = []
            for member in archive:
                name = PurePosixPath(member.name)
                if name.is_absolute() or ".." in name.parts or not name.parts:
                    return False
                root = root or name.parts[0]
                if name.parts[0] != root:
                    return False
                if member.isdir():
                    continue
                if not member.isfile() or len(name.parts) < 2:
                    return False
                with archive.extractfile(member) as data:
                    sha = hashlib.file_digest(data, "sha256").hexdigest()
                relative = name.relative_to(root).as_posix()
                executable = int(bool(member.mode & 0o100))
                files.append((relative, executable, sha, member))

            digest = hashlib.sha256()
            for relative, executable, sha, _ in sorted(files, key=lambda item: item[0]):
                digest.update(f"{executable} {sha} {relative}\0".encode())
            if digest.hexdigest() != UPSTREAM_TREE_SHA256:
                return False
            if extract_to is not None:
                for relative, executable, _, member in files:
                    dest = extract_to / relative
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with archive.extractfile(member) as data, dest.open("wb") as out:
                        shutil.copyfileobj(data, out)
                    dest.chmod(0o755 if executable else 0o644)
            return True
    except (tarfile.TarError, gzip.BadGzipFile, EOFError, zlib.error):
        return False


def _prepare_upstream_via_tarball(state: WizardState, target: Path, series: list[str],
                                  download: Callable[..., Path] = _download_github_with_fallback) -> None:
    """Zero-git upstream fetcher + stock `/usr/bin/patch` applier (works without Xcode CLT)."""
    patch_bin = shutil.which("patch") or "/usr/bin/patch"
    if not Path(patch_bin).is_file():
        raise RuntimeError("未找到 git 或 /usr/bin/patch，无法准备上游驱动补丁树。")
    tar_cache = Path(state.work_dir) / "upstream" / f"onepluspad-2pro-macos-{UPSTREAM_PINNED_COMMIT[:12]}.tar.gz"
    if not tar_cache.is_file() or not _pinned_upstream_tarball(tar_cache, extract_to=target):
        if state.mirror_mode == "offline":
            raise RuntimeError(f"纯离线模式需要与上游版本 {UPSTREAM_PINNED_COMMIT[:12]} 匹配的源码压缩包 {tar_cache}")
        print(f"  [免 git 模式] 正在通过 {mirror_status_label(state)} 下载上游源码压缩包...")
        download(UPSTREAM_TARBALL_URL, tar_cache, state=state, validator=_pinned_upstream_tarball)
        if not _pinned_upstream_tarball(tar_cache, extract_to=target):
            raise ValueError(f"上游源码压缩包与版本 {UPSTREAM_PINNED_COMMIT[:12]} 不符")

    for p in series:
        pf = (PATCH_SERIES_DIR / p).resolve()
        res = subprocess.run(
            [patch_bin, "-p1", "--batch", "--forward", "-i", str(pf)],
            cwd=str(target),
            capture_output=True,
            text=True,
        )
        if res.returncode != 0:
            raise RuntimeError(f"patch 应用 {p} 失败:\n{res.stdout[-400:]}\n{res.stderr[-400:]}")
    rejs = list(target.rglob("*.rej"))
    if rejs:
        raise RuntimeError(f"patch 应用产生未合并冲突文件: {[str(r) for r in rejs[:5]]}")


def _upstream_url(state: WizardState, url: str) -> str:
    # Git and the source archive are third-party resources, never official Release assets.
    mode = candidate_mirror_modes(state, url)[0] if state.mirror_mode == "auto" else state.mirror_mode
    return rewrite_github_url(url, mode, state.custom_mirror_prefix)


def _prepare_upstream_via_git(state: WizardState, target: Path, series: list[str], source: Path | None) -> None:
    url = _upstream_url(state, UPSTREAM_GIT_URL)
    env = build_network_env(state)
    run_cmd(["git", "clone", "--no-checkout", "--no-hardlinks", "--", str(source or url), str(target)], env=env)
    git = ["git", "-C", str(target)]
    if source and state.mirror_mode != "offline":
        exists = subprocess.run([*git, "cat-file", "-e", UPSTREAM_PINNED_COMMIT], capture_output=True)
        if exists.returncode:
            run_cmd([*git, "fetch", url, UPSTREAM_PINNED_COMMIT], env=env)
    run_cmd([*git, "checkout", "--detach", UPSTREAM_PINNED_COMMIT])
    for name in series:
        run_cmd([*git, "apply", str(PATCH_SERIES_DIR / name)])


def _source_stamp(board: Path, series: list[str]) -> str:
    digest = hashlib.sha256(UPSTREAM_PINNED_COMMIT.encode())
    for name in series:
        digest.update((PATCH_SERIES_DIR / name).read_bytes())
    for path in sorted(board.rglob("*")):
        if path.is_file():
            digest.update(path.relative_to(board).as_posix().encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


def ensure_patched_upstream(state: WizardState, *, dry_run: bool = False, prefer_tarball: bool = False,
                            download: Callable[..., Path] = _download_github_with_fallback) -> Path:
    """Apply the pinned series in a private tree and publish it only after all patches succeed."""
    cache = Path(state.work_dir) / "upstream"
    source = Path(state.upstream_dir) if state.upstream_dir else cache / "onepluspad-2pro-macos"
    series = [line.strip() for line in (PATCH_SERIES_DIR / "series").read_text().splitlines()
              if line.strip() and not line.lstrip().startswith("#")]
    board = REPO_ROOT / "boards/elden"
    stamp = _source_stamp(board, series)
    # Keep the builder's source stamp stable while retiring unverified wizard caches.
    target = cache / f"onepluspad-2pro-macos-{stamp[:16]}-{UPSTREAM_TREE_SHA256[:12]}"
    stamp_file = target / ".elden-wizard-stamp"

    def cache_ready() -> bool:
        return stamp_file.is_file() and stamp_file.read_text().strip() == stamp

    if cache_ready():
        print(c_green(f"  [缓存命中] 上游代码树与补丁已是最新：{target}"))
    else:
        local_git = source if (source / ".git").exists() else None
        use_git = not prefer_tarball and _has_working_git() and (local_git is not None or state.mirror_mode != "offline")
        if dry_run:
            mode = "git" if use_git else "免 git tarball+patch"
            url = UPSTREAM_GIT_URL if use_git else UPSTREAM_TARBALL_URL
            origin = local_git if use_git and local_git else _upstream_url(state, url)
            print(c_cyan(f"  [DRY-RUN] 将以 [{mode}] 准备上游 {origin} @ {UPSTREAM_PINNED_COMMIT[:10]} 并应用 {len(series)} 个补丁 -> {target}"))
            return target

        # A user-supplied checkout and the previous cache are read-only inputs.
        cache.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=cache, prefix=".prepare-") as tmp:
            staged = Path(tmp) / "source"
            if use_git:
                try:
                    _prepare_upstream_via_git(state, staged, series, local_git)
                except subprocess.CalledProcessError as exc:
                    # A working download mirror may not implement Git smart HTTP.
                    # Only remote clone/fetch errors can use the archive fallback.
                    if state.mirror_mode != "auto" or _upstream_url(state, UPSTREAM_GIT_URL) not in exc.cmd:
                        raise
                    print("  Git 线路不可用，改用同一版本的上游源码压缩包。")
                    staged = Path(tmp) / "archive"
                    _prepare_upstream_via_tarball(state, staged, series, download)
            else:
                _prepare_upstream_via_tarball(state, staged, series, download)
            dst_board = staged / "boards/elden"
            if dst_board.exists():
                shutil.rmtree(dst_board)
            shutil.copytree(board, dst_board)
            (staged / stamp_file.name).write_text(stamp + "\n")
            try:
                staged.rename(target)
            except OSError:
                # Another wizard may have finished the same revision first.
                if not cache_ready():
                    raise
        print(c_green(f"  PASS 上游代码树与 {len(series)} 个 elden 补丁准备完成"))

    if not dry_run:
        state.upstream_dir = str(target)
        state.save()
    return target
