"""获取 GitHub Release 中的固定版本数据，验证后安装到项目工作树。"""

import hashlib
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile

_RELEASES = "https://github.com/NayukiChiba/go2locomotion/releases/download"


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _fetch(url: str, target: Path, size: int) -> None:
    print(
        f"从 GitHub 下载复核数据，约 {size / 2**20:.0f} MiB",
        file=sys.stderr,
        flush=True,
    )
    total = 0
    with urlopen(url, timeout=90) as response, target.open("xb") as output:
        while chunk := response.read(1024 * 1024):
            total += len(chunk)
            if total > size:
                raise ValueError("下载内容超过清单中的文件大小")
            output.write(chunk)
            if total % (32 * 1024**2) == 0:
                print(f"已下载 {total / size:.0%}", file=sys.stderr, flush=True)


def _destination(root: Path, name: str) -> Path:
    path = Path(name)
    if (
        path.as_posix() != name
        or ".." in path.parts
        or not any(
            path.is_relative_to(folder)
            for folder in ("outputs/runs", "outputs/course/model", ".cache/unitree_go2")
        )
    ):
        raise ValueError(f"清单路径无效 {name}")
    target = root / path
    if target.resolve() != target or target.is_symlink():
        raise ValueError(f"目标路径包含符号链接 {name}")
    return target


def install_bundle(root: Path, manifest: Path, archive: Path | None = None) -> None:
    """只补齐清单中缺失的文件。遇到冲突或校验失败时不覆盖已有内容。

    Args:
        root: 仓库根目录。
        manifest: 随代码发布的版本、压缩包摘要及文件清单。
        archive: 可选的本地压缩包。
    """
    root = root.resolve()
    info = json.loads(manifest.read_text())
    files = info["files"]
    missing = {}
    for name, digest in files.items():
        target = _destination(root, name)
        if not target.exists():
            missing[name] = target
        elif not target.is_file() or _digest(target) != digest:
            raise ValueError(
                f"本地文件与发布版本不同，已保留 {name}。请先备份并移走该文件，或在新目录复核"
            )
    if not missing:
        print(f"已核对 {len(files)} 个文件，无需重复下载。")
        return

    with TemporaryDirectory(prefix=".go2-download-", dir=root) as directory:
        tmp = Path(directory)
        if archive is None:
            archive = tmp / "bundle.zip"
            url = f"{_RELEASES}/{info['tag']}/{info['asset']}"
            try:
                _fetch(url, archive, info["bytes"])
            except OSError as error:
                raise RuntimeError(
                    f"下载失败 {error}。可从 {url} 下载后运行 python main.py download --file <ZIP 路径>"
                ) from error
        else:
            archive = archive.expanduser()
        if (
            archive.stat().st_size != info["bytes"]
            or _digest(archive) != info["sha256"]
        ):
            raise ValueError("压缩包大小或 SHA-256 不匹配，请重新下载对应版本")
        try:
            with ZipFile(archive) as bundle:
                if sorted(bundle.namelist()) != sorted(files):
                    raise ValueError("压缩包内容与发布清单不一致")
                for name in missing:
                    staged = tmp / name
                    staged.parent.mkdir(parents=True, exist_ok=True)
                    with bundle.open(name) as src, staged.open("xb") as dst:
                        while chunk := src.read(1024 * 1024):
                            dst.write(chunk)
                    if _digest(staged) != files[name]:
                        raise ValueError(f"文件校验失败 {name}")
        except BadZipFile as exc:
            raise ValueError("无法读取复核压缩包") from exc
        for name, target in missing.items():
            target.parent.mkdir(parents=True, exist_ok=True)
            os.link(tmp / name, target)
    print(f"已补齐 {len(missing)} 个文件，共校验 {len(files)} 个文件。")
