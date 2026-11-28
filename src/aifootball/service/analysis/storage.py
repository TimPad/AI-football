import os
import re
from functools import lru_cache
from hashlib import file_digest
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from aifootball.analytics.exchange import Limits
from aifootball.service.errors import DomainError


def limits(settings):
    return Limits(
        settings.analysis_zip_limit,
        settings.analysis_unpacked_limit,
        settings.analysis_file_limit,
        settings.analysis_json_limit,
        settings.analysis_thumb_limit,
    )


def read_upload(stream, settings):
    raw = stream.read(settings.analysis_zip_limit + 1)
    if len(raw) > settings.analysis_zip_limit:
        raise DomainError('size', 'Пакет результата превышает допустимый размер ZIP', status=413)
    return raw


def put_package(root, result):
    root = Path(root) / 'analysis'
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    key = f'{result.manifest["run_id"]}-{result.content_hash[:16]}.zip'
    path = root / key
    # Store validated files only; timestamps/order do not depend on the submitted container.
    buffer = BytesIO()
    with ZipFile(buffer, 'w') as archive:
        for name, raw in sorted(result.files.items()):
            info = ZipInfo(name, (2026, 1, 1, 0, 0, 0))
            info.compress_type = ZIP_DEFLATED
            archive.writestr(info, raw)
    raw = buffer.getvalue()
    if path.exists():
        if path.read_bytes() != raw:
            raise DomainError('storage_conflict', 'Сохранённый пакет повреждён', status=409)
        return key, None
    with path.open('xb') as target:
        os.chmod(path, 0o600)
        target.write(raw)
    return key, path


def read_file(root, key, filename):
    # Names come from the validated index, not an arbitrary request path.
    try:
        with ZipFile(Path(root) / 'analysis' / key) as archive:
            return archive.read(filename)
    except (OSError, KeyError):
        raise DomainError('not_found', 'Файл результата недоступен', status=404) from None


def read_storyboard(root, key, track_id):
    # Optional diagnostic assets for old imports are kept outside the immutable result ZIP.
    cached = Path(root) / 'track-review' / key / f'{track_id}.jpg'
    try:
        return cached.read_bytes()
    except FileNotFoundError:
        try:
            return read_file(root, key, f'thumbs/{track_id}-review.jpg')
        except DomainError:
            return None


@lru_cache(maxsize=32)
def _source_matches(path: Path, fingerprint: str, version: tuple[int, ...]) -> bool:
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest() == fingerprint


def review_video(root: Path | None, fingerprint: str) -> Path | None:
    if root is None or not isinstance(fingerprint, str) or re.fullmatch(r'[a-f0-9]{64}', fingerprint) is None:
        return None
    try:
        directory = root.resolve(strict=True)
        path = (directory / f'{fingerprint}.mp4').resolve(strict=True)
        if not path.is_relative_to(directory) or not path.is_file():
            return None
        stat = path.stat()
        version = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        return path if _source_matches(path, fingerprint, version) else None
    except OSError:
        return None
