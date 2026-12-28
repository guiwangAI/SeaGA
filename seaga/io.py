"""Shared readers and writers for scene metadata and tensor files."""

from contextlib import contextmanager
import hashlib
import json
import os


def js(path):
    return json.loads(path.read_text(encoding='utf8'))


def sha(path):
    with path.open('rb') as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 ** 2), b''):
            digest.update(chunk)
    return digest.hexdigest()


def load_tensor(path):
    import torch
    return torch.load(path, map_location='cpu', weights_only=True)


def save_tensor(obj, path):
    import torch
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.pt.part')
    torch.save(obj, temp)
    temp.replace(path)


@contextmanager
def exclusive_lock(path):
    """Fail immediately if another process owns the training lock."""
    with path.open('a+b') as lock:
        if os.name == 'nt':
            import msvcrt
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            try:
                yield
            finally:
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            yield  # Closing the file releases flock.
