"""Shared readers and writers for scene metadata and tensor files."""

import hashlib
import json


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
