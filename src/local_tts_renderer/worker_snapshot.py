"""Content-addressed, immutable normalized documents used by batch workers."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

from .atomic_io import write_json_atomic
from .scheduler_scan import _document_from_payload


def _digest(payload):
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def _read_snapshot(path):
    payload = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(payload, dict) or payload.get('version') != 1 or _digest(payload) != path.stem:
        raise ValueError('Invalid document snapshot identity')
    return payload


def save_snapshot(output_dir, document):
    payload = {'metadata': asdict(document.metadata),
               'chapters': [asdict(c) for c in document.chapters],
               'navigation': [asdict(n) for n in document.navigation]}
    envelope = {'version': 1, 'source': str(document.path.resolve()), 'document': payload}
    path = Path(output_dir) / '.cache' / 'documents' / f'{_digest(envelope)}.json'
    try:
        _read_snapshot(path)
    except (OSError, ValueError, RecursionError):
        # Only the planner has the authoritative source for an atomic repair.
        write_json_atomic(path, envelope)
    return path


class SnapshotReader:
    def __init__(self):
        self.path = None
        self.document = None

    def load(self, path, source):
        path = Path(path).resolve()
        if path != self.path:
            payload = _read_snapshot(path)
            document = _document_from_payload(Path(payload['source']), payload['document'])
            self.path, self.document = path, document
        if self.document.path.resolve() != Path(source).resolve():
            raise ValueError('Document snapshot belongs to another source')
        return self.document
