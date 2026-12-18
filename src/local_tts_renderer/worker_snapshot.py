"""Content-addressed, immutable normalized documents used by batch workers."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

from .audio_integrity import digest_file
from .atomic_io import write_json_atomic
from .scheduler_scan import _document_from_payload


def _digest(payload):
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def _read_snapshot(path):
    payload = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(payload, dict) or payload.get('version') != 1 or _digest(payload) != path.stem:
        raise ValueError('Invalid document snapshot identity')
    return payload


def save_snapshot(output_dir, document, *, markdown=None):
    payload = {'metadata': asdict(document.metadata),
               'chapters': [asdict(c) for c in document.chapters],
               'navigation': [asdict(n) for n in document.navigation]}
    envelope = {'version': 1, 'source': str(document.path.resolve()), 'document': payload}
    if markdown is not None:
        envelope.update(markdown=list(markdown), sha256=digest_file(document.path))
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

    def load(self, path, source, *, markdown=None):
        path = Path(path).resolve()
        if path != self.path:
            payload = _read_snapshot(path)
            data = payload.get("document")
            if not isinstance(data, dict) or not isinstance(payload.get("source"), str):
                raise ValueError("Invalid chapter cache")
            document = _document_from_payload(Path(payload['source']), data)
            if not document.chapters or any(not c.title.strip() or not c.text.strip() for c in document.chapters):
                raise ValueError("Invalid chapter cache content")
            self.markdown = payload.get("markdown")
            self.source_hash = payload.get("sha256")
            self.path, self.document = path, document
        if self.document.path.resolve() != Path(source).resolve():
            raise ValueError('Document snapshot belongs to another source')
        if markdown is not None and (self.markdown != list(markdown)
                                     or self.source_hash != digest_file(Path(source))):
            raise ValueError("Chapter cache does not match the source content or Markdown settings")
        return self.document
