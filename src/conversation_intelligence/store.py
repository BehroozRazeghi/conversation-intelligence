# SPDX-License-Identifier: Apache-2.0
"""Meeting store: one folder per meeting with plain files (transcript.json, record.json, meta.json and,
if kept, the audio). No database: the folder is the source of truth, easy to back up, inspect and delete."""
from __future__ import annotations

import json
import re
import shutil
import time
import uuid
from pathlib import Path

from .models import MeetingRecord, Transcript

_ID = re.compile(r'^[a-z0-9][a-z0-9_-]{0,63}$')


class MeetingStore:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _dir(self, meeting_id: str) -> Path:
        if not _ID.match(meeting_id):
            raise KeyError(meeting_id)
        return self.root / meeting_id

    def create(self, title: str, **meta) -> str:
        meeting_id = time.strftime('%Y%m%d-') + uuid.uuid4().hex[:8]
        self._dir(meeting_id).mkdir()
        self.update(meeting_id, title=title or meeting_id, created=time.strftime('%Y-%m-%dT%H:%M:%S'), status='processing', **meta)
        return meeting_id

    def update(self, meeting_id: str, **changes) -> dict:
        path = self._dir(meeting_id) / 'meta.json'
        meta = json.loads(path.read_text()) if path.exists() else {'id': meeting_id}
        meta.update(changes)
        tmp = path.with_suffix('.tmp')
        tmp.write_text(json.dumps(meta, indent=1))
        tmp.replace(path)
        return meta

    def meta(self, meeting_id: str) -> dict:
        path = self._dir(meeting_id) / 'meta.json'
        if not path.exists():
            raise KeyError(meeting_id)
        return json.loads(path.read_text())

    def save(self, meeting_id: str, transcript: Transcript | None = None, record: MeetingRecord | None = None) -> None:
        folder = self._dir(meeting_id)
        if transcript is not None:
            (folder / 'transcript.json').write_text(json.dumps(transcript.to_dict()))
        if record is not None:
            (folder / 'record.json').write_text(json.dumps(record.to_dict(), indent=1))

    def transcript(self, meeting_id: str) -> Transcript | None:
        path = self._dir(meeting_id) / 'transcript.json'
        return Transcript.from_dict(json.loads(path.read_text())) if path.exists() else None

    def record(self, meeting_id: str) -> MeetingRecord | None:
        path = self._dir(meeting_id) / 'record.json'
        return MeetingRecord.from_dict(json.loads(path.read_text())) if path.exists() else None

    def audio_path(self, meeting_id: str, suffix: str | None = None) -> Path | None:
        folder = self._dir(meeting_id)
        if suffix is not None:
            return folder / f'audio{suffix}'
        return next(iter(sorted(folder.glob('audio.*'))), None)

    def list(self) -> list[dict]:
        items = []
        for folder in self.root.iterdir():
            if (folder / 'meta.json').exists():
                items.append(json.loads((folder / 'meta.json').read_text()))
        return sorted(items, key=lambda m: m.get('created', ''), reverse=True)

    def delete(self, meeting_id: str) -> None:
        folder = self._dir(meeting_id)
        if not folder.exists():
            raise KeyError(meeting_id)
        shutil.rmtree(folder)
