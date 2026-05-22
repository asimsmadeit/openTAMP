"""File-backed artifact storage for non-numeric planning data."""

import json
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path

from opentamp.minimal_tamp.core.sample_encoder import to_jsonable


class ArtifactStore:
    """Store prompt, response, patch, and execution artifacts on disk.

    OpenTAMP rollout buffers are numeric arrays. Coding tasks also produce
    text and JSON payloads that should be referenced by id from training
    events instead of being forced into numeric buffers.
    """

    def __init__(self, root_dir="experiment_logs/artifacts", run_id=None,
                 default_metadata=None):
        self.root_dir = Path(root_dir)
        self.run_id = run_id or datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        self.artifact_dir = self.root_dir / self.run_id
        self.artifact_dir.mkdir(parents=True, exist_ok=True)
        self.default_metadata = dict(default_metadata or {})
        self.index_path = self.artifact_dir / "index.jsonl"
        self._metadata = {}

    def put_text(self, kind, text, metadata=None):
        """Write a text artifact and return its artifact id."""
        payload = "" if text is None else str(text)
        return self._put(kind, payload, suffix="txt", payload_format="text",
                         metadata=metadata)

    def put_json(self, kind, obj, metadata=None):
        """Write a JSON artifact and return its artifact id."""
        payload = json.dumps(to_jsonable(obj), indent=2, sort_keys=True)
        return self._put(kind, payload, suffix="json", payload_format="json",
                         metadata=metadata)

    def get(self, artifact_id):
        """Return the stored artifact payload."""
        metadata = self.get_metadata(artifact_id)
        path = Path(metadata["path"])
        if not path.is_absolute():
            path = self.artifact_dir / path
        text = path.read_text()
        if metadata.get("format") == "json":
            return json.loads(text)
        return text

    def get_metadata(self, artifact_id):
        """Return metadata for an artifact id."""
        if artifact_id in self._metadata:
            return dict(self._metadata[artifact_id])
        meta_path = self.artifact_dir / f"{artifact_id}.metadata.json"
        if not meta_path.exists():
            raise KeyError(f"Unknown artifact id: {artifact_id}")
        metadata = json.loads(meta_path.read_text())
        self._metadata[artifact_id] = metadata
        return dict(metadata)

    def _put(self, kind, payload, suffix, payload_format, metadata=None):
        safe_kind = _safe_token(kind)
        artifact_id = f"{safe_kind}-{uuid.uuid4().hex[:12]}"
        payload_path = self.artifact_dir / f"{artifact_id}.{suffix}"
        payload_path.write_text(payload)

        merged = dict(self.default_metadata)
        merged.update(metadata or {})
        record = {
            "artifact_id": artifact_id,
            "kind": kind,
            "format": payload_format,
            "path": str(payload_path),
            "file_name": payload_path.name,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        record.update(to_jsonable(merged))

        meta_path = self.artifact_dir / f"{artifact_id}.metadata.json"
        meta_path.write_text(json.dumps(record, indent=2, sort_keys=True))
        with self.index_path.open("a") as f:
            f.write(json.dumps(record, sort_keys=True) + "\n")

        self._metadata[artifact_id] = record
        return artifact_id

    def __deepcopy__(self, memo):
        return self


def _safe_token(value):
    token = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value or "artifact"))
    return token.strip("._-") or "artifact"
