"""Build and load activation datasets: per-participant residual-stream activations on disk.

Layout of one dataset folder:
    manifest.json        what was extracted, how, from which code and config; status
    chunk_0000.pt        {"pids": [...], "acts": tensor [n, n_layers, n_positions, d_model]}
    chunk_0001.pt        ...
Chunks are written atomically (temp file, then rename). Rerunning the same job
resumes: chunks already on disk are skipped. Rerunning with a different config
in the same folder is refused, so datasets never mix.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import torch

MANIFEST = "manifest.json"


def git_commit() -> str:
    """Current git commit (short), or 'unknown' outside a git checkout."""
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def dataset_hash(settings: dict) -> str:
    """8-character fingerprint of everything that determines the activations."""
    text = json.dumps(settings, sort_keys=True, default=str)
    return hashlib.sha256(text.encode()).hexdigest()[:8]


class ActivationDatasetBuilder:
    """Extract activations for every participant of a study, in resumable chunks.

    Dependencies are passed in, so the builder can be tested without a GPU:
        rows:          survey rows (dicts with "PID" and "survey_text"), in a fixed order
        build_prompt:  row -> TokenizedPrompt (persona + question, positions found)
        extract:       TokenizedPrompt -> tensor [n_layers, n_positions, d_model]
        settings:      dict describing the job (configs, model, positions); hashed into
                       the manifest so a folder can only ever hold one kind of dataset
    """

    def __init__(
        self,
        out_dir: Path,
        rows: list[dict],
        build_prompt: Callable,
        extract: Callable,
        settings: dict,
        chunk_size: int = 200,
    ) -> None:
        self.out_dir = Path(out_dir)
        self.rows = rows
        self.build_prompt = build_prompt
        self.extract = extract
        self.settings = settings
        self.chunk_size = chunk_size
        self.hash = dataset_hash(settings)

    # ---------- manifest ----------

    def _manifest_path(self) -> Path:
        return self.out_dir / MANIFEST

    def _check_or_create_manifest(self) -> dict:
        """Refuse to mix datasets; create the manifest on first run."""
        path = self._manifest_path()
        if path.exists():
            manifest = json.loads(path.read_text())
            if manifest["dataset_hash"] != self.hash:
                raise ValueError(
                    f"{self.out_dir} holds dataset {manifest['dataset_hash']}, this job is "
                    f"{self.hash}. Use a new output_dir, or delete the old one on purpose."
                )
            return manifest
        manifest = {
            "dataset_hash": self.hash,
            "settings": self.settings,
            "git_commit": git_commit(),
            "chunk_size": self.chunk_size,
            "n_participants": len(self.rows),
            "pids": [row["PID"] for row in self.rows],
            "status": "in_progress",
            "created": datetime.now(timezone.utc).isoformat(),
        }
        self._write_manifest(manifest)
        return manifest

    def _write_manifest(self, manifest: dict) -> None:
        tmp = self._manifest_path().with_suffix(".tmp")
        tmp.write_text(json.dumps(manifest, indent=2, default=str))
        tmp.replace(self._manifest_path())

    # ---------- chunks ----------

    def chunk_path(self, index: int) -> Path:
        return self.out_dir / f"chunk_{index:04d}.pt"

    def n_chunks(self) -> int:
        return -(-len(self.rows) // self.chunk_size)  # ceiling division

    def _build_chunk(self, index: int) -> dict:
        rows = self.rows[index * self.chunk_size : (index + 1) * self.chunk_size]
        acts = [self.extract(self.build_prompt(row)) for row in rows]
        return {"pids": [row["PID"] for row in rows], "acts": torch.stack(acts)}

    def build(self) -> Path:
        """Extract every missing chunk, then mark the dataset complete."""
        self.out_dir.mkdir(parents=True, exist_ok=True)
        manifest = self._check_or_create_manifest()

        for index in range(self.n_chunks()):
            path = self.chunk_path(index)
            if path.exists():
                print(f"chunk {index + 1}/{self.n_chunks()}: exists, skipped")
                continue
            start = time.perf_counter()
            chunk = self._build_chunk(index)
            tmp = path.with_suffix(".tmp")
            torch.save(chunk, tmp)
            tmp.replace(path)
            print(f"chunk {index + 1}/{self.n_chunks()}: {len(chunk['pids'])} participants, "
                  f"{time.perf_counter() - start:.0f}s")

        manifest.update(
            status="complete",
            completed=datetime.now(timezone.utc).isoformat(),
            shape_per_participant=list(chunk["acts"].shape[1:]) if self.n_chunks() else None,
        )
        self._write_manifest(manifest)
        return self.out_dir


@dataclass
class ActivationDataset:
    """A loaded dataset: activations [N, n_layers, n_positions, d_model] with matching PIDs."""

    pids: list[str]
    acts: torch.Tensor
    manifest: dict

    @classmethod
    def load(cls, folder: str | Path, layers: list[int] | None = None) -> ActivationDataset:
        """Load all chunks (optionally only some layers, to save memory). Requires a complete dataset."""
        folder = Path(folder)
        manifest = json.loads((folder / MANIFEST).read_text())
        if manifest["status"] != "complete":
            raise ValueError(f"{folder} is not complete (status: {manifest['status']})")
        pids, parts = [], []
        for path in sorted(folder.glob("chunk_*.pt")):
            chunk = torch.load(path)
            pids += chunk["pids"]
            parts.append(chunk["acts"] if layers is None else chunk["acts"][:, layers])
        if pids != manifest["pids"]:
            raise ValueError(f"{folder}: chunk PIDs do not match the manifest")
        return cls(pids=pids, acts=torch.cat(parts), manifest=manifest)

    def position(self, name: str) -> torch.Tensor:
        """Activations at one named position: [N, n_layers, d_model]."""
        index = self.manifest["settings"]["positions"].index(name)
        return self.acts[:, :, index]