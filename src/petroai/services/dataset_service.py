"""Dataset service: upload, profile, clean and version datasets.

Rules enforced here:
- The raw upload is written once and never modified. Its SHA-256 is stored.
- Cleaning creates a new version file with a log of exactly what was done.
- Uploading the same file twice returns the existing dataset.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import pandas as pd
from sqlalchemy import select

from petroai.config.settings import Settings
from petroai.data.column_mapper import ColumnMatch, map_columns
from petroai.data.lineage import safe_filename, sha256_bytes, sha256_file
from petroai.data.loaders import file_format, load_table
from petroai.data.quality import QualityReport, build_report
from petroai.data.transforms import apply_steps
from petroai.storage.db import Database
from petroai.storage.models import Dataset, DatasetVersion

logger = logging.getLogger("petroai.services.dataset")


@dataclass(frozen=True)
class VersionInfo:
    version: int
    parent_version: int | None
    n_rows: int
    n_columns: int
    transforms: list[dict[str, object]]
    created_at: datetime
    sha256: str


@dataclass(frozen=True)
class DatasetInfo:
    id: int
    name: str
    original_filename: str
    file_format: str
    sha256: str
    size_bytes: int
    uploaded_at: datetime
    versions: list[VersionInfo]

    @property
    def latest_version(self) -> int:
        return max(v.version for v in self.versions)


@dataclass
class Profile:
    frame: pd.DataFrame
    matches: list[ColumnMatch]
    report: QualityReport


class DatasetNotFoundError(LookupError):
    pass


def _info(ds: Dataset) -> DatasetInfo:
    return DatasetInfo(
        id=ds.id,
        name=ds.name,
        original_filename=ds.original_filename,
        file_format=ds.file_format,
        sha256=ds.sha256,
        size_bytes=ds.size_bytes,
        uploaded_at=ds.uploaded_at,
        versions=[
            VersionInfo(
                v.version,
                v.parent_version,
                v.n_rows,
                v.n_columns,
                list(v.transforms or []),
                v.created_at,
                v.sha256,
            )
            for v in ds.versions
        ],
    )


class DatasetService:
    def __init__(self, settings: Settings, db: Database | None = None) -> None:
        settings.ensure_directories()
        self._raw_dir = settings.raw_data_dir
        self._processed_dir = settings.processed_data_dir
        self._db = db or Database(settings.database_url)

    # --- Upload -----------------------------------------------------------------
    def ingest(self, data: bytes, filename: str, sheet: str | None = None) -> DatasetInfo:
        kind = file_format(filename)
        digest = sha256_bytes(data)
        with self._db.session() as s:
            existing = s.scalar(select(Dataset).where(Dataset.sha256 == digest))
            if existing is not None:
                logger.info("Upload matches existing dataset id=%d", existing.id)
                return _info(existing)

        frame = load_table(data, filename, sheet if sheet is not None else 0)  # validates
        raw_path = self._raw_dir / f"{digest[:12]}_{safe_filename(filename)}"
        if not raw_path.exists():
            raw_path.write_bytes(data)
        raw_path.chmod(0o444)  # read-only on disk as a second safeguard

        with self._db.session() as s:
            ds = Dataset(
                name=Path(filename).stem,
                original_filename=filename,
                file_format=kind,
                sheet=sheet,
                sha256=digest,
                raw_path=str(raw_path),
                size_bytes=len(data),
            )
            ds.versions.append(
                DatasetVersion(
                    version=0,
                    parent_version=None,
                    path=str(raw_path),
                    sha256=digest,
                    n_rows=len(frame),
                    n_columns=frame.shape[1],
                    transforms=[],
                )
            )
            s.add(ds)
            s.flush()
            logger.info("Ingested dataset id=%d rows=%d cols=%d", ds.id, len(frame), frame.shape[1])
            return _info(ds)

    # --- Read -------------------------------------------------------------------
    def list_datasets(self) -> list[DatasetInfo]:
        with self._db.session() as s:
            rows = s.scalars(select(Dataset).order_by(Dataset.uploaded_at.desc())).all()
            return [_info(d) for d in rows]

    def get(self, dataset_id: int) -> DatasetInfo:
        with self._db.session() as s:
            ds = s.get(Dataset, dataset_id)
            if ds is None:
                raise DatasetNotFoundError(f"No dataset with id {dataset_id}")
            return _info(ds)

    def load(self, dataset_id: int, version: int | None = None) -> pd.DataFrame:
        with self._db.session() as s:
            ds = s.get(Dataset, dataset_id)
            if ds is None:
                raise DatasetNotFoundError(f"No dataset with id {dataset_id}")
            target = version if version is not None else max(v.version for v in ds.versions)
            ver = next((v for v in ds.versions if v.version == target), None)
            if ver is None:
                raise DatasetNotFoundError(f"Dataset {dataset_id} has no version {target}")
            path, filename, sheet = Path(ver.path), ds.original_filename, ds.sheet
            is_raw = target == 0
        if is_raw:
            return load_table(path.read_bytes(), filename, sheet if sheet is not None else 0)
        return pd.read_csv(path)

    def profile(self, dataset_id: int, version: int | None = None) -> Profile:
        frame = self.load(dataset_id, version)
        matches = map_columns(frame)
        return Profile(frame, matches, build_report(frame, matches))

    def verify_raw(self, dataset_id: int) -> bool:
        """True if the raw file on disk still matches its stored fingerprint."""
        info = self.get(dataset_id)
        with self._db.session() as s:
            ds = s.get(Dataset, dataset_id)
            if ds is None:
                raise DatasetNotFoundError(f"No dataset with id {dataset_id}")
            path = Path(ds.raw_path)
        return path.is_file() and sha256_file(path) == info.sha256

    # --- Clean ------------------------------------------------------------------
    def create_cleaned_version(
        self, dataset_id: int, step_codes: list[str], from_version: int | None = None
    ) -> VersionInfo:
        if not step_codes:
            raise ValueError("Select at least one cleaning step.")
        info = self.get(dataset_id)
        parent = from_version if from_version is not None else info.latest_version
        prof = self.profile(dataset_id, parent)
        cleaned, log = apply_steps(prof.frame, prof.report, step_codes)

        new_version = info.latest_version + 1
        path = self._processed_dir / f"dataset{dataset_id}_v{new_version}.csv"
        cleaned.to_csv(path, index=False)
        with self._db.session() as s:
            ver = DatasetVersion(
                dataset_id=dataset_id,
                version=new_version,
                parent_version=parent,
                path=str(path),
                sha256=sha256_file(path),
                n_rows=len(cleaned),
                n_columns=cleaned.shape[1],
                transforms=[step.to_dict() for step in log],
            )
            s.add(ver)
            s.flush()
            logger.info(
                "Dataset %d: created v%d from v%d (%s)",
                dataset_id,
                new_version,
                parent,
                ", ".join(step_codes),
            )
            return VersionInfo(
                ver.version,
                ver.parent_version,
                ver.n_rows,
                ver.n_columns,
                list(ver.transforms),
                ver.created_at,
                ver.sha256,
            )
