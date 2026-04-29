"""Data loading utilities.

The raw Retailrocket dataset is large, especially item_properties*.csv.  The
functions below read it in chunks and keep only the part that is useful for
this recommender: the latest category of each item.
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Iterable

import pandas as pd


RAW_FILES = (
    "category_tree.csv",
    "events.csv",
    "item_properties_part1.csv",
    "item_properties_part2.csv",
)


def ensure_raw_files(data_dir: Path) -> None:
    """Extract small required CSV files from archive.zip when needed.

    item_properties files are intentionally not extracted by default. They are
    streamed from the archive by extract_item_categories.
    """
    data_dir.mkdir(parents=True, exist_ok=True)
    archive_path = data_dir / "archive.zip"

    if not archive_path.exists():
        return

    with zipfile.ZipFile(archive_path) as archive:
        for name in ("events.csv", "category_tree.csv"):
            target = data_dir / name
            if not target.exists():
                archive.extract(name, data_dir)


def load_events(data_dir: Path) -> pd.DataFrame:
    """Load event log with memory-aware dtypes."""
    ensure_raw_files(data_dir)
    events_path = data_dir / "events.csv"
    if not events_path.exists():
        raise FileNotFoundError(
            f"{events_path} not found. Put archive.zip or events.csv into {data_dir}."
        )

    events = pd.read_csv(
        events_path,
        dtype={
            "timestamp": "int64",
            "visitorid": "int32",
            "event": "category",
            "itemid": "int32",
            "transactionid": "float64",
        },
    )
    events["datetime"] = pd.to_datetime(events["timestamp"], unit="ms")
    events["month"] = events["datetime"].dt.to_period("M").astype(str)
    return events


def load_category_tree(data_dir: Path) -> pd.DataFrame:
    """Load item category hierarchy."""
    ensure_raw_files(data_dir)
    path = data_dir / "category_tree.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Put archive.zip or category_tree.csv into {data_dir}."
        )
    return pd.read_csv(path)


def _iter_property_chunks_from_zip(
    archive_path: Path,
    members: Iterable[str],
    chunksize: int,
):
    with zipfile.ZipFile(archive_path) as archive:
        for member in members:
            with archive.open(member) as file_obj:
                yield from pd.read_csv(
                    file_obj,
                    chunksize=chunksize,
                    dtype={
                        "timestamp": "int64",
                        "itemid": "int32",
                        "property": "object",
                        "value": "object",
                    },
                )


def extract_item_categories(
    data_dir: Path,
    chunksize: int = 500_000,
    force: bool = False,
) -> pd.DataFrame:
    """Build latest item -> category mapping.

    The full item_properties tables contain over twenty million rows. For this
    project we use categoryid as a robust product characteristic and read only
    rows where property == 'categoryid'. The result is cached as
    item_category_latest.csv.
    """
    data_dir.mkdir(parents=True, exist_ok=True)
    output_path = data_dir / "item_category_latest.csv"
    counts_path = data_dir / "item_property_counts.json"

    if output_path.exists() and not force:
        return pd.read_csv(output_path, dtype={"itemid": "int32", "categoryid": "int32"})

    archive_path = data_dir / "archive.zip"
    if not archive_path.exists():
        # If the user extracted properties manually, stream them from disk.
        property_files = [
            data_dir / "item_properties_part1.csv",
            data_dir / "item_properties_part2.csv",
        ]
        if not all(path.exists() for path in property_files):
            raise FileNotFoundError(
                "Neither archive.zip nor item_properties_part*.csv files were found."
            )

        chunks = []
        property_counts: dict[str, int] = {}
        for path in property_files:
            for chunk in pd.read_csv(
                path,
                chunksize=chunksize,
                dtype={
                    "timestamp": "int64",
                    "itemid": "int32",
                    "property": "object",
                    "value": "object",
                },
            ):
                vc = chunk["property"].value_counts()
                for key, value in vc.items():
                    property_counts[str(key)] = property_counts.get(str(key), 0) + int(value)
                category_chunk = chunk.loc[
                    chunk["property"].eq("categoryid"),
                    ["timestamp", "itemid", "value"],
                ].copy()
                if not category_chunk.empty:
                    chunks.append(category_chunk)
    else:
        chunks = []
        property_counts: dict[str, int] = {}
        members = ("item_properties_part1.csv", "item_properties_part2.csv")
        for chunk in _iter_property_chunks_from_zip(archive_path, members, chunksize):
            vc = chunk["property"].value_counts()
            for key, value in vc.items():
                property_counts[str(key)] = property_counts.get(str(key), 0) + int(value)

            category_chunk = chunk.loc[
                chunk["property"].eq("categoryid"),
                ["timestamp", "itemid", "value"],
            ].copy()
            if not category_chunk.empty:
                chunks.append(category_chunk)

    if not chunks:
        raise ValueError("No categoryid rows were found in item properties.")

    categories = pd.concat(chunks, ignore_index=True)
    categories["categoryid"] = pd.to_numeric(categories["value"], errors="coerce")
    categories = categories.dropna(subset=["categoryid"])
    categories["categoryid"] = categories["categoryid"].astype("int32")
    categories["itemid"] = categories["itemid"].astype("int32")

    latest = (
        categories.sort_values(["itemid", "timestamp"])
        .drop_duplicates("itemid", keep="last")[["itemid", "categoryid"]]
        .reset_index(drop=True)
    )
    latest.to_csv(output_path, index=False)

    with counts_path.open("w", encoding="utf-8") as file_obj:
        json.dump(property_counts, file_obj, ensure_ascii=False, indent=2)

    return latest


def load_item_categories(data_dir: Path) -> pd.DataFrame:
    """Load cached categories or build them from raw item_properties."""
    return extract_item_categories(data_dir, force=False)
