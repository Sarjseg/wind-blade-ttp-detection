"""Dataset preparation for the KI-VISIR blade thermography project.

This module turns the raw BAM KI-VISIR release into the tabular datasets
consumed by the classifier and the segmenter. In order, it:

1. reads the inspection metadata and keeps only the thermographic images;
2. organises the thermograms into ``Normal`` / ``TTP`` folders and rasterises
   the GeoJSON polygon annotations into binary masks;
3. builds a catalogue DataFrame, parsing turbine/blade/side/clock metadata out
   of each file name;
4. splits the catalogue at the *turbine* level into train/validation/test and
   class-balances the train and validation partitions;
5. derives the segmentation DataFrames (only rows with a valid mask) and writes
   them to disk for the segmentation stage.

Paths are configured in :mod:`config` (override with ``TFM_ROOT``).

Usage::

    python src/data_preparation.py
"""

import json
import os
import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import polars as pl
from sklearn.model_selection import train_test_split

import helpers_mc as hpc
from config import PATH_DATA, PATH_RAW

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
PATH_OUT = PATH_DATA  # organised dataset

PATH_THERMO = PATH_RAW / "thermo_images"
PATH_ANNOT = PATH_RAW / "thermo_annotations"
PATH_MASKS = PATH_OUT / "masks"

# Turbine-level split proportions and per-class resampling targets.
TEST_SIZE = 0.10
VAL_SIZE = 0.15
TRAIN_PER_CLASS = 1200
VAL_PER_CLASS = 360
SEG_TRAIN_PER_CLASS = 2400
SEG_VAL_PER_CLASS = 720

# File-name grammar: Turbine-13_Blade-C_Side-SS_Clock-3_No-1
FILENAME_PATTERN = r"Turbine-(\d+)_Blade-([A-C])_Side-([A-Z]+)_Clock-(\d+)_No-(\d+)"


# ---------------------------------------------------------------------------
# Metadata
# ---------------------------------------------------------------------------
def load_thermo_metadata(path_raw: Path = PATH_RAW) -> pl.DataFrame:
    """Load the inspection metadata and keep only the thermographic rows.

    The ``.npy`` extension stored in ``file_name`` is stripped so the same base
    name resolves against the image, mask and annotation directories.
    """
    df = pl.from_pandas(pd.read_csv(path_raw / "ki_visir_metadata.csv"))
    df_thermo = df.filter(pl.col("inspection_type") == "thermo")
    df_thermo = df_thermo.with_columns(pl.col("file_name").str.replace(".npy", ""))
    print(f"Thermographic images: {len(df_thermo)}")
    return df_thermo


# ---------------------------------------------------------------------------
# Annotations -> masks / annotated previews
# ---------------------------------------------------------------------------
def _load_geojson_features(path_geojson: Path):
    """Return the list of features in a GeoJSON file, or ``[]`` if absent."""
    if not os.path.exists(path_geojson):
        return []
    with open(path_geojson, "r") as fh:
        return json.load(fh).get("features", [])


def annotate_image_from_geojson(path_image: Path, path_geojson: Path):
    """Return the RGB thermogram with its TTP polygons drawn in red, or ``None``."""
    img = cv2.imread(str(path_image))
    if img is None:
        return None
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    for feature in _load_geojson_features(path_geojson):
        coords = np.array(feature["geometry"]["coordinates"][0], dtype=np.int32)
        cv2.polylines(img, [coords], isClosed=True, color=(255, 0, 0), thickness=2)
    return img


def rasterize_mask_from_geojson(shape, path_geojson: Path) -> np.ndarray:
    """Rasterise the GeoJSON polygons into a filled binary (0/255) mask."""
    mask = np.zeros(shape[:2], dtype=np.uint8)
    for feature in _load_geojson_features(path_geojson):
        geometry = feature.get("geometry", {})
        if "coordinates" in geometry:
            coords = np.array(geometry["coordinates"][0], dtype=np.int32)
            cv2.fillPoly(mask, [coords], 255)
    return mask


def organize_images_and_masks(path_out: Path = PATH_OUT) -> None:
    """Sort thermograms into ``Normal`` / ``TTP`` folders and write the masks.

    A thermogram is labelled ``TTP`` when its GeoJSON file contains at least one
    annotated polygon, ``Normal`` otherwise. For ``TTP`` images a filled binary
    mask is rasterised into ``masks/``.
    """
    for main_folder in ["img_without_detection", "img_with_detection"]:
        for category in ["Normal", "TTP"]:
            os.makedirs(path_out / main_folder / category, exist_ok=True)
    os.makedirs(PATH_MASKS, exist_ok=True)

    for file_name in os.listdir(PATH_THERMO):
        if not file_name.endswith(".png"):
            continue
        path_src = PATH_THERMO / file_name
        path_geojson = PATH_ANNOT / file_name.replace(".png", ".geojson")
        is_ttp = len(_load_geojson_features(path_geojson)) > 0
        category = "TTP" if is_ttp else "Normal"

        # Original thermogram (no overlay).
        shutil.copy(path_src, path_out / "img_without_detection" / category / file_name)

        if is_ttp:
            annotated = annotate_image_from_geojson(path_src, path_geojson)
            if annotated is not None:
                cv2.imwrite(
                    str(path_out / "img_with_detection" / "TTP" / file_name),
                    cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR),
                )
            img = cv2.imread(str(path_src))
            mask = rasterize_mask_from_geojson(img.shape, path_geojson)
            cv2.imwrite(str(PATH_MASKS / file_name), mask)
        else:
            shutil.copy(path_src, path_out / "img_with_detection" / "Normal" / file_name)

    print("Images organised and masks written.")


# ---------------------------------------------------------------------------
# Catalogue DataFrame
# ---------------------------------------------------------------------------
def build_catalog_dataframe(path_out: Path = PATH_OUT) -> pd.DataFrame:
    """Build the image catalogue with label, paths and parsed file-name fields."""
    path_img = path_out / "img_without_detection"
    rows = []
    for file_name in os.listdir(path_img / "Normal"):
        if file_name.endswith(".png"):
            rows.append([file_name, "Normal", str(path_img / "Normal" / file_name), None])
    for file_name in os.listdir(path_img / "TTP"):
        if file_name.endswith(".png"):
            mask_path = PATH_MASKS / file_name
            rows.append([
                file_name, "TTP", str(path_img / "TTP" / file_name),
                str(mask_path) if mask_path.exists() else None,
            ])

    df = pd.DataFrame(rows, columns=["file_name", "label", "image_path", "mask_path"])

    # Parse the structured fields encoded in the file name.
    df[["Turbine", "Blade", "Side", "Clock_Position", "Number"]] = (
        df["file_name"].str.extract(FILENAME_PATTERN)
    )
    df["Turbine"] = df["Turbine"].astype(int)
    df["Clock_Position"] = df["Clock_Position"].astype(int)
    df["Number"] = df["Number"].astype(int)
    return df


# ---------------------------------------------------------------------------
# Splitting and balancing
# ---------------------------------------------------------------------------
def split_by_turbine(df: pd.DataFrame, test_size=TEST_SIZE, val_size=VAL_SIZE):
    """Split the catalogue into train/val/test by *turbine* to avoid leakage.

    Splitting on the turbine identifier (rather than on individual images)
    ensures that every thermogram of a given turbine lands in a single
    partition.
    """
    unique_turbines = df["Turbine"].unique()
    val_size_adjusted = val_size / (1 - test_size)

    turbines_train, turbines_test = train_test_split(
        unique_turbines, test_size=test_size, random_state=hpc.SEED
    )
    turbines_train, turbines_val = train_test_split(
        turbines_train, test_size=val_size_adjusted, random_state=hpc.SEED
    )

    df_train = df[df["Turbine"].isin(turbines_train)].copy()
    df_val = df[df["Turbine"].isin(turbines_val)].copy()
    df_test = df[df["Turbine"].isin(turbines_test)].copy()
    check_turbine_disjoint(df_train, df_val, df_test)
    return df_train, df_val, df_test


def check_turbine_disjoint(df_train: pd.DataFrame, df_val: pd.DataFrame, df_test: pd.DataFrame) -> None:
    """Raise if any turbine appears in more than one partition."""
    train, val, test = (set(d["Turbine"]) for d in (df_train, df_val, df_test))
    overlaps = {"train/val": train & val, "train/test": train & test, "val/test": val & test}
    leaks = {k: sorted(v) for k, v in overlaps.items() if v}
    if leaks:
        raise ValueError(f"Turbine leakage between partitions: {leaks}")


def resample_to_balance(df: pd.DataFrame, label: str, nsample: int) -> pd.DataFrame:
    """Resample every class to exactly ``nsample`` rows.

    Sampling is done with replacement when a class has fewer than ``nsample``
    rows and without replacement otherwise.
    """
    counts = df[label].value_counts()
    frames = []
    for class_label in df[label].unique():
        replace = counts[class_label] <= nsample
        frames.append(
            df[df[label] == class_label].sample(n=nsample, replace=replace, random_state=hpc.SEED)
        )
    return pd.concat(frames)


def build_classification_splits(path_out: Path = PATH_OUT) -> None:
    """Create the balanced classification dataset and persist it as a pickle."""
    df = build_catalog_dataframe(path_out)
    df_train0, df_val0, df_test = split_by_turbine(df)

    df_train = resample_to_balance(df_train0, "label", TRAIN_PER_CLASS)
    df_val = resample_to_balance(df_val0, "label", VAL_PER_CLASS)
    df_train["set"] = "train_set"
    df_val["set"] = "val_set"
    df_test["set"] = "test_set"

    pd.to_pickle((df_train, df_val, df_test), path_out / "dataset_1.pkl")
    print(f"Saved classification split: {len(df_train)} train / {len(df_val)} val / {len(df_test)} test")


# ---------------------------------------------------------------------------
# Segmentation DataFrames
# ---------------------------------------------------------------------------
def _resolve_path(path):
    """Return the absolute path if the file exists, ``None`` otherwise."""
    if path is None:
        return None
    p = Path(path)
    return str(p.resolve()) if p.exists() else None


def _resampling_pl(df: pl.DataFrame, label: str, nsample: int) -> pl.DataFrame:
    """Polars counterpart of :func:`resample_to_balance`."""
    frames = []
    for row in df[label].value_counts().iter_rows(named=True):
        replace = row["count"] <= nsample
        subset = df.filter(pl.col(label) == row[label])
        frames.append(subset.sample(n=nsample, with_replacement=replace, seed=hpc.SEED))
    return pl.concat(frames)


def _mask_exists(col: str = "mask_path") -> pl.Expr:
    return pl.col(col).map_elements(
        lambda x: Path(x).exists() if x is not None else False,
        return_dtype=pl.Boolean,
    )


def build_segmentation_dataframes(path_out: Path = PATH_OUT) -> None:
    """Derive the balanced segmentation train/test tables from the classification split.

    Only rows whose ``mask_path`` points to an existing file are kept; image and
    mask paths are resolved to absolute form and the train/validation partitions
    are class-balanced. The result is written as Excel tables for the
    segmentation stage.
    """
    df_train_pd, df_val_pd, df_test_pd = pd.read_pickle(path_out / "dataset_1.pkl")
    df_train = pl.from_pandas(df_train_pd)
    df_val = pl.from_pandas(df_val_pd)
    df_test = pl.from_pandas(df_test_pd)
    check_turbine_disjoint(df_train_pd, df_val_pd, df_test_pd)

    # Train + validation, flagged for the fastai splitter.
    df = pl.concat([df_train, df_val])
    df = df.with_columns((pl.col("set") == "val_set").alias("is_valid"))

    df_seg = df.filter(_mask_exists())
    df_seg = df_seg.unique(subset=["image_path"], keep="first", maintain_order=True)

    df_seg_train = _resampling_pl(df_seg.filter(~pl.col("is_valid")), "label", SEG_TRAIN_PER_CLASS)
    df_seg_val = _resampling_pl(df_seg.filter(pl.col("is_valid")), "label", SEG_VAL_PER_CLASS)
    df_seg = pl.concat([df_seg_train, df_seg_val]).with_columns([
        pl.col("image_path").map_elements(_resolve_path, return_dtype=pl.Utf8),
        pl.col("mask_path").map_elements(_resolve_path, return_dtype=pl.Utf8),
    ]).drop_nulls(subset=["mask_path"])

    df_seg.to_pandas().to_excel(path_out / "df_segmentation_training.xlsx", index=False)
    print(f"Segmentation training table: {len(df_seg)} rows")

    # Test table: every row is_valid=False, masks resolved and validated.
    df_test = df_test.with_columns(
        pl.lit("test").alias("set"), pl.lit(False).alias("is_valid")
    ).filter(_mask_exists()).with_columns([
        pl.col("image_path").map_elements(_resolve_path, return_dtype=pl.Utf8),
        pl.col("mask_path").map_elements(_resolve_path, return_dtype=pl.Utf8),
    ]).filter(pl.col("mask_path").is_not_null())

    df_test.to_pandas().to_excel(path_out / "df_segmentation_test.xlsx", index=False)
    print(f"Segmentation test table: {len(df_test)} rows")


def main() -> None:
    hpc.set_seed()
    organize_images_and_masks()
    build_classification_splits()
    build_segmentation_dataframes()


if __name__ == "__main__":
    main()
