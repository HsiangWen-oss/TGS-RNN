"""Read the PhysioNet 2012 Challenge files for Set A training and Set B testing."""

import csv
from functools import partial
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.utils.data import DataLoader


HERE = Path(__file__).resolve().parent
RAW_ROOT = HERE / "physionet2012"
CACHE_ROOT = HERE / "data" / "physionet" / "PhysioNet" / "processed"
FEATURES = (
    "Age", "Gender", "Height", "ICUType", "Weight", "Albumin", "ALP", "ALT",
    "AST", "Bilirubin", "BUN", "Cholesterol", "Creatinine", "DiasABP", "FiO2",
    "GCS", "Glucose", "HCO3", "HCT", "HR", "K", "Lactate", "Mg", "MAP",
    "MechVent", "Na", "NIDiasABP", "NIMAP", "NISysABP", "PaCO2", "PaO2",
    "pH", "Platelets", "RespRate", "SaO2", "SysABP", "Temp", "TroponinI",
    "TroponinT", "Urine", "WBC",
)
FEATURE_INDEX = {name: index for index, name in enumerate(FEATURES)}
HOUR_BIN = 0.016


def _elapsed_bin(clock):
    hours, minutes = clock.split(":")
    elapsed = float(hours) + float(minutes) / 60
    return round(elapsed / HOUR_BIN) * HOUR_BIN


def _read_record(path, label):
    times, values, masks = [], [], []
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        next(reader, None)
        readings = (row for row in reader if len(row) == 3)
        for time, samples in groupby(readings, key=lambda row: _elapsed_bin(row[0])):
            row = np.zeros(len(FEATURES), dtype=np.float32)
            counts = np.zeros(len(FEATURES), dtype=np.int32)
            for _, feature, measurement in samples:
                if feature == "RecordID":
                    continue
                index = FEATURE_INDEX[feature]
                count = counts[index]
                value = np.float32(measurement)
                row[index] = (row[index] * np.float32(count) + value) / np.float32(count + 1)
                counts[index] += 1
            times.append(time)
            values.append(row)
            masks.append((counts > 0).astype(np.float32))
    if times:
        return (
            path.stem, torch.tensor(times, dtype=torch.float32),
            torch.from_numpy(np.stack(values)), torch.from_numpy(np.stack(masks)),
            torch.tensor(label, dtype=torch.float32),
        )


def read_physio_split(raw_root, split):
    """Read patient observations and in-hospital mortality for one official set."""
    raw_root = Path(raw_root)
    outcome_file = raw_root / f"Outcomes-{split}.txt"
    records_dir = raw_root / f"set-{split}"
    if not outcome_file.is_file() or not records_dir.is_dir():
        raise FileNotFoundError(
            f"PhysioNet Set {split.upper()} is missing under {raw_root}. "
            "Download the official records and outcome files first."
        )
    with outcome_file.open(encoding="utf-8", newline="") as stream:
        outcomes = {row["RecordID"]: float(row["In-hospital_death"]) for row in csv.DictReader(stream)}
    records = []
    for path in sorted(records_dir.iterdir(), key=lambda p: p.name):
        if path.suffix.lower() == ".txt" and path.stem in outcomes:
            record = _read_record(path, outcomes[path.stem])
            if record is not None:
                records.append(record)
    return records


def _load_split(split):
    cache = CACHE_ROOT / f"set-{split}_{HOUR_BIN}.records.pt"
    legacy_records = CACHE_ROOT / f"set-{split}_{HOUR_BIN}.pt"
    legacy_labels = CACHE_ROOT / f"Outcomes-{split}.pt"
    if cache.exists():
        return torch.load(cache, map_location="cpu", weights_only=True)[:4000]
    if legacy_records.exists() and legacy_labels.exists():
        records = torch.load(legacy_records, map_location="cpu", weights_only=True)
        labels = torch.load(legacy_labels, map_location="cpu", weights_only=True)
        return [(*r[:4], labels[r[0]][4]) for r in records if r[0] in labels][:4000]

    records = read_physio_split(RAW_ROOT, split)
    if records:
        cache.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=cache.parent) as tmp:
            pending = Path(tmp) / cache.name
            torch.save(records, pending)
            pending.replace(cache)
    return records[:4000]


def _training_bounds(records):
    minima, maxima = [], []
    for _, _, measurements, mask, _ in records:
        missing = ~mask.bool()
        minima.append(measurements.masked_fill(missing, torch.inf).amin(dim=0))
        maxima.append(measurements.masked_fill(missing, -torch.inf).amax(dim=0))
    lower = torch.stack(minima).amin(dim=0)
    upper = torch.stack(maxima).amax(dim=0)
    return lower, upper.masked_fill(upper == 0, 1)


def _collate_patients(records, lower, upper, device):
    width = max(record[1].numel() for record in records)
    values = torch.zeros(len(records), width, len(FEATURES), device=device)
    masks = torch.zeros_like(values)
    durations = torch.zeros(len(records), width, device=device)
    targets = torch.empty(len(records), dtype=torch.long, device=device)
    for i, (_, time, data, mask, label) in enumerate(records):
        end = time.numel()
        # Match the reported benchmark's scaling and initial elapsed time.
        values[i, :end] = (data.to(device) - lower) / upper
        masks[i, :end] = mask
        durations[i, 0] = time[0]
        durations[i, 1:end] = torch.diff(time)
        targets[i] = label
    return values, durations, masks, targets


def get_physio(args, device):
    """Use training-set statistics for both splits and pad within each batch."""
    train = _load_split("a")
    test = _load_split("b")
    if not train or not test:
        raise ValueError("PhysioNet training and evaluation sets must both contain labeled records.")
    lower, upper = (bound.to(device) for bound in _training_bounds(train))
    collate = partial(_collate_patients, lower=lower, upper=upper, device=device)
    return {
        "train_dataloader": DataLoader(train, batch_size=args.batch_size, shuffle=True, collate_fn=collate),
        "test_dataloader": DataLoader(test, batch_size=args.batch_size, collate_fn=collate),
    }
