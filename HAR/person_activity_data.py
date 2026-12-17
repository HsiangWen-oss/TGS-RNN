"""Load UCI Person Activity records using this experiment's input protocol."""

import csv
from itertools import chain, groupby
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from torchvision.datasets.utils import download_url


DATA_ROOT = Path(__file__).resolve().parent / "data" / "PersonActivity" / "PersonActivity"
SOURCE_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00196/ConfLongDemo_JSI.txt"
SENSORS = {
    "010-000-024-033": 0,  # Left ankle
    "010-000-030-096": 1,  # Right ankle
    "020-000-033-111": 2,  # Chest
    "020-000-032-221": 3,  # Belt
}
# The historical classification head has 11 outputs and uses seven label bins.
ACTIVITIES = {
    "walking": 0,
    "falling": 1,
    "lying down": 2,
    "lying": 2,
    "sitting down": 3,
    "sitting": 3,
    "standing up from lying": 4,
    "standing up from sitting": 4,
    "standing up from sit on grnd": 4,
    "on all fours": 5,
    "sitting on the ground": 6,
}
LABEL_WIDTH = 11
WINDOW = 50
STRIDE = 25


def _session_windows(session, readings):
    first = next(readings)
    origin = float(first[2])
    times, positions, observed, targets = [], [], [], []

    def time_bin(row):
        return round((float(row[2]) - origin) / 100_000)

    # Group consecutive readings in file order. Timestamp sorting happens in
    # the trainers so the observation, mask and label tensors move together.
    for time, frame in groupby(chain((first,), readings), key=time_bin):
        coordinates = np.zeros((len(SENSORS), 3), dtype=np.float32)
        counts = [0] * len(SENSORS)
        labels = np.zeros(LABEL_WIDTH, dtype=np.float32)
        for _, tag, _, _, x, y, z, label in frame:
            if tag == "RecordID":
                continue
            sensor = SENSORS[tag]
            position = np.asarray((x, y, z), dtype=np.float32)
            count = counts[sensor]
            coordinates[sensor] = (
                (coordinates[sensor] * np.float32(count) + position) / np.float32(count + 1)
            )
            counts[sensor] += 1
            activity = ACTIVITIES.get(label.strip())
            if activity is not None:
                labels[activity] = 1
        times.append(time)
        positions.append(coordinates.ravel())
        observed.append(np.repeat(np.asarray(counts) > 0, 3).astype(np.float32))
        targets.append(labels)

    time_tensor = torch.tensor(times, dtype=torch.float32)
    values, masks, labels = [torch.from_numpy(np.stack(rows)) for rows in (positions, observed, targets)]
    # Keep the original window boundary convention and overlap.
    for start in range(0, len(times) - WINDOW, STRIDE):
        window = slice(start, start + WINDOW)
        yield (
            session, time_tensor[window] - time_tensor[start],
            values[window].clone(), masks[window].clone(), labels[window].clone(),
        )


def read_activity_windows(raw_file):
    """Parse the official sensor CSV into the fixed-size experiment windows."""
    with Path(raw_file).open(encoding="utf-8", newline="") as stream:
        sessions = groupby(csv.reader(stream), key=lambda row: row[0])
        return [window for session, readings in sessions for window in _session_windows(session, readings)]


def _load_activity_windows(root):
    cache = root / "processed" / "data.pt"
    if cache.exists():
        return torch.load(cache, map_location="cpu", weights_only=True)

    raw = root / "raw" / "ConfLongDemo_JSI.txt"
    if not raw.exists():
        download_url(SOURCE_URL, str(raw.parent), filename=raw.name)
    windows = read_activity_windows(raw)
    cache.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=cache.parent) as tmp:
        pending = Path(tmp) / cache.name
        torch.save(windows, pending)
        pending.replace(cache)
    return windows


def get_person_dataset(args):
    """Build the 80/20 window split, including resampling within each split."""
    limit = min(10_000, args.n)
    windows = _load_activity_windows(DATA_ROOT)[:limit]
    train, test = train_test_split(windows, train_size=0.8, random_state=42, shuffle=True)
    train = [train[i] for i in np.random.choice(len(train), len(train), replace=True)]
    test = [test[i] for i in np.random.choice(len(test), len(test), replace=True)]
    return {
        "train_dataloader": DataLoader(train, batch_size=min(len(windows), args.batch_size, args.n), shuffle=True),
        "test_dataloader": DataLoader(test, batch_size=limit),
    }
