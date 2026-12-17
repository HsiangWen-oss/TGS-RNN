# XORData is adapted from ODE-LSTM via CfC. The PyTorch trainer uses a separate task head and validates mode-specific caches.
# See THIRD_PARTY_NOTICES.md and licenses/.

import argparse
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from TGSRNN import TGSRNN

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(items):
        return items

# XORData generation from the supplied irregular_sampled_datasets.py.
# Copyright 2021 The ODE-LSTM Authors. All Rights Reserved.
# Cache paths and validation changed; sampling methods unchanged.
class XORData:
    def __init__(self, time_major=False, event_based=True, pad_size=32,
                 cache_dir="dataset", legacy_cache=False):
        self.pad_size = pad_size
        self.event_based = event_based
        self._abort_counter = 0
        root = Path(cache_dir)
        mode = "event" if event_based else "dense"
        self.cache_dir = root if legacy_cache else root / f"xor_{mode}_pad{pad_size}"
        if not self.load_from_cache():
            if legacy_cache:
                raise FileNotFoundError(f"Legacy XOR cache incomplete: {root}")
            self.create_dataset()
        self.validate_arrays()
        # The cached arrays contain raw elapsed intervals, not timestamps.
        self.train_elapsed /= self.pad_size
        self.test_elapsed /= self.pad_size

    def load_from_cache(self):
        names = [f"{split}_{kind}" for split in ("train", "test")
                 for kind in ("events", "elapsed", "mask", "y")]
        if not all((self.cache_dir / f"xor_{name}.npy").is_file() for name in names):
            return False
        for name in names:
            setattr(self, name, np.load(self.cache_dir / f"xor_{name}.npy", allow_pickle=False))
        print(f"Loaded XOR cache: {self.cache_dir}")
        return True

    def validate_arrays(self):
        for split, expected_size in (("train", 100000), ("test", 10000)):
            x = getattr(self, f"{split}_events")
            dt = getattr(self, f"{split}_elapsed")
            mask = getattr(self, f"{split}_mask")
            y = getattr(self, f"{split}_y")
            if (x.shape != (expected_size, self.pad_size, 1) or dt.shape != x.shape
                    or mask.shape != x.shape[:2] or y.shape != (expected_size,)):
                raise ValueError(f"Wrong XOR cache shape in {self.cache_dir}; use a fresh cache directory.")
            mask = mask.astype(bool)
            lengths = mask.sum(axis=1)
            if (not np.all(lengths >= 1) or not np.all(mask == (np.arange(self.pad_size)[None, :] < lengths[:, None]))
                    or not np.isfinite(dt).all() or np.any(dt < 0)
                    or np.any(dt[..., 0][mask] < 1) or np.any(dt[..., 0][~mask] != 0)
                    or np.any((x != 0) & (x != 1)) or np.any((y != 0) & (y != 1))):
                raise ValueError(f"Invalid XOR cache: {self.cache_dir}")
            # Dense data uses unit intervals; event data alternates until a
            # possible duplicate final event. Check mode to catch stale cache.
            if self.event_based:
                internal = np.arange(1, self.pad_size)[None, :] < (lengths[:, None] - 1)
                if np.any(internal & (x[:, 1:, 0] == x[:, :-1, 0])) or not np.any(dt > 1):
                    raise ValueError("Cache does not match event-based XOR; use a fresh cache.")
            elif np.any(dt[..., 0][mask] != 1):
                raise ValueError("Cache does not match dense XOR; use a fresh cache.")
            # Under the source encoding, dt at the next event belongs to
            # the preceding bit; the final event contributes its own bit.
            parity = ((x[:, :-1, 0] * dt[:, 1:, 0] * mask[:, 1:]).sum(axis=1)
                      + x[np.arange(expected_size), lengths - 1, 0]) % 2
            if not np.array_equal(parity, y):
                raise ValueError(f"XOR parity check failed in {self.cache_dir}")
            setattr(self, f"{split}_elapsed", dt.astype(np.float32, copy=False))
            setattr(self, f"{split}_mask", mask)

    def create_event_based_sample(self, rng):

        label = 0
        events = np.zeros([self.pad_size, 1], dtype=np.float32)
        elapsed = np.zeros([self.pad_size, 1], dtype=np.float32)
        mask = np.zeros([self.pad_size], dtype=np.bool_)

        last_char = -1
        write_index = 0
        elapsed_counter = 0
        length = rng.randint(low=2, high=self.pad_size)

        for i in range(length):
            elapsed_counter += 1

            char = int(rng.randint(low=0, high=2))
            label += char
            if last_char != char:
                events[write_index] = char
                elapsed[write_index] = elapsed_counter
                mask[write_index] = True
                write_index += 1
                elapsed_counter = 0
                if write_index >= self.pad_size - 1:
                    # Enough 1s in this sample, abort
                    self._abort_counter += 1
                    break
            last_char = char
        if elapsed_counter > 0:
            events[write_index] = char
            elapsed[write_index] = elapsed_counter
            mask[write_index] = True
        label = label % 2
        return events, elapsed, mask, label

    def create_dense_sample(self, rng):

        label = 0
        events = np.zeros([self.pad_size, 1], dtype=np.float32)
        elapsed = np.zeros([self.pad_size, 1], dtype=np.float32)
        mask = np.zeros([self.pad_size], dtype=np.bool_)

        last_char = -1
        write_index = 0
        elapsed_counter = 0

        length = rng.randint(low=2, high=self.pad_size)
        for i in range(length):
            elapsed_counter += 1

            char = int(rng.randint(low=0, high=2))
            label += char
            events[write_index] = char
            elapsed[write_index] = elapsed_counter
            mask[write_index] = True
            write_index += 1
            elapsed_counter = 0
        label = label % 2
        label2 = int(np.sum(events)) % 2
        assert label == label2
        return events, elapsed, mask, label

    def create_set(self, size, seed):
        rng = np.random.RandomState(seed)
        events_list = []
        elapsed_list = []
        mask_list = []
        label_list = []

        for i in tqdm(range(size)):
            if self.event_based:
                events, elapsed, mask, label = self.create_event_based_sample(rng)
            else:
                events, elapsed, mask, label = self.create_dense_sample(rng)
            events_list.append(events)
            elapsed_list.append(elapsed)
            mask_list.append(mask)
            label_list.append(label)

        return (
            np.stack(events_list, axis=0),
            np.stack(elapsed_list, axis=0),
            np.stack(mask_list, axis=0),
            np.stack(label_list, axis=0),
        )

    def create_dataset(self):

        print("Transforming training samples")
        (
            self.train_events,
            self.train_elapsed,
            self.train_mask,
            self.train_y,
        ) = self.create_set(100000, 1234984)
        print("Transforming test samples")
        (
            self.test_events,
            self.test_elapsed,
            self.test_mask,
            self.test_y,
        ) = self.create_set(10000, 48736)

        print("train_events.shape: ", str(self.train_events.shape))
        print("train_elapsed.shape: ", str(self.train_elapsed.shape))
        print("train_mask.shape: ", str(self.train_mask.shape))
        print("train_y.shape: ", str(self.train_y.shape))

        print("test_events.shape: ", str(self.test_events.shape))
        print("test_elapsed.shape: ", str(self.test_elapsed.shape))
        print("test_mask.shape: ", str(self.test_mask.shape))
        print("test_y.shape: ", str(self.test_y.shape))

        print("Abort counter: ", str(self._abort_counter))
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        np.save(self.cache_dir / "xor_train_events.npy", self.train_events)
        np.save(self.cache_dir / "xor_train_elapsed.npy", self.train_elapsed)
        np.save(self.cache_dir / "xor_train_mask.npy", self.train_mask)
        np.save(self.cache_dir / "xor_train_y.npy", self.train_y)

        np.save(self.cache_dir / "xor_test_events.npy", self.test_events)
        np.save(self.cache_dir / "xor_test_elapsed.npy", self.test_elapsed)
        np.save(self.cache_dir / "xor_test_mask.npy", self.test_mask)
        np.save(self.cache_dir / "xor_test_y.npy", self.test_y)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_loader(events, elapsed, mask, labels, batch_size, shuffle, num_workers, pin_memory=False):
    dataset = TensorDataset(
        torch.from_numpy(events).float(),
        torch.from_numpy(elapsed).float(),
        torch.from_numpy(mask).bool(),
        torch.from_numpy(labels).float().unsqueeze(-1),
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )


def last_valid_state(sequence: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Select the hidden state at the final non-padding timestep."""
    lengths = mask.long().sum(dim=1).clamp_min(1)
    index = lengths - 1
    batch_index = torch.arange(sequence.size(0), device=sequence.device)
    return sequence[batch_index, index]


class XORTGSRNN(nn.Module):
    def __init__(self, args):
        super().__init__()

        self.encoder = TGSRNN(
            input_size=1,
            hidden_size=args.hidden_size,
            backbone_units=args.backbone_units,
            backbone_layers=args.backbone_layers,
            activation=args.activation,

            batch_first=True,
            return_sequences=True,
            use_parallel_scan=not args.sequential_scan,
            use_rotation=args.use_rotation,
            use_causal_conv=args.use_causal_conv,
            causal_channels=args.causal_channels,
            causal_kernel_size=args.causal_kernel_size,
            causal_activation=args.causal_activation,
        )

        self.classifier = nn.Linear(args.hidden_size, 1)

    def forward(self, events, elapsed, mask):
        states, _ = self.encoder(events, elapsed)
        h_last = last_valid_state(states, mask)
        return self.classifier(h_last)

def run_once(args, seed, data, device):
    set_seed(seed)
    train_loader = make_loader(
        data.train_events, data.train_elapsed, data.train_mask, data.train_y,
        args.batch_size, True, args.num_workers, device.type == "cuda",
    )
    test_loader = make_loader(
        data.test_events, data.test_elapsed, data.test_mask, data.test_y,
        args.batch_size, False, args.num_workers, device.type == "cuda",
    )

    model = XORTGSRNN(args).to(device)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.RMSprop(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    steps_per_epoch = max(1, len(train_loader))
    global_step = 0

    print(f"\nModel: TGS-RNN | seed={seed}")
    print(f"Device: {device}")
    print(f"Rotation: {args.use_rotation} | Causal conv: {args.use_causal_conv} | Parallel scan: {not args.sequential_scan}")
    assert next(model.parameters()).device == device
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

    start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = torch.zeros((), device=device)
        correct = torch.zeros((), dtype=torch.long, device=device)
        count = 0

        for events, elapsed, mask, labels in train_loader:
            events = events.to(device, non_blocking=True)
            elapsed = elapsed.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            # Match Keras ExponentialDecay(base_lr, train_steps, decay_lr):
            lr = args.lr * (args.decay_lr ** (global_step / steps_per_epoch))
            for group in optimizer.param_groups:
                group["lr"] = lr

            optimizer.zero_grad(set_to_none=True)
            logits = model(events, elapsed, mask)
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clipnorm)
            optimizer.step()
            global_step += 1

            batch_size = labels.size(0)
            loss_sum += loss.detach() * batch_size
            correct += ((logits > 0) == (labels > 0.5)).sum()
            count += batch_size

        print(
            f"Epoch {epoch:03d}/{args.epochs} | "
            f"loss={loss_sum.item() / count:.4f} | acc={correct.item() / count:.4f} | lr={lr:.6g}"
        )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    train_seconds = time.perf_counter() - start
    model.eval()
    test_loss = torch.zeros((), device=device)
    test_correct = torch.zeros((), dtype=torch.long, device=device)
    test_count = 0
    with torch.no_grad():
        for events, elapsed, mask, labels in test_loader:
            events = events.to(device, non_blocking=True)
            elapsed = elapsed.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            logits = model(events, elapsed, mask)
            loss = criterion(logits, labels)
            batch_size = labels.size(0)
            test_loss += loss * batch_size
            test_correct += ((logits > 0) == (labels > 0.5)).sum()
            test_count += batch_size

    test_acc = test_correct.item() / test_count
    test_loss_value = test_loss.item() / test_count
    elapsed_sec = time.perf_counter() - start
    print(
        f"Test | loss={test_loss_value:.4f} | "
        f"acc={test_acc:.4f} | train_time={train_seconds:.1f}s | total_time={elapsed_sec:.1f}s"
    )

    return 100.0 * test_acc


def parse_args():
    p = argparse.ArgumentParser(description="XOR training with TGS-RNN (PyTorch, CUDA)")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--hidden_size", type=int, default=192)
    p.add_argument("--backbone_units", type=int, default=128)
    p.add_argument("--backbone_layers", type=int, default=1)
    p.add_argument("--activation", choices=["silu", "relu", "tanh", "gelu"], default="relu")
    p.add_argument("--lr", type=float, default=0.005)
    p.add_argument("--decay_lr", type=float, default=0.95)
    p.add_argument("--clipnorm", type=float, default=1.0)
    p.add_argument("--weight_decay", type=float, default=3e-6)
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--sequential_scan", action="store_true")
    p.add_argument("--use_rotation", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--use_causal_conv", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--causal_channels", type=int, default=None)
    p.add_argument("--causal_kernel_size", type=int, default=2)
    p.add_argument("--causal_activation", choices=["silu", "relu", "tanh", "gelu"], default="silu")
    p.add_argument("--device", choices=["cuda", "cpu", "auto"], default="cuda")
    p.add_argument("--event_based", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--pad_size", type=int, default=32)
    p.add_argument("--cache_dir", default="dataset")
    p.add_argument("--legacy_cache", action="store_true", help="Read original dataset/xor_*.npy files without overwriting them.")
    p.add_argument("--smoke_test", action="store_true", help="Use 128 train / 32 test samples, one epoch and one run; no cache writes.")
    return p.parse_args()


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    args = parse_args()
    if args.pad_size < 4 or min(args.epochs, args.runs, args.batch_size) < 1:
        raise ValueError("pad_size must be >= 4; epochs, runs and batch_size must be positive")
    selected = args.device
    if selected == "auto":
        selected = "cuda" if torch.cuda.is_available() else "cpu"
    if selected == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            f"CUDA is unavailable: torch={torch.__version__}, built CUDA={torch.version.cuda}. "
            "Install a CUDA-enabled PyTorch build in this Python environment and check the NVIDIA driver. "
            "Use --device cpu only if CPU execution is intentional."
        )
    device = torch.device("cuda", torch.cuda.current_device()) if selected == "cuda" else torch.device("cpu")
    print(f"PyTorch: {torch.__version__} | CUDA build: {torch.version.cuda}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(device)}")
    if args.smoke_test:
        data = XORData.__new__(XORData)
        data.pad_size, data.event_based, data._abort_counter = args.pad_size, args.event_based, 0
        data.train_events, data.train_elapsed, data.train_mask, data.train_y = data.create_set(128, 1234984)
        data.test_events, data.test_elapsed, data.test_mask, data.test_y = data.create_set(32, 48736)
        data.train_elapsed /= data.pad_size
        data.test_elapsed /= data.pad_size
        args.epochs = args.runs = 1
    else:
        data = XORData(time_major=False, event_based=args.event_based, pad_size=args.pad_size,
                       cache_dir=args.cache_dir, legacy_cache=args.legacy_cache)
    print(f"Dataset: {'event-based' if args.event_based else 'dense'} | pad_size={args.pad_size} | train={len(data.train_y)} | test={len(data.test_y)}")

    scores = []
    for run in range(args.runs):
        scores.append(run_once(args, args.seed + run, data, device))
        print(f"Accuracy [n={len(scores)}]: {np.mean(scores):.2f}% ± {np.std(scores):.2f}")
