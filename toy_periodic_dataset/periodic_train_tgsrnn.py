# Adapted from Latent ODE run_models.py for TGS-RNN reconstruction, device selection and a small smoke test.
# See THIRD_PARTY_NOTICES.md and licenses/.

###########################
# Adapted from the Latent ODE run_models.py training setup
###########################

import os
import sys
import time
import argparse
from random import SystemRandom
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.optim as optim

import lib.utils as utils
from lib.parse_datasets import parse_datasets
import torch.nn as nn
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from TGSRNN import TGSRNN


parser = argparse.ArgumentParser("TGS-RNN periodic trajectory reconstruction")
parser.add_argument("-n", type=int, default=100, help="Size of the dataset")
parser.add_argument("--niters", type=int, default=300)
parser.add_argument("--lr", type=float, default=1e-2, help="Starting learning rate")
parser.add_argument("-b", "--batch-size", type=int, default=50)
parser.add_argument("--viz", action="store_true", help="Save trajectory plots")
parser.add_argument("--save", type=str, default="experiments/", help="Checkpoint path")
parser.add_argument("--load", type=str, default=None, help="Experiment ID to load")
parser.add_argument("-r", "--random-seed", type=int, default=1991)

# Kept because parse_datasets expects the original run_models arguments.
parser.add_argument("--dataset", type=str, default="periodic")
parser.add_argument("-s", "--sample-tp", type=float, default=None)
parser.add_argument("-c", "--cut-tp", type=int, default=None)
parser.add_argument("--quantization", type=float, default=0.1)
parser.add_argument("--classif", action="store_true")
parser.add_argument("--extrap", type=int, default=0,
                    help="Number of future points; 0 means interpolation")
parser.add_argument("-t", "--timepoints", type=int, default=100)
parser.add_argument("--max-t", type=float, default=5.0)
parser.add_argument("--noise-weight", type=float, default=0.01)

# Scan-CfC settings.
parser.add_argument("--causal-kernel-size", type=int, default=2)
parser.add_argument("-l", "--latents", type=int, default=6)
parser.add_argument("-u", "--units", type=int, default=100)
parser.add_argument("--backbone-layers", type=int, default=1)
parser.add_argument("--backbone-activation", type=str, default="tanh",
                    choices=["silu", "relu", "tanh", "gelu"])

parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
parser.add_argument("--smoke-test", action="store_true", help="Run one epoch on 100 generated trajectories.")


def experiment_args():
    args = parser.parse_args()

    # -------------------------------------------------------------------------
    # Preserve the periodic experiment settings from the supplied run_models.py.
    # -------------------------------------------------------------------------
    args.dataset = "periodic"
    args.niters = 150
    args.n = 1000
    args.batch_size = 100
    args.sample_tp = 30
    args.latents = 6
    args.noise_weight = 0.01
    args.timepoints = 100
    args.max_t = 5.0
    args.extrap = 0
    args.viz = True

    # Compatibility fields used by some versions of parse_datasets.py.
    args.latent_ode = False
    args.z0_encoder = "odernn"
    args.classic_rnn = False
    args.rnn_cell = "gru"
    args.input_decay = False
    args.ode_rnn = False
    args.rnn_vae = False
    args.rec_dims = 20
    args.rec_layers = 1
    args.gen_layers = 1
    args.gru_units = 100
    args.poisson = False
    args.linear_classif = False

    args.hidden_size = 64
    args.units = 128
    args.backbone_layers = 2

    if args.smoke_test:
        args.niters = 1
        args.n = 100
        args.viz = False
    return args


device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
file_name = os.path.basename(__file__)[:-3]


def _as_1d_time(time_tensor: torch.Tensor) -> torch.Tensor:
    """Return a shared one-dimensional time grid."""
    if time_tensor.dim() == 1:
        return time_tensor
    if time_tensor.dim() == 2:
        return time_tensor[0]
    raise ValueError(f"Unsupported time tensor shape: {tuple(time_tensor.shape)}")


def _time_indices(source_tp: torch.Tensor, target_tp: torch.Tensor) -> torch.Tensor:
    """Find each target time in source_tp, allowing small float differences."""
    distances = torch.abs(source_tp[:, None] - target_tp[None, :])
    min_dist, indices = distances.min(dim=0)
    tolerance = max(1e-6, float(torch.finfo(source_tp.dtype).eps) * 100)
    if torch.any(min_dist > tolerance):
        raise ValueError("Could not align observed and prediction time grids")
    return indices


def prepare_tgsrnn_batch(batch_dict):
    """
    For interpolation, observed_tp and tp_to_predict normally share one grid.
    For extrapolation, the two grids are merged so CfC can continue evolving
    after the final observed point.
    """
    observed_data = batch_dict["observed_data"].to(device)
    observed_tp = _as_1d_time(batch_dict["observed_tp"].to(device))
    observed_mask = batch_dict.get("observed_mask")
    if observed_mask is None:
        observed_mask = torch.ones_like(observed_data)
    else:
        observed_mask = observed_mask.to(device)

    target = batch_dict["data_to_predict"].to(device)
    target_tp = _as_1d_time(batch_dict["tp_to_predict"].to(device))
    target_mask = batch_dict.get("mask_predicted_data")
    if target_mask is None:
        target_mask = torch.ones_like(target)
    else:
        target_mask = target_mask.to(device)

    # torch.unique sorts the shared time grid.
    full_tp = torch.unique(torch.cat([observed_tp, target_tp]), sorted=True)
    batch_size, _, input_dim = observed_data.shape
    full_data = torch.zeros(batch_size, full_tp.numel(), input_dim, device=device)
    full_mask = torch.zeros_like(full_data)

    observed_indices = _time_indices(full_tp, observed_tp)
    target_indices = _time_indices(full_tp, target_tp)
    full_data[:, observed_indices] = observed_data
    full_mask[:, observed_indices] = observed_mask

    # CfC consumes elapsed time, not absolute time.
    timespans = torch.zeros_like(full_tp)
    if full_tp.numel() > 1:
        timespans[1:] = full_tp[1:] - full_tp[:-1]
    timespans = timespans.unsqueeze(0).expand(batch_size, -1)

    return {
        "inputs": torch.cat([full_data, full_mask], dim=-1),
        "input_mask": full_mask,
        "timespans": timespans,
        "target": target,
        "target_mask": target_mask,
        "target_indices": target_indices,
        "full_tp": full_tp,
        "target_tp": target_tp,
        "observed_tp": observed_tp,
        "observed_data": observed_data,
        "observed_mask": observed_mask,
    }


def masked_mse(prediction, target, mask):
    squared_error = (prediction - target) ** 2
    denominator = mask.sum().clamp_min(1.0)
    return (squared_error * mask).sum() / denominator


def evaluate(model, dataloader, n_batches):
    model.eval()
    total_squared_error = 0.0
    total_observations = 0.0

    with torch.no_grad():
        for _ in range(n_batches):
            batch_dict = utils.get_next_batch(dataloader)
            batch = prepare_tgsrnn_batch(batch_dict)
            full_prediction = model(batch["inputs"], batch["timespans"])
            prediction = full_prediction[:, batch["target_indices"]]
            squared_error = (
                (prediction - batch["target"]) ** 2 * batch["target_mask"]
            ).sum()
            total_squared_error += float(squared_error)
            total_observations += float(batch["target_mask"].sum())

    return total_squared_error / max(total_observations, 1.0)


def plot_periodic_result(model, batch_dict, experiment_id, epoch):
    model.eval()
    batch = prepare_tgsrnn_batch(batch_dict)

    with torch.no_grad():
        full_prediction = model(batch["inputs"], batch["timespans"])
        prediction = full_prediction[:, batch["target_indices"]]

    target_tp = batch["target_tp"].detach().cpu().numpy()
    observed_tp = batch["observed_tp"].detach().cpu().numpy()
    target = batch["target"].detach().cpu().numpy()
    target_mask = batch["target_mask"].detach().cpu().numpy()
    observed_data = batch["observed_data"].detach().cpu().numpy()
    observed_mask = batch["observed_mask"].detach().cpu().numpy()
    prediction = prediction.detach().cpu().numpy()

    n_examples = min(3, target.shape[0])
    fig, axes = plt.subplots(n_examples, 1, figsize=(10, 3.2 * n_examples), squeeze=False)

    for row in range(n_examples):
        ax = axes[row, 0]
        # periodic is one-dimensional; select feature 0 explicitly.
        valid_target = target_mask[row, :, 0] > 0
        valid_observed = observed_mask[row, :, 0] > 0

        ax.plot(
            target_tp[valid_target],
            target[row, valid_target, 0],
            label="Ground truth",
            linewidth=2,
        )
        ax.plot(target_tp, prediction[row, :, 0], label="TGS-RNN prediction")
        ax.scatter(
            observed_tp[valid_observed],
            observed_data[row, valid_observed, 0],
            label="Observed points",
            s=22,
            zorder=3,
        )
        ax.set_title(f"Trajectory {row + 1}")
        ax.set_xlabel("Time")
        ax.set_ylabel("Value")
        ax.grid(alpha=0.25)
        ax.legend()

    fig.tight_layout()
    plot_path = f"{file_name}_{experiment_id}_epoch_{epoch:04d}.png"
    fig.savefig(plot_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved plot: {plot_path}")


class TGSRNNRegressor(nn.Module):
    """TGSRNN backbone followed by a per-time-step output projection."""

    def __init__(self, input_size, hidden_size, output_size, args):
        super().__init__()
        self.TGSRNN = TGSRNN(
            input_size=input_size,
            hidden_size=hidden_size,
            backbone_units=args.units,
            backbone_layers=args.backbone_layers,
            activation=args.backbone_activation,

            batch_first=True,
            return_sequences=True,
            use_parallel_scan=True,
    
            use_rotation= True,
            use_causal_conv=True,
            causal_kernel_size=args.causal_kernel_size,

        )
        self.readout = nn.Linear(hidden_size, output_size)

    def forward(self, inputs, timespans):
        hidden_sequence, _ = self.TGSRNN(inputs, timespans)
        return self.readout(hidden_sequence)


if __name__ == "__main__":
    args = experiment_args()
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    if args.device != "auto":
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this PyTorch environment.")
    utils.makedirs(args.save)

    torch.manual_seed(args.random_seed)
    np.random.seed(args.random_seed)

    experiment_id = args.load
    if experiment_id is None:
        experiment_id = int(SystemRandom().random() * 100000)
    ckpt_path = os.path.join(args.save, f"experiment_{experiment_id}.ckpt")

    input_command = sys.argv
    load_positions = [i for i, value in enumerate(input_command) if value == "--load"]
    if len(load_positions) == 1:
        index = load_positions[0]
        input_command = input_command[:index] + input_command[index + 2:]
    input_command = " ".join(input_command)

    utils.makedirs("results/")
    utils.makedirs("logs/")

    print(f"Device: {device}")
    print(f"Sampling dataset of {args.n} training examples")
    data_obj = parse_datasets(args, device)
    input_dim = data_obj["input_dim"]

    model_config = {
        "hidden_size": args.hidden_size,
        "backbone_units": args.units,
        "backbone_layers": args.backbone_layers,
        "activation": args.backbone_activation,
        "causal_kernel_size": args.causal_kernel_size,
    }

    # Values and observation masks are concatenated, matching the previous
    # CfC experiment's effective input representation.
    model = TGSRNNRegressor(
        input_size=input_dim * 2,
        hidden_size=args.hidden_size,
        output_size=input_dim,
        args=args,
    ).to(device)

    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    print(f"TGSRNN parameters: {parameter_count:,}")

    if args.load is not None:
        utils.get_ckpt_model(ckpt_path, model, device)
        print(f"Loaded checkpoint: {ckpt_path}")
        raise SystemExit(0)

    log_path = os.path.join("logs", f"{file_name}_{experiment_id}.log")
    logger = utils.get_logger(logpath=log_path, filepath=os.path.abspath(__file__))
    logger.info(input_command)
    logger.info(f"TGSRNN parameters: {parameter_count}")
    logger.info(f"TGSRNN hidden size: {args.hidden_size}")
    logger.info(f"TGSRNN config: {model_config}")

    optimizer = optim.Adamax(model.parameters(), lr=args.lr)
    num_batches = data_obj["n_train_batches"]
    plot_test_dict = utils.get_next_batch(data_obj["test_dataloader"])

    start_time = time.time()
    for epoch in range(1, args.niters + 1):
        model.train()
        epoch_loss_sum = 0.0

        for _ in range(num_batches):
            optimizer.zero_grad()
            utils.update_learning_rate(
                optimizer,
                decay_rate=0.999,
                lowest=args.lr / 10,
            )

            batch_dict = utils.get_next_batch(data_obj["train_dataloader"])
            batch = prepare_tgsrnn_batch(batch_dict)
            full_prediction = model(batch["inputs"], batch["timespans"])
            prediction = full_prediction[:, batch["target_indices"]]
            loss = masked_mse(prediction, batch["target"], batch["target_mask"])
            loss.backward()
            optimizer.step()
            epoch_loss_sum += float(loss.detach())

        test_mse = evaluate(
            model,
            data_obj["test_dataloader"],
            data_obj["n_test_batches"],
        )
        train_mse = epoch_loss_sum / max(num_batches, 1)
        message = (
            f"Epoch {epoch:04d} | Train MSE {train_mse:.6f} | "
            f"Test MSE {test_mse:.6f}"
        )
        logger.info(message)

        torch.save(
            {
                "args": vars(args),
                "state_dict": model.state_dict(),
                "model_config": model_config,
                "input_dim": input_dim,
                "epoch": epoch,
                "test_mse": test_mse,
            },
            ckpt_path,
        )

    elapsed = time.time() - start_time
    logger.info(f"Training time: {elapsed:.2f} seconds")
    print(f"Training time: {elapsed:.2f} seconds")

    if args.viz:
        print("Plotting final result...")
        plot_periodic_result(model, plot_test_dict, experiment_id, args.niters)

    torch.save(
        {
            "args": vars(args),
            "state_dict": model.state_dict(),
            "model_config": model_config,
            "input_dim": input_dim,
            "epoch": args.niters,
        },
        ckpt_path,
    )
    print(f"Saved checkpoint: {ckpt_path}")
