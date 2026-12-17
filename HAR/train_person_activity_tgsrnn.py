# Uses the CfC Person Activity training setup with a TGS-RNN head, stable timestamp sorting and device selection.
# See THIRD_PARTY_NOTICES.md and licenses/.

import argparse
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import pytorch_lightning as pl

from person_activity_data import get_person_dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from TGSRNN import TGSRNN


class FakeArg:
    batch_size = 64
    classif = True
    extrap = False
    sample_tp = None
    cut_tp = None
    n = 10000


class PersonActivityLearner(pl.LightningModule):
    def __init__(self, model, hparams):
        super().__init__()
        self.model = model
        self.loss_fn = nn.CrossEntropyLoss()
        self.cfg = hparams

    def _prepare_batch(self, batch):
        _, t, x, mask, y = batch

        # Dataset returns timestamps, not elapsed durations.
        if not torch.isfinite(t).all():
            raise ValueError("Person Activity contains non-finite timestamps.")

        # Sort out-of-order observations together with values, masks and labels.
        # Stable sorting preserves the original order of equal timestamps.
        t_elapsed = t[:, 1:] - t[:, :-1]
        if (t_elapsed < 0).any():
            if not getattr(self, "_reported_unsorted_timestamps", False):
                print(
                    "[Time preprocessing] Out-of-order timestamps detected: "
                    f"{(t_elapsed < 0).sum().item()} negative intervals "
                    f"in this batch; min raw dt={t_elapsed.min().item():g}. "
                    "Sorting timestamps and aligned values/masks/labels."
                )
                self._reported_unsorted_timestamps = True
            t, order = torch.sort(t, dim=1, stable=True)

            def reorder(z):
                index = order.unsqueeze(-1).expand(-1, -1, z.size(-1))
                return z.gather(1, index)

            x = reorder(x)
            mask = reorder(mask)
            y = reorder(y)
            t_elapsed = t[:, 1:] - t[:, :-1]

        # Preserve original first-step convention and time scale.
        dt = torch.cat((torch.zeros_like(t[:, :1]), t_elapsed), dim=1)
        dt = dt * self.cfg["tau"]
        if not torch.isfinite(dt).all() or (dt < 0).any():
            raise ValueError("Invalid elapsed durations after preprocessing; check timestamps and tau.")

        return x, dt, mask, y


    @staticmethod
    def _select_labeled_steps(y_hat, y):
        enable_signal = torch.sum(y, dim=-1) > 0.0

        y_hat = y_hat[enable_signal]
        y = y[enable_signal]
        y = torch.argmax(y, dim=-1)

        return y_hat, y

    def training_step(self, batch, batch_idx):
        x, t, mask, y = self._prepare_batch(batch)

        y_hat = self.model(x, t, mask=mask)
        y_hat, y = self._select_labeled_steps(y_hat, y)

        loss = self.loss_fn(y_hat, y)

        preds = torch.argmax(y_hat.detach(), dim=-1)
        acc = (preds == y).float().mean()

        self.log(
            "train_loss", loss,
            prog_bar=True,
            on_step=False,
            on_epoch=True,
        )
        self.log(
            "train_acc", acc,
            prog_bar=True,
            on_step=False,
            on_epoch=True,
        )

        return loss

    def test_step(self, batch, batch_idx):
        x, t, mask, y = self._prepare_batch(batch)

        y_hat = self.model(x, t, mask=mask)
        y_hat, y = self._select_labeled_steps(y_hat, y)

        loss = self.loss_fn(y_hat, y)

        preds = torch.argmax(y_hat, dim=-1)
        acc = (preds == y).float().mean()

        self.log(
            "test_loss", loss,
            prog_bar=True,
            on_step=False,
            on_epoch=True,
        )
        self.log(
            "test_acc", acc,
            prog_bar=True,
            on_step=False,
            on_epoch=True,
        )

        return loss

    def configure_optimizers(self):
        # Match the current CfC baseline implementation.
        optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.cfg["base_lr"],
            weight_decay=self.cfg["weight_decay"],
        )

        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lambda epoch: self.cfg["decay_lr"] ** epoch,
        )

        return [optimizer], [scheduler]


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def run(model, hparams, model_name, accelerator="auto"):
    # Independent script + fixed seed for reproducibility.
    SEED = 42
    pl.seed_everything(SEED, workers=True)

    fake_arg = FakeArg()
    fake_arg.batch_size = hparams["batch_size"]

    data_obj = get_person_dataset(fake_arg)
    train_loader = data_obj["train_dataloader"]
    test_loader = data_obj["test_dataloader"]

    learner = PersonActivityLearner(model, hparams)

    print("=" * 72)
    print(f"Model             : {model_name}")
    print(f"Trainable params  : {count_parameters(model):,}")
    print(f"Epochs            : {hparams['epochs']}")
    print(f"Batch size        : {hparams['batch_size']}")
    print(f"Learning rate     : {hparams['base_lr']}")
    print(f"Tau               : {hparams['tau']}")
    print("=" * 72)

    trainer = pl.Trainer(
        max_epochs=hparams["epochs"],
        gradient_clip_val=hparams["clipnorm"],
        accelerator=accelerator,
        devices=1,
        logger=False,
        enable_checkpointing=False,
    )

    start = time.perf_counter()
    trainer.fit(learner, train_loader)
    train_seconds = time.perf_counter() - start

    results = trainer.test(learner, test_loader)[0]

    print("=" * 72)
    print(f"Model             : {model_name}")
    print(f"Trainable params  : {count_parameters(model):,}")
    print(f"Training time (s) : {train_seconds:.3f}")
    print(f"Test loss         : {float(results['test_loss']):.6f}")
    print(f"Test accuracy     : {float(results['test_acc']):.6f}")
    print("=" * 72)


HPARAMS = {
    "epochs": 100,
    "clipnorm": 0,
    "hidden_size": 448,
    "base_lr": 0.002,
    "decay_lr": 0.97,
    "backbone_activation": "silu",
    "backbone_units": 64,
    "backbone_layers": 1,
    "weight_decay": 0.0001,
    "tau": 10,
    "batch_size": 64,

    "use_parallel_scan": True,
}


class TGSRNNPersonActivity(nn.Module):
    def __init__(self, hparams):
        super().__init__()

        self.core = TGSRNN(
            input_size=24,
            hidden_size=hparams["hidden_size"],
            backbone_units=hparams["backbone_units"],
            backbone_layers=hparams["backbone_layers"],
            activation=hparams["backbone_activation"],

            batch_first=True,
            return_sequences=True,
            use_parallel_scan=hparams["use_parallel_scan"],

            use_rotation= False,
            use_causal_conv=False,
            causal_kernel_size=2,
        )

        self.readout = nn.Linear(hparams["hidden_size"], 11)

    def forward(self, x, t, mask=None):
        if mask is None:
            raise ValueError("mask is required for Person Activity.")

        # Match the information available to the original CfC:
        # 12 observed values + 12 observation-mask channels.
        u = torch.cat([x, mask], dim=-1)

        hidden_seq, _ = self.core(u, t)
        return self.readout(hidden_seq)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train TGS-RNN on Person Activity")
    parser.add_argument("--accelerator", choices=("auto", "cpu", "gpu"), default="auto")
    args = parser.parse_args()
    model = TGSRNNPersonActivity(HPARAMS)
    run(model, HPARAMS, "TGSRNN", accelerator=args.accelerator)
