# Adapted from CfC train_physio.py. Added a TGS-RNN adapter and the updated cross-set evaluation pipeline.
# See THIRD_PARTY_NOTICES.md and licenses/.

import argparse
import os
import sys
from pathlib import Path

import torch
import torch.nn as nn
import pytorch_lightning as pl
#-----------版本太舊 要換新的import方式-----------
#from pytorch_lightning.metrics.functional import accuracy, auroc
#------------謝謝2.0，一堆東西要改(惱-------------
from torchmetrics.functional.classification import (
    binary_accuracy,
    binary_auroc,
)
#------------------------------------------------
import torch.nn.functional
from physionet_data import get_physio
import numpy as np
import time

from pytorch_lightning.callbacks import Callback

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR.parent))
from TGSRNN import TGSRNN



class TGSRNNClassifier(nn.Module):
    """
    Expected call:
        logits = model(x, timespans, mask)

    x         : [B, T, 41]
    timespans : [B, T] or [B, T+1]
    mask      : [B, T, 41]
    output    : [B, 2]
    """

    def __init__(self, in_features, hidden_size, out_feature, hparams,
                 use_mixed=False, use_ltc=False):
        super().__init__()

        if use_mixed:
            raise ValueError(
                "Scan-CfC replacement currently supports BEST_DEFAULT only "
                "(use_mixed=False)."
            )
        if use_ltc:
            raise ValueError("Scan-CfC does not implement LTC mode.")

        self.in_features = in_features
        self.hidden_size = hidden_size
        self.out_feature = out_feature

        self.rnn = TGSRNN(
            input_size=in_features,
            hidden_size=hidden_size,
            backbone_units=hparams["backbone_units"],
            backbone_layers=hparams["backbone_layers"],
            activation=hparams["backbone_activation"],
 
            batch_first=True,
            return_sequences=True,
            use_parallel_scan=True,

            use_rotation=False,
            use_causal_conv=False,
            causal_kernel_size=2,
        )
        self.readout = nn.Linear(hidden_size, out_feature)

        init_gain = hparams.get("init", None)
        if init_gain is not None:
            for module in self.modules():
                if isinstance(module, nn.Linear) and not isinstance(module, nn.LazyLinear):
                    nn.init.xavier_uniform_(module.weight, gain=init_gain)
                    if module.bias is not None:
                        nn.init.zeros_(module.bias)

    @staticmethod
    def _align_timespans(timespans, seq_len):
        """Align the legacy CfC time tensor with the Scan-CfC sequence length."""
        if timespans.dim() == 3 and timespans.size(-1) == 1:
            timespans = timespans.squeeze(-1)

        if timespans.dim() != 2:
            raise ValueError(
                f"timespans must have shape [B,T] or [B,T,1], got {tuple(timespans.shape)}"
            )

        if timespans.size(1) == seq_len + 1:
            # train_physio.py prepends one zero column for the legacy CfC wrapper.
            timespans = timespans[:, 1:]
        elif timespans.size(1) != seq_len:
            raise ValueError(
                f"timespans length {timespans.size(1)} does not match input length {seq_len}."
            )

        return timespans.clamp_min(0.0)

    @staticmethod
    def _forward_fill_and_concat(x, mask):
        """Reproduce the official PhysioNet input: forward-filled values + mask."""
        forwarded = torch.zeros_like(x[:, 0, :])
        prepared = []

        for t in range(x.size(1)):
            current_mask = mask[:, t, :]
            forwarded = current_mask * x[:, t, :] + (1.0 - current_mask) * forwarded
            prepared.append(torch.cat([forwarded, current_mask], dim=-1))

        return torch.stack(prepared, dim=1)

    def forward(self, x, timespans=None, mask=None):
        if mask is None:
            raise ValueError("PhysioNet Scan-CfC requires the observation mask.")

        if x.dim() != 3 or mask.shape != x.shape:
            raise ValueError(
                f"x and mask must both have shape [B,T,F], got {tuple(x.shape)} and {tuple(mask.shape)}"
            )

        prepared = self._forward_fill_and_concat(x, mask)
        if prepared.size(-1) != self.in_features:
            raise ValueError(
                f"Expected {self.in_features} prepared features, got {prepared.size(-1)}."
            )

        if timespans is None:
            timespans = torch.ones(
                x.size(0), x.size(1), device=x.device, dtype=x.dtype
            )
        else:
            timespans = self._align_timespans(timespans, x.size(1))
            timespans = timespans.to(device=x.device, dtype=x.dtype)

        hidden_seq, _ = self.rnn(prepared, timespans)

        # Select the last timestamp containing at least one real observation,
        # so padded timesteps cannot change the classifier input.
        valid_steps = mask.any(dim=-1)
        lengths = valid_steps.long().sum(dim=1).clamp(min=1)
        last_index = lengths - 1
        batch_index = torch.arange(x.size(0), device=x.device)
        h_last = hidden_seq[batch_index, last_index]

        return self.readout(h_last)


class SpeedCallback(Callback):
    def on_train_epoch_start(self, trainer, pl_module):
        self._start = time.time()

    def on_train_epoch_end(self, trainer, pl_module, unused=None):
        # The reproducing the mTAN times and calibrating to our GPU shows that my GPU is 1.33 times faster
        print(f"Took {1.34*(time.time()-self._start)/60:0.3f} minutes")


class PhysionetLearner(pl.LightningModule):
    def __init__(self, model, hparams):
        super().__init__()
        self.model = model
        self.hparams_config = dict(hparams)
        self.loss_fn = nn.CrossEntropyLoss(
            weight=torch.Tensor((1.0, hparams["class_weight"]))
        )
        self._hparams = hparams
        self._all_rocs = []
        #-------累積整個 validation/test set 的預測機率與 label，最後一次計算 AUROC。--------
        self.validation_predictions = []
        self.validation_targets = []

        self.test_predictions = []
        self.test_targets = []
        #---------------------------------------------------------------

    def _prepare_batch(self, batch):
        x, tt, mask, y = batch
        #--------絕對時間，這只做一次差分--------------
        #t_elapsed = tt[:, 1:] - tt[:, :-1]
        #-------------------------------------------
        t_fill = torch.zeros(tt.size(0), 1, device=x.device)
        #--------------tt是另一程式碼已處裡好的值，可直接套----------
        #t = torch.cat((t_fill, t_elapsed), dim=1)
        t = torch.cat((t_fill, tt), dim=1)
        #---------------------------------------------------------
        return x, t, mask, y

    def training_step(self, batch, batch_idx):
        x, tt, mask, y = self._prepare_batch(batch)

        y_hat = self.model.forward(x, tt, mask)
        y_hat = y_hat.view(-1, y_hat.size(-1))
        y = y.view(-1)
        loss = self.loss_fn(y_hat, y)
        preds = torch.argmax(y_hat.detach(), dim=-1)

        #acc = accuracy(preds, y)----old code
        acc = binary_accuracy(preds, y)
        self.log("train_acc", acc, prog_bar=True)
        self.log("train_loss", loss, prog_bar=True)
        return loss
    #------------old------------------------
    # def validation_step(self, batch, batch_idx):
    #     x, tt, mask, y = self._prepare_batch(batch)

    #     y_hat = self.model.forward(x, tt, mask)
    #     y_hat = y_hat.view(-1, y_hat.size(-1))
    #     y = y.view(-1).long()

    #     loss = self.loss_fn(y_hat, y)

    #     preds = torch.argmax(y_hat, dim=1)

    #     #acc = accuracy(preds, y)----old code
    #     acc = binary_accuracy(preds, y)
    #     softmax = torch.nn.functional.softmax(y_hat, dim=1)[:, 1]
    #     self.log("val_loss", loss, prog_bar=True)
    #     self.log("val_acc", acc, prog_bar=True)
    #     return [softmax, y]
    def validation_step(self, batch, batch_idx):
        x, tt, mask, y = self._prepare_batch(batch)

        y = y.long()
        logits = self.model(x, tt, mask)
        loss = self.loss_fn(logits, y)
        #loss = self.loss_func(logits, y)

        probabilities = torch.softmax(logits, dim=1)[:, 1]

        self.validation_predictions.append(
            probabilities.detach()
        )
        self.validation_targets.append(
            y.detach()
        )

        self.log(
            "val_loss",
            loss,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            batch_size=x.size(0),
        )

        return loss
    #-------------只要 class 裡仍存在這個名稱，Lightning 2.x 就會直接丟NotImplementedError
    # def validation_epoch_end(self, validation_step_outputs):
    #     all_preds = torch.cat([l[0] for l in validation_step_outputs])
    #     all_labels = torch.cat([l[1] for l in validation_step_outputs])

    #     #auc = auroc(all_preds, all_labels, pos_label=1) ---- old code
    #     auc = binary_auroc(all_preds, all_labels, pos_label=1)
    #     self._all_rocs.append(auc)
    #     self.log("val_rocauc", auc, prog_bar=True)
    #---------------------以下是new 替代部分-------------------------------------------
    def on_validation_epoch_start(self):
        self.validation_predictions.clear()
        self.validation_targets.clear()

    def on_validation_epoch_end(self):
        if not self.validation_predictions:
            return

        probabilities = torch.cat(
            self.validation_predictions,
            dim=0,
        )

        targets = torch.cat(
            self.validation_targets,
            dim=0,
        ).long()

        rocauc = binary_auroc(
            probabilities,
            targets,
        )

        predictions = (
            probabilities >= 0.5
        ).long()

        accuracy_value = binary_accuracy(
            predictions,
            targets,
        )

        self.log(
            "val_rocauc",
            rocauc,
            prog_bar=True,
            sync_dist=True,
        )

        self.log(
            "val_accuracy",
            accuracy_value,
            prog_bar=True,
            sync_dist=True,
        )

        self.validation_predictions.clear()
        self.validation_targets.clear()
    #-------------------------------------------------------------------
    #-----------與前面問題一樣，要改-----------------------
    # def test_step(self, batch, batch_idx):
    #     # Here we just reuse the validation_step for testing
    #     return self.validation_step(batch, batch_idx)

    # def test_epoch_end(self, test_step_outputs):
    #     return self.validation_epoch_end(test_step_outputs)
    #--------------------------------------------------
    def test_step(self, batch, batch_idx):
        x, tt, mask, y = self._prepare_batch(batch)

        y = y.long()
        logits = self.model(x, tt, mask)
        #loss = self.loss_func(logits, y)
        loss = self.loss_fn(logits, y)

        probabilities = torch.softmax(logits, dim=1)[:, 1]

        self.test_predictions.append(
            probabilities.detach()
        )
        self.test_targets.append(
            y.detach()
        )

        self.log(
            "test_loss",
            loss,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            batch_size=x.size(0),
        )

        return loss
    
    def on_test_epoch_start(self):
        self.test_predictions.clear()
        self.test_targets.clear()
    
    def on_test_epoch_end(self):
        if not self.test_predictions:
            return

        probabilities = torch.cat(
            self.test_predictions,
            dim=0,
        )

        targets = torch.cat(
            self.test_targets,
            dim=0,
        ).long()

        rocauc = binary_auroc(
            probabilities,
            targets,
        )

        predictions = (
            probabilities >= 0.5
        ).long()

        accuracy_value = binary_accuracy(
            predictions,
            targets,
        )

        # 保留官方 score() 可能讀取的名稱。
        self.log(
            "val_rocauc",
            rocauc,
            prog_bar=True,
            sync_dist=True,
        )

        self.log(
            "val_accuracy",
            accuracy_value,
            prog_bar=True,
            sync_dist=True,
        )

        self.test_predictions.clear()
        self.test_targets.clear()
    #---------------------------------------------------------
    #--------------讓 Lightning 使用預設 optimizer step，要改----
    # def configure_optimizers(self):
    #     optim = "rmsprop"
    #     if "optim" in self._hparams.keys():
    #         optim = self._hparams["optim"]
    #     optimizer = {
    #         "adamw": torch.optim.AdamW,
    #         "adam": torch.optim.Adam,
    #         "rmsprop": torch.optim.RMSprop,
    #     }[optim]
    #     # optimizer = torch.optim.Adam(
    #     optimizer = optimizer(
    #         self.model.parameters(),
    #         lr=self._hparams["base_lr"],
    #         weight_decay=self._hparams["weight_decay"],
    #     )
    #     def lamb_f(epoch):
    #         lr = self._hparams["decay_lr"] ** epoch
    #         # print(f"LEARNING RATE = {lr:0.4g} (epoch={epoch})")
    #         return lr

    #     scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lamb_f)
    #     # scheduler = torch.optim.lr_scheduler.LambdaLR(
    #     #     optimizer, lambda epoch: self._hparams["decay_lr"] ** epoch
    #     # )
    #     return [optimizer], [scheduler]
    #----------------------------------------------------------------
    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.hparams_config["base_lr"],
            weight_decay=self.hparams_config[
                "weight_decay"
            ],
        )

        scheduler = (
            torch.optim.lr_scheduler.ExponentialLR(
                optimizer,
                gamma=self.hparams_config[
                    "decay_lr"
                ],
            )
        )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "epoch",
                "frequency": 1,
            },
        }
    #----------------------讓 Lightning 使用預設 optimizer step，會是最穩定且最不容易重複套用 scheduler 的方式，故停用----------
    # def optimizer_step(
    #     self,
    #     current_epoch,
    #     batch_nb,
    #     optimizer,
    #     optimizer_idx,
    #     closure,
    #     on_tpu=False,
    #     using_native_amp=False,
    #     using_lbfgs=False,
    # ):
    #     optimizer.optimizer.step(closure=closure)
    #     # Apply weight constraints
    #     if self._hparams["use_ltc"]:
    #         self.model.rnn_cell.apply_weight_constraints()
    #--------------------------------------------------------------------------------------------------------------------

def eval(hparams, speed=False):
    # torch.set_num_threads(4)
    model = TGSRNNClassifier(
        in_features=41 * 2,
        hidden_size=hparams["hidden_size"],
        out_feature=2,
        hparams=hparams,
        use_mixed=hparams["use_mixed"],
        use_ltc=hparams["use_ltc"],
    )
    learner = PhysionetLearner(model, hparams)

    class FakeArg:
        batch_size = 32
        classif = True
        n = 8000
        extrap = False
        sample_tp = None
        cut_tp = None

    fake_arg = FakeArg()
    fake_arg.batch_size = hparams["batch_size"]
    device = "cpu"
    data_obj = get_physio(fake_arg, device)
    train_loader = data_obj["train_dataloader"]
    test_loader = data_obj["test_dataloader"]

    gpu_name = "cpu"
    if "CUDA_VISIBLE_DEVICES" in os.environ.keys():
        gpu_name = str(os.environ["CUDA_VISIBLE_DEVICES"])

    trainer = pl.Trainer(
        max_epochs=hparams["epochs"],
        gradient_clip_val=hparams["clipnorm"],
        #----已不支援----
        #gpus=1,
        #---------------
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        default_root_dir=SCRIPT_DIR,
        callbacks=[SpeedCallback()] if speed else None,
        #----暫時不用-----
        logger=False
        #----------------
    )
    #-----------check problem---------
    print("train_loader type:", type(train_loader))
    print("test_loader type:", type(test_loader))

    print("train batches:", len(train_loader))
    print("test batches:", len(test_loader))

    first_batch = next(iter(train_loader))

    print("Batch type:", type(first_batch))

    if isinstance(first_batch, dict):
        for key, value in first_batch.items():
            if torch.is_tensor(value):
                print(key, value.shape, value.dtype)
            else:
                print(key, type(value))
    else:
        print(
            "Batch content:",
            [
                (item.shape, item.dtype)
                if torch.is_tensor(item)
                else type(item)
                for item in first_batch
            ],
        )
    #-----------------------------------
    trainer.fit(
        #-----------
        # learner,
        # train_loader,
        #-----------
        model=learner,
        train_dataloaders=train_loader,
    )
    #results = trainer.test(learner, test_loader)[0]
    #return float(results["val_rocauc"])
    results = trainer.test(
        model=learner,
        dataloaders=test_loader,
    )
    
    print("Test results:", results)
    if not results:
        raise RuntimeError("trainer.test() returned an empty result list.")

    if "val_rocauc" not in results[0]:
        raise KeyError(
            f"'val_rocauc' not found in test results. "
            f"Available keys: {list(results[0].keys())}"
        )

    return float(results[0]["val_rocauc"])



# AUC: 83.90 % +-0.22
BEST_DEFAULT = {
    "epochs": 57,
    "class_weight": 11.69,
    "clipnorm": 0,
    "hidden_size": 256,#256
    "base_lr": 0.002,
    "decay_lr": 0.9,
    "backbone_activation": "silu",
    "backbone_units": 64,
    "backbone_dr": 0.2,
    "backbone_layers": 2,
    "weight_decay": 4e-06,
    "optim": "adamw",
    "init": 0.5,
    "batch_size": 128,
    "use_mixed": False,
    "no_gate": False,
    "minimal": False,
    "use_ltc": False,
}

# 0.8397588133811951
BEST_MIXED = {
    "epochs": 65,
    "class_weight": 5.91,
    "clipnorm": 0,
    "hidden_size": 64,
    "base_lr": 0.001,
    "decay_lr": 0.9,
    "backbone_activation": "lecun",
    "backbone_units": 64,
    "backbone_dr": 0.3,
    "backbone_layers": 2,
    "weight_decay": 4e-06,
    "optim": "adamw",
    "init": 0.6,
    "batch_size": 128,
    "use_mixed": True,
    "no_gate": False,
    "minimal": False,
    "use_ltc": False,
}

# 0.8395 $\pm$ 0.0033
BEST_NO_GATE = {
    "epochs": 58,
    "class_weight": 7.73,
    "clipnorm": 0,
    "hidden_size": 64,
    "base_lr": 0.003,
    "decay_lr": 0.73,
    "backbone_activation": "relu",
    "backbone_units": 192,
    "backbone_dr": 0.0,
    "backbone_layers": 2,
    "weight_decay": 5e-05,
    "optim": "adamw",
    "init": 0.55,
    "batch_size": 128,
    "use_mixed": False,
    "no_gate": True,
    "minimal": False,
    "use_ltc": False,
}
# test AUC 0.6431 $\pm$ 0.0180
BEST_MINIMAL = {
    "epochs": 116,
    "class_weight": 18.25,
    "clipnorm": 0,
    "hidden_size": 64,
    "base_lr": 0.003,
    "decay_lr": 0.72,
    "backbone_activation": "tanh",
    "backbone_units": 64,
    "backbone_dr": 0.1,
    "backbone_layers": 3,
    "weight_decay": 5e-05,
    "optim": "adamw",
    "init": 0.53,
    "batch_size": 128,
    "use_mixed": False,
    "no_gate": False,
    "minimal": True,
    "use_ltc": False,
}
# 0.6577
BEST_LTC = {
    "optimizer": "adam",
    "base_lr": 0.05,
    "decay_lr": 0.95,
    "backbone_activation": "lecun",
    "forget_bias": 2.4,
    "epochs": 80,
    "class_weight": 8,
    "clipnorm": 0,
    "hidden_size": 64,
    "backbone_units": 64,
    "backbone_dr": 0.1,
    "backbone_layers": 3,
    "weight_decay": 0,
    "optim": "adamw",
    "init": 0.53,
    "batch_size": 64,
    "use_mixed": False,
    "no_gate": False,
    "minimal": False,
    "use_ltc": True,
}


def score(config, n=5):

    means = []
    for i in range(n):
        means.append(eval(config, speed=True))
    print(f"Test AUC: {np.mean(means):0.4f} $\\pm$ {np.std(means):0.4f} ")




if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--use_mixed", action="store_true")
    parser.add_argument("--no_gate", action="store_true")
    parser.add_argument("--minimal", action="store_true")
    parser.add_argument("--use_ltc", action="store_true")
    args = parser.parse_args()

    if args.use_mixed or args.use_ltc:
        parser.error("TGS-RNN does not implement the CfC mixed or LTC variants.")

    if args.minimal:
        score(BEST_MINIMAL)
    elif args.no_gate:
        score(BEST_NO_GATE)
    else:
        score(BEST_DEFAULT)
