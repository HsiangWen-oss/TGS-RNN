# TGS-RNN

Time-Gated Scan Recurrent Neural Network (TGS-RNN) is an independent research and engineering project on irregularly sampled time series. Its PyTorch model computes an input-dependent affine transition at each observation and composes the transitions with a parallel prefix scan. The model combines elapsed-time gating with optional complex rotation.

[中文技術報告與架構圖](docs/technical-report.zh-TW.md) · [中文版報告 PDF](docs/TGS-RNN-Technical-Report-zh-TW.pdf)

## License

Original TGS-RNN contributions are licensed under the [MIT License](LICENSE). Third-party components retain their respective licenses. [Third-party notices](THIRD_PARTY_NOTICES.md)

## Quick start

From the project root, install [PyTorch for your CPU or CUDA environment](https://pytorch.org/get-started/locally/). The core requires only `torch`. Install the experiment dependencies with `python -m pip install -r requirements.txt`.

```python
import torch
from TGSRNN import TGSRNN

model = TGSRNN(input_size=12, hidden_size=64, use_rotation=True,
               use_causal_conv=True, causal_kernel_size=2)
u = torch.randn(8, 50, 12)
dt = torch.rand(8, 50, 1)

sequence, h_last = model(u, dt)
print(sequence.shape, h_last.shape)  # [8, 50, 64], [8, 64]
```

The default layout is `u[B,T,D]`, with elapsed durations `dt[B,T]` or `dt[B,T,1]`. Supply finite, nonnegative durations. Convert absolute timestamps to successive differences in the data pipeline. Omitted `dt` means unit intervals. With `batch_first=False` the input, durations and output sequence are time-first. An explicit `h0[B,H]` overrides the shared initial state in either layout. Set `return_sequences=False` to return only `h_last`. For CUDA, move the model and tensors to the same device.

## Architecture

For an observation $u_t$ and its elapsed duration $\Delta t_t$, the real-valued recurrence is

$$
\alpha_t=\sigma(-f_\theta(u_t)\odot\Delta t_t),\qquad
x_t=\alpha_t\odot x_{t-1}+(1-\alpha_t)\odot h_\theta(u_t).
$$

The dynamics and candidate MLPs use separate parameters. Their output layers are linear. Rotation replaces the recurrent coefficient with $\alpha_t e^{i\phi_t}$ and shares the same real gate between each pair of real and imaginary channels. A left-padded causal convolution on $[u,\Delta t]$ can add a correction to $\phi_t$ through a zero-initialized linear projection. The phase comes from the dynamics MLP and the optional correction. The elapsed duration multiplies the rate in the sigmoid.

Each transition has the form $x_t=A_t\odot x_{t-1}+B_t$. The coefficients are independent of $x_{t-1}$, so the pairs can be computed in parallel and composed in chronological order. Hillis–Steele scan has $O(\log T)$ parallel depth and $O(T\log T)$ work per state feature. The sequential path uses the same coefficients as the scan.

| Argument | Default | Meaning |
|---|---|---|
| `input_size` | `None` | Infer feature width on first forward pass |
| `hidden_size` | `32` | Real state width, even when rotation is enabled |
| `backbone_units` | `64` | MLP hidden width |
| `backbone_layers` | `1` | MLP hidden layers. Zero uses a single linear map |
| `activation` | `"silu"` | MLP hidden activation |
| `batch_first` | `True` | Batch-first input and sequence output |
| `return_sequences` | `True` | Return `(sequence, h_last)` |
| `use_parallel_scan` | `True` | Use Hillis–Steele scan |
| `use_rotation` | `False` | Pack complex state as real half followed by imaginary half |
| `use_causal_conv` | `False` | Correct the rotation angle using local causal context |
| `causal_channels` | `None` | Use `backbone_units` convolution channels |
| `causal_kernel_size` | `3` | Causal window length in events |
| `causal_activation` | `"silu"` | Activation after convolution |
| `learnable_initial_state` | `True` | Train a shared, zero-initialized vector. False uses fixed zeros |

The activation options are `silu`, `relu`, `tanh`, `gelu` and `identity`. At zero elapsed time the gate is $\sigma(0)=0.5$. The core accepts every supplied step, so the caller handles padding, observation masks, missing values and task-specific readouts. Passing `h_last` to another chunk carries the recurrent state. The convolution starts each call with left padding.

## Experiments

Run the commands below from the project root. XOR and Toy Periodic generate synthetic data locally.

### Dense and event-based XOR

```sh
python 01XOR/train_xor_tgsrnn.py --device auto
python 01XOR/train_xor_tgsrnn.py --device auto --no-event_based
```

The target is binary sequence parity. The generator uses 100,000 training and 10,000 test examples with separate fixed dataset seeds. Dense samples use unit intervals before normalization. Event samples encode bit transitions and their elapsed durations. The reader divides raw intervals by `pad_size` (32 by default) once, validates the encoding, and stores the two modes separately under `01XOR/dataset/`. The classifier reads the last valid event using the padding mask. Use `--legacy_cache` to read existing flat `xor_*.npy` files for the selected mode.

The default TGS-RNN run uses 100 epochs, a batch size of 128, hidden width 192, a 128-unit one-layer ReLU backbone, RMSprop with initial LR 0.005, rotation and a two-event causal window. The default is three runs with training seeds starting at 1234. Use `--no-use_causal_conv` for rotation alone and add `--no-use_rotation` for the real-valued model. The device options are `cpu`, `cuda` and `auto`.

The optional TensorFlow CfC baseline uses the same data generator and cache. Its default configuration trains for 200 epochs. TensorFlow selects its available devices.

```sh
python -m pip install -r requirements-cfc-tensorflow.txt
python 01XOR/train_xor_cfc.py
python 01XOR/train_xor_cfc.py --no-event_based
```

### Toy Periodic reconstruction

```sh
python toy_periodic_dataset/periodic_train_tgsrnn.py --device auto
python toy_periodic_dataset/periodic_train_cfc.py --device auto
```

The scripts generate 1,000 trajectories, use an 80/20 split, and subsample 30 observations per trajectory from a shared grid of 100 irregular time points. Values and observation masks are inputs to the model, and successive time differences supply the elapsed durations. The readout reconstructs the trajectory over the target grid with masked mean squared error.

Both scripts use 150 epochs, a batch size of 100, hidden width 64, a two-layer 128-unit tanh backbone and Adamax with initial LR 0.01. The TGS-RNN run enables rotation and uses kernel size 2. Use `--causal-kernel-size 64` to try a larger window. Logs, checkpoints and plots are generated under `toy_periodic_dataset/`.

### Person Activity (HAR)

Install the real-data experiment dependencies. For CUDA, install matching PyTorch and torchvision builds first.

```sh
python -m pip install -r requirements-har-physionet.txt
python HAR/train_person_activity_tgsrnn.py --accelerator auto
python HAR/train_person_activity_cfc.py --model cfc --accelerator auto
```

The loader downloads `ConfLongDemo_JSI.txt` on first use. You can also place that file in `HAR/data/PersonActivity/PersonActivity/raw/`. The scripts use overlapping 50-step windows with stride 25, a random 80/20 window split, and resampling within each split. The default command runs one training job. Use `--accelerator cpu` or `--accelerator gpu` to choose a device. [UCI Localization Data for Person Activity](https://archive.ics.uci.edu/dataset/196/localization+data+for+person+activity)

### PhysioNet 2012

Install `requirements-har-physionet.txt` as above. Download the data before starting either trainer.

```sh
python physionet2012/downloadfile_full_8000.py
python physionet2012/train_physio_tgsrnn.py
python physionet2012/train_physio_cfc.py
```

For a manual download, extract the official Set A and Set B archives into `physionet2012/physionet2012/set-a/` and `physionet2012/physionet2012/set-b/`. Put `Outcomes-a.txt` and `Outcomes-b.txt` in `physionet2012/physionet2012/`. Set A supplies the training data and normalization statistics. Set B is used for held-out AUROC. Each command trains five times, using one CUDA device when available and falling back to CPU. [PhysioNet/CinC Challenge 2012](https://physionet.org/content/challenge-2012/1.0.0/)

Both real-data benchmarks use loaders written for this repository. Raw datasets, processed caches, and checkpoints stay local. [Third-party notices and dataset terms](THIRD_PARTY_NOTICES.md)

### Results

I obtained the TGS-RNN results by training with the `TGSRNN` implementation after clearing the old caches. The full experiments were not rerun for this release.

| Task | Reported metric | CfC | TGS-RNN |
|---|---|---:|---|
| Dense XOR | Accuracy | 1 | 0.5 (base), 1 (rotation) |
| Event-based XOR | Accuracy | 0.995 | 0.54 (rotation), 1 (rotation + conv) |
| PhysioNet 2012 | AUROC | 0.8403 ± 0.0013 | 0.8422 ± 0.0012 |
| Person Activity | Test accuracy | 0.8444 ± 0.0084 | 0.8639 ± 0.0071 |
| Toy Periodic | Test MSE | 0.0229 | 0.0674 (kernel 2), 0.0194 (kernel 64) |

The technical report includes the full results, experimental protocols, and limitations. [Technical report](docs/technical-report.zh-TW.md#實驗紀錄)

## Verification

```sh
python TGSRNN.py
python 01XOR/train_xor_tgsrnn.py --smoke_test --device cpu --no-event_based
python 01XOR/train_xor_tgsrnn.py --smoke_test --device cuda
python toy_periodic_dataset/periodic_train_tgsrnn.py --smoke-test --device cuda
python toy_periodic_dataset/periodic_train_cfc.py --smoke-test --device cpu
```

The core self-test checks scan equivalence, causality, gradients and the learned initial state. The one-epoch commands exercise data generation, optimization and evaluation on small subsets. The verification environment is recorded in the [technical report](docs/technical-report.zh-TW.md#驗證環境).

## Repository layout

```text
TGSRNN.py                 Core model and self-test
01XOR/                    XOR trainers and TensorFlow CfC implementation
toy_periodic_dataset/     Generator, dataset helpers and two trainers
HAR/                      Person Activity loader and two trainers
physionet2012/            Download utility, Set A/B loader and two trainers
docs/                     Chinese technical report and architecture diagram
requirements.txt          PyTorch experiment dependencies
requirements-cfc-tensorflow.txt
requirements-har-physionet.txt
LICENSE                   MIT license for original contributions
THIRD_PARTY_NOTICES.md    Source history and third-party terms
licenses/                 Full upstream license texts
```

TGS-RNN is inspired by [Closed-form Continuous-time Neural Networks](https://doi.org/10.1038/s42256-022-00556-7).
