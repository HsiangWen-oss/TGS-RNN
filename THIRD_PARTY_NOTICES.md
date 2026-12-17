# Third-party notices

The original project contributions are licensed under the [MIT License](LICENSE). The upstream terms and attribution below apply to their corresponding code. The listed revisions were checked against public Git history and used for source comparison. The local snapshot has no Git metadata recording when each adaptation was first made.

## Upstream license texts

| Upstream and audited tree | License and attribution |
|---|---|
| [CfC by Ramin Hasani and contributors](https://github.com/raminmh/CfC/tree/3ebaa0307a280c5a9ee8261fdf733ad9bd5636ad) | [Apache License 2.0](licenses/Apache-2.0.txt) |
| [ODE-LSTM by Mathias Lechner and contributors](https://github.com/mlech26l/ode-lstms/tree/ad67a2a07fea2e97e47947d59f297e7eb1d2bd33) | [MIT](licenses/ODE-LSTM-MIT.txt), copyright 2020 mlech26l. The affected source also carries the original 2021 notice for the ODE-LSTM Authors. |
| [Latent ODE by Yulia Rubanova, Ricky Chen and contributors](https://github.com/YuliaRubanova/latent_ode/tree/c0682d4f52b806fb88d965755892eadd9783f936) | [MIT](licenses/Latent-ODE-MIT.txt), copyright 2019 Yulia Rubanova. The original author headers are retained. |

The full license text from each pinned tree is included under `licenses/`. The audited trees contain a `LICENSE` and have no separate upstream `NOTICE` file. Modified files carry an attribution and modification notice in their headers.

## Released code

| Local files | Compared upstream file and modifications |
|---|---|
| `01XOR/tf_cfc.py` | Keras cell and packed-input compatibility changes. [CfC tf_cfc.py](https://github.com/raminmh/CfC/blob/8b9524d0212015673d77557343cb01ec8ddf11fe/tf_cfc.py) |
| `01XOR/train_xor_cfc.py` | Baseline adapted for current Keras and a shared, mode-specific data cache. [CfC train_xor.py](https://github.com/raminmh/CfC/blob/55b15e002ca9dd45e723bdd8694f66c200ef4c8c/train_xor.py) |
| `XORData` in `01XOR/train_xor_tgsrnn.py` | XOR sampling via CfC, with cache validation and directory changes. Preserve both CfC and ODE-LSTM notices. [CfC dataset source](https://github.com/raminmh/CfC/blob/31060d6a9c2b6741806cf234737a9181cb8579f0/irregular_sampled_datasets.py), [ODE-LSTM dataset source](https://github.com/mlech26l/ode-lstms/blob/b39d95eebf7b5d97db6c067008f0562315dfa78b/irregular_sampled_datasets.py) |
| `toy_periodic_dataset/torch_cfc.py`, `HAR/torch_cfc.py`, `physionet2012/torch_cfc.py` | Match the CfC source, with Apache-2.0 terms. [CfC torch_cfc.py](https://github.com/raminmh/CfC/blob/7d0cc2fc315715915f60fb996d6272b0491c6881/torch_cfc.py) |
| `HAR/train_person_activity_cfc.py` and `HAR/train_person_activity_tgsrnn.py` | Adapt the CfC training setup for this experiment, including Lightning updates, device selection, and stable timestamp sorting. The TGS-RNN version uses its own model head. [CfC train_person_acitivity.py](https://github.com/raminmh/CfC/blob/3a025b6fd46a61493bd4d9ab19f518301f05ace1/train_person_acitivity.py) |
| `physionet2012/train_physio_cfc.py` and `physionet2012/train_physio_tgsrnn.py` | Adapt the CfC training setup for Lightning and Set A/Set B evaluation. The TGS-RNN version uses its own model adapter. [CfC train_physio.py](https://github.com/raminmh/CfC/blob/55b15e002ca9dd45e723bdd8694f66c200ef4c8c/train_physio.py) |
| `toy_periodic_dataset/generate_timeseries.py` | Latent ODE generator with headless plotting and import cleanup. [Latent ODE generator](https://github.com/YuliaRubanova/latent_ode/blob/870de16c4eeb83686c5e0fca9b313a9673002ac0/generate_timeseries.py) |
| `toy_periodic_dataset/lib/parse_datasets.py` and `toy_periodic_dataset/lib/utils.py` | Periodic data loader and utilities restored from the local historical experiment. They adapt the upstream dataset split, subsampling and checkpoint helpers. [Dataset parser](https://github.com/YuliaRubanova/latent_ode/blob/56715bba240250b1b95b088a787a50a1a7a37bbd/lib/parse_datasets.py), [utilities](https://github.com/YuliaRubanova/latent_ode/blob/6866e33f91567689640f63a8ac49dc6eaedb417d/lib/utils.py) |
| `toy_periodic_dataset/periodic_train_cfc.py` and `toy_periodic_dataset/periodic_train_tgsrnn.py` | Training setup adapted for the corresponding recurrent model and a reconstruction readout. [Latent ODE run_models.py](https://github.com/YuliaRubanova/latent_ode/blob/870de16c4eeb83686c5e0fca9b313a9673002ac0/run_models.py) |

## Locally retained code and assets

- The standalone `01XOR/irregular_sampled_datasets.py` retains the original ODE-LSTM notice. Its local changes replace deprecated NumPy boolean aliases. The release scripts share the XOR generator in the table above.
- The earlier Person Activity and PhysioNet loaders are traced to CfC and Latent ODE. The Latent ODE files also name `rtqichen/time-series-datasets`, whose terms could not be verified. These loaders and their local utility copies stay local. [CfC Person Activity](https://github.com/raminmh/CfC/blob/7d0cc2fc315715915f60fb996d6272b0491c6881/duv_person_activity.py), [CfC PhysioNet](https://github.com/raminmh/CfC/blob/55b15e002ca9dd45e723bdd8694f66c200ef4c8c/duv_physionet.py), [Latent ODE Person Activity](https://github.com/YuliaRubanova/latent_ode/blob/f59004fcd486013a4dfb3a61c5819a0fdcebb041/person_activity.py), [Latent ODE PhysioNet](https://github.com/YuliaRubanova/latent_ode/blob/d3fbe4d7cc11160af86ee45cada3ed43ce65a85b/physionet.py)
- Figure 1 of the [revised Chinese technical report](docs/TGS-RNN-Technical-Report-zh-TW.pdf) uses a public-domain zero-order-hold illustration. Petr.adamek provided the original, and Rbj adapted it to SVG. The unrevised PDF stays local. [Wikimedia Commons file and reuse terms](https://commons.wikimedia.org/wiki/File:Zeroorderhold.signal.svg)

## Dataset attribution

The released loaders in `HAR/person_activity_data.py` and `physionet2012/physionet_data.py` were written for this project from the official file formats and use the repository's MIT license. Raw data and processed caches are obtained or generated locally.

- The Person Activity experiment uses *Localization Data for Person Activity* by Vidulin, Luštrek, Kaluža, Piltaver, and Krivec (2010), distributed under CC BY 4.0. [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/196/localization+data+for+person+activity)
- The PhysioNet experiment and reported results use information from *Predicting Mortality of ICU Patients: The PhysioNet/Computing in Cardiology Challenge 2012*, made available under the Open Data Commons Attribution License v1.0. [Dataset](https://physionet.org/content/challenge-2012/1.0.0/) [Dataset license](https://physionet.org/content/challenge-2012/view-license/1.0.0/)
