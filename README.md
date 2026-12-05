# When Fault Types Are Missing: Federated Learning for PV Fault Detection

Code for the experiments in the paper (anonymous version for review). Runs in Google Colab on one GPU (NVIDIA L4 or A100).

## Data
PVF-10, 112 x 112 version (official split: 5,025 training / 554 test images), from the dataset authors' public release.
Put it on Google Drive and set the data path in Cell 1 of the notebook.

## Files
| File | What it does |
|---|---|
| `PV_FL_Benchmark.ipynb` | Main notebook, Cells 1-10: setup, data, partitions S0-S4, the five FL methods (FedAvg, FedProx, SCAFFOLD, FedNova, FedLC), automated tests, main runs, tables |
| `cell_08b_09b_extra_runs.py` | Centralized training baseline and SCAFFOLD learning-rate runs |
| `cell_08c_09c_extra_runs.py` | SCAFFOLD and FedLC ablation runs |
| `cell_10_export_results.py` | Exports all results to tables |
| `cell_11_backbones.py` | Backbone sensitivity check |
| `cells_12_17_new_experiments.py` | Random five-class assignments, SCAFFOLD vs FedAvg at learning rate 0.01, centralized per-epoch evaluation, duplicate-image check, result tables, class figure |
| `cell_18_self_check.py` | Automated checks of the Cell 12-17 results |
| `test_benchmark.py` | Unit tests of partitions and aggregation |

## Settings
ResNet-50 (ImageNet weights), SGD (momentum 0.9), batch 32, learning rate 0.03, 8 sites,
100 rounds x 2 local epochs, seeds 1-3, partition seed 42. Scores are the mean of the last 10 rounds.

## How to run
Run Cells 1-5 of the notebook first (setup, data, partitions, methods, tests); then any experiment cell.
Each cell saves results as JSON and skips runs that are already finished.
