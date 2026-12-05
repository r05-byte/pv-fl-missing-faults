# Federated Learning for Photovoltaic Fault Classification under Missing Class Distributions

Code for the experiments in the paper (anonymous version for review).

## 1. Installation
The code runs in Google Colab on one GPU (NVIDIA A100 or L4); no local installation is needed.
1. Open `PV_FL_Benchmark.ipynb` in Google Colab.
2. Runtime -> Change runtime type -> GPU (A100 or L4).
3. The Colab image already provides PyTorch, torchvision, NumPy, pandas, scikit-learn, matplotlib and Pillow.
   Cell 1 prints the PyTorch version and checks that a GPU is available.

## 2. Dataset preparation
1. Download the PVF-10 dataset (112 x 112 version) from the dataset authors' public release.
2. Upload the .zip file (or the unzipped folder) to your Google Drive.
3. In Cell 2, either leave `DATA_PATH = ''` (the notebook searches Drive automatically) or paste the path of the .zip or folder.
   Cell 3 unzips the data and checks that the 10 expected class folders and the official split
   (5,025 training / 554 test images) are present.

## 3. Partition configurations
Cell 4 holds out 10% of each training class for validation (4,523 images remain) and builds the partitions
over 8 sites with fixed seed 42, so every algorithm and seed sees the same site data:
- S0: IID, equal random split.
- S1: Dirichlet label skew, alpha = 0.5.
- S2: Dirichlet label skew, alpha = 0.1.
- S3: each site holds 5 fixed classes (healthy panel, overheated cell and substring short circuit each at a single site).
- S4: size-matched control, the same site sizes as S3 with all 10 classes in pool proportions.
- Random 1-3 (in `cells_12_17_new_experiments.py`): random five-class assignments with seeds 1001-1003.
The partitions are plotted and saved by Cell 4.

## 4. Reproducing the results
Run the cells in order; every run saves a JSON file to the results folder on Drive and is skipped if it already exists.
1. Cells 1-6: GPU check, data path, data loading, partitions, the five FL methods (FedAvg, FedProx, SCAFFOLD, FedNova, FedLC) and automated tests.
2. Cell 7 (optional): timing estimate.
3. Cell 8: hyperparameter tuning on the validation set (learning rate, FedProx mu, FedLC tau; 30 rounds, seed 1).
4. Cell 9: main runs. Set `STAGE = 1`, `2`, `3`, `4` in turn (seeds 1, 2, 3; 100 rounds x 2 local epochs; centralized and site-alone baselines).
5. Cell 10: result tables (macro-F1, accuracy, per-class recall, estimated per-site accuracy).
6. `cell_08b_09b_extra_runs.py`, `cell_08c_09c_extra_runs.py`: centralized baseline, SCAFFOLD learning-rate runs and FedLC ablations
   (paste into a new cell after Cells 1-6).
7. `cell_10_export_results.py`: exports all results.
8. `cells_12_17_new_experiments.py`: random five-class assignments, SCAFFOLD vs FedAvg at learning rate 0.01,
   centralized per-epoch evaluation, duplicate-image check, tables and class figure.
9. `cell_18_self_check.py`: automated checks of the results of step 8.
10. `test_benchmark.py`: unit tests of the partitions and aggregation.

## 5. Settings
ResNet-50 (ImageNet weights), SGD (momentum 0.9, weight decay 1e-5), batch size 32, learning rate 0.03,
8 sites, 100 rounds x 2 local epochs, seeds 1-3. Scores are the mean of the last 10 rounds.
