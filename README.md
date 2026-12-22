[Leia em Português Brasileiro](LEIAME.md)

# Application of Convolutional Neural Networks for Remaining Useful Life Estimation of Ball Bearings

Official source-code repository developed for the Undergraduate Thesis in **Bachelor of Science in Mechanical Engineering** at the **Federal Institute of Education, Science and Technology of São Paulo (IFSP – São Paulo Campus)**.

- **Author:** Eduardo Kanadani Bergamo
- **Advisor:** Prof. Dr. Pedro Fernando Poveda
- **Co-Advisor:** Prof. Dr. Mauro Machado de Oliveira
- **Year:** 2026

---

## 1. Overview

This project implements and evaluates a hybrid deep learning architecture (**1D CNN-LSTM**) with late fusion of process variables to estimate the Remaining Useful Life (RUL) of ball bearings subjected to time-varying Operating Conditions (OC).

The pipeline operates directly on time-domain vibration acceleration time series (bypassing handcrafted spectral feature extraction), integrates mechanical process variables measured on the test rig after the recurrent layer, and adopts Leave-One-Run-Out (LORO) cross-validation with strict statistical isolation between training and validation partitions.

---

## 2. Experimental Dataset

The experiments use the public run-to-failure degradation dataset provided by **Aimiyekagbon (2024)** (Paderborn University, Germany), available on [Zenodo](https://doi.org/10.5281/zenodo.10868257).

- **Tested component:** **61806-2RS** deep groove ball bearing (mounted without pre-seeded faults).
- **Operating regimes:** random variation of rotational speed (1,500 rpm to 3,600 rpm), static preload, and a superimposed dynamic load following either a 2 Hz sinusoidal profile (`B01` to `B06`) or band-limited Gaussian white noise up to 200 Hz (`B07` to `B17`).
- **Data acquisition:** synchronous 1.6 s recordings acquired at approximately 12 s intervals; native vibration sampling rates of **128 kHz** (`B01` to `B09`) and **64 kHz** (`B10` to `B17`).
- **Sensors used for modeling:**
  - Two horizontal piezoelectric accelerometers, PCB Piezotronics 603C01 (`accHorizRear_A` and `accHorizFrontal_C`, nominal sensitivity of 100 mV/g).
  - Three measured process variables (actual readings rather than setpoints): mean rotational speed (`meanAbs_speed / rpm`), mean static preload (`meanAbs_statLoad / N`), and peak dynamic load (`peak_dynLoad / N`).
  - Thermal measurements from Pt100 resistance temperature detectors (`T1`, `T2`, and ambient temperature) are retained exclusively in the exploratory data analysis (EDA) dataset and excluded from the neural network input vector, in alignment with Scenario 3 of Javanmardi et al. (2024).
- **Modeling subset (14 runs, 9,082 post-transition cycles):**
  - **Included (documented failure criterion):** 10 runs terminated by the 6 g to 10 g vibration threshold (`B02`, `B04`, `B06`, `B09`, `B10`, `B11`, `B12`, `B13`, `B14`, and `B17`) and 4 runs terminated by the 110 °C thermal threshold (`B03`, `B07`, `B08`, and `B15`).
  - **Excluded:** `B01` (no predefined stopping criterion), `B05` (manually halted prior to automatic tripping), and `B16` (no stopping criterion recorded in the official documentation).

---

## 3. Preprocessing Pipeline (`src/preprocessing.py`)

The `preprocessing.py` module performs digital signal conditioning and branches the workflow according to the analytical purpose:

1. **Temporal synchronization:** reads metadata files (`*_operatingConditions.csv` and `*_meanTemperatures.csv`) using Pandas with `merge_asof(direction='backward')` and performs numerical sorting of `.mat` files (`MXXXX`).
2. **Post-transition slicing and RUL target definition:** filters cycles starting from the transition time indices (`TRANSITION_TIMES`) reported in Table 3 of Javanmardi et al. (2024), defining the normalized post-transition RUL in $[0, 1]$ (serialized as `y_pct`) and the auxiliary physical RUL in seconds (`y_s`).
3. **DSP conditioning:** voltage-to-acceleration conversion (`10.0 g/V`), digital downsampling using an anti-aliasing FIR low-pass filter (`scipy.signal.decimate(..., ftype='fir')`), and DC offset removal (`scipy.signal.detrend(..., type='constant')`).
4. **Output routes:**
   - **EDA route (`preprocess_to_parquet_eda`):** cascaded decimation to **4 kHz** (factors of 8×4 for 128 kHz and 8×2 for 64 kHz) and out-of-core consolidation via Polars (`scan_parquet` / `sink_parquet`) into `eda_BXX_4kHz.parquet`.
   - **CNN-LSTM route (`preprocess_to_npz`):** standardization to a uniform **32 kHz** sampling rate (decimation factor $q=4$ for 128 kHz and $q=2$ for 64 kHz), partitioning into non-overlapping windows of **4,096 samples (128 ms)**, and grouping via `sliding_window_view` into sequences of **10 consecutive windows (1.28 s)**. Data are exported as decoupled chunks in `tensor_chunk_XXXXX.npz` containing `X_vib` `(N_seq, 10, 2, 4096)`, `X_op` `(N_seq, 3)`, `y_pct`, `y_s` (`float32`), `file_idx` (`int32`), and `op_feature_names`.
5. **Statistical isolation (`calcular_estatisticas_treino`):** incremental 64-bit floating-point computation of the mean and standard deviation of the three process variables exclusively over the 13 training runs of each LORO fold, saved to `metadata_normalization.json` (`schema_version = 2`).

---

## 4. Model Architecture (`src/model.py`)

The `BearingTensorDataset` class performs on-demand lazy loading of `.npz` files with per-worker caching. At runtime, acceleration channels undergo local mean subtraction and are scaled by a fixed factor of `10.0 g` (preserving degradation amplitude progression), while the three process variables undergo global Z-score standardization with $\epsilon = 10^{-8}$.

The `FusionDegradationModel` neural network combines a 1D convolutional feature extractor, an LSTM recurrent layer, and late fusion of the operational variables:

| Block | Layer / Operation | Parameters | Output Shape |
| :--- | :--- | :--- | :--- |
| **Inputs** | `X_vib`, `X_op` | — | `(B, 10, 2, 4096)`, `(B, 3)` |
| **Pre-CNN** | `Reshape` | Batch and sequence flattening | `(B * 10, 2, 4096)` |
| **1D CNN Extractor** | `Conv1d + BatchNorm1d + ReLU` | `in=2, out=32, kernel=3, padding=1` | `(B * 10, 32, 4096)` |
| **1D CNN Extractor** | `MaxPool1d` | `kernel=2, stride=2` | `(B * 10, 32, 2048)` |
| **1D CNN Extractor** | `Conv1d + BatchNorm1d + ReLU` | `in=32, out=64, kernel=3, padding=1` | `(B * 10, 64, 2048)` |
| **1D CNN Extractor** | `AdaptiveAvgPool1d + Squeeze(-1)` | `output_size=1` | `(B * 10, 64)` |
| **Pre-LSTM** | `Reshape` | Temporal sequence restoration | `(B, 10, 64)` |
| **Recurrent** | `LSTM` + final time-step slicing ($h_{10}$) | `input_size=64, hidden_size=64, num_layers=1` | `(B, 64)` |
| **Late Fusion** | `torch.cat` | Concatenation of $h_{10}$ and $x_{\mathrm{op,norm}}$ | `(B, 67)` |
| **Regressor** | `Linear + ReLU + Dropout` | `67 -> 64`, `p=0.3` | `(B, 64)` |
| **Output** | `Linear + Squeeze(-1)` | `64 -> 1` (continuous output in $\mathbb{R}$) | `(B,)` |

At 32 kHz, the convolutional extractor has an effective receptive field of 8 samples (0.25 ms), capturing the energy and morphology of local high-frequency impulses aggregated over each 128 ms window, whereas the LSTM layer models intra-cycle temporal dynamics across 1.28 s.

---

## 5. Training and LORO Cross-Validation (`src/train.py`)

The Leave-One-Run-Out (LORO) cross-validation protocol isolates 1 bearing for validation and trains on the remaining 13 runs in each fold, reinitializing network weights and recomputing normalization statistics at every iteration.

**Consolidated configuration (`TrainConfig`):**
- **Loss function:** `nn.L1Loss` (MAE computed on normalized RUL in $[0, 1]$)
- **Optimizer:** `Adam` (`lr=1e-3`, `weight_decay=1e-4`)
- **Stabilization:** global L2-norm gradient clipping (`max_grad_norm=1.0`) and `ReduceLROnPlateau` (`factor=0.5`, `patience=4`, `min_lr=1e-5`)
- **Training setup:** `batch_size=64`, up to `50` epochs, early stopping with `patience=15`, `num_workers=4`, `pin_memory=True`, and `seed=1`

At the end of each fold, the weights achieving the lowest validation loss (`best_model.pt`) are restored for chronological inference (`shuffle=False`), generating both sequence-level predictions and cycle-aggregated predictions via arithmetic mean per measurement cycle (`validation_predictions_by_cycle.csv`) scaled to percentage values $[0, 100]\%$.

---

## 6. Results Summary (LORO Validation, `seed = 1`)

The table below summarizes the cycle-level Mean Absolute Error ($\mathrm{MAE}_{\mathrm{cycle},k}$, in percentage points, pp) achieved by the CNN-LSTM architecture across the 14 runs compared against the **Scenario 3** reference baselines from Javanmardi et al. (2024) for Gradient Boosting (GB) and Random Forest (RF), evaluated over the same subset of runs:

| Metric / Subset | CNN-LSTM (this work) | GB – Scenario 3 (Javanmardi et al., 2024) | RF – Scenario 3 (Javanmardi et al., 2024) |
| :--- | :---: | :---: | :---: |
| **Overall mean (14 runs)** | **21.70 pp** | 22.64 pp | 22.86 pp |
| **Mean excluding outlier B04 (13 runs)** | **19.26 pp** | 23.23 pp | 23.54 pp |
| **Median (14 runs)** | 19.83 pp | 22.96 pp | 22.88 pp |
| **Standard deviation (14 / 13 runs)** | 10.45 / 5.31 pp | — | — |
| **Runs outperforming baseline (lower MAE)** | — | 9 out of 14 | 11 out of 14 |

> **Methodological note on comparability:** direct comparison against Javanmardi et al. (2024) accounts for four protocol differences: (i) training on 13 runs per fold instead of 16 (due to the exclusion of `B01`, `B05`, and `B16`); (ii) simultaneous use of horizontal accelerometers A and C rather than channel A alone; (iii) adoption of the transition time indices from Table 3 of the reference study as fixed preprocessing cutoffs; and (iv) evaluation of the CNN-LSTM using a single random seed (`seed = 1`), whereas GB and RF results represent averages over 10 random seeds.

---

## 7. Repository Structure

```text
deep-learning-for-bearing-prognostics/
├── notebooks/                  # Exploratory data analysis (EDA) and plotting notebooks
├── src/
│   ├── preprocessing.py        # Synchronization, DSP (4 kHz EDA / 32 kHz CNN-LSTM), and training statistics
│   ├── model.py                # BearingTensorDataset (lazy-load) and FusionDegradationModel (CNN-LSTM)
│   └── train.py                # LORO cross-validation orchestration, training, and cycle-level evaluation
├── project_setup.py            # Local directory structure initialization
├── requirements.txt            # Python environment dependencies
├── LICENSE                     # MIT License
└── README.md                   # Project documentation
```

*(The `data/` and `results/` directories are not tracked by Git due to the storage volume of raw vibration signals and intermediate tensors. Each LORO fold saves its artifacts under `results/bearings_<list>/seed_<seed>/val_BXX/`, including `train_config.json`, `metadata_normalization.json`, `best_model.pt`, `training_history.csv`, `validation_predictions.csv`, and `validation_predictions_by_cycle.csv`, along with the consolidated summaries `loro_summary_seed_<seed>.csv` and `loro_summary_multiseed.csv`.)*

---

## 8. Runtime Environment and Usage

### Reference Hardware and Software

* **Operating system and hardware:** Windows 11, AMD Ryzen 5 3500X, 16 GB RAM, NVIDIA GeForce GTX 1060 (6 GB VRAM, NVIDIA driver 582.66).
* **Core stack:** Python `3.14.3`, PyTorch `2.11.0` (CUDA `12.6`, cuDNN `9.10.2`), SciPy `1.17.1`, NumPy `2.4.2`, Pandas `3.0.2`, Polars `1.40.0`, PyArrow `24.0.0`, tqdm `4.67.3`, Matplotlib `3.10.8`, and Seaborn `0.13.2`.

### Installation and Execution

1. Clone the repository and install the dependencies:

```bash
git clone [https://github.com/bergamo-eduardo/deep-learning-for-bearing-prognostics.git](https://github.com/bergamo-eduardo/deep-learning-for-bearing-prognostics.git)
cd deep-learning-for-bearing-prognostics
pip install -r requirements.txt
```

2. Initialize the local directory structure and download the Aimiyekagbon (2024) dataset into the configured raw data directory:

```bash
python project_setup.py
```

3. Run preprocessing via `src/preprocessing.py` to generate the 32 kHz tensor chunks (or the 4 kHz tabular EDA dataset).
4. Run full LORO cross-validation or evaluate specific runs:

```bash
# Full LORO cross-validation across all 14 runs (default seed = 1)
python src/train.py --val ALL --seeds 1

# Isolated execution for a subset of runs
python src/train.py --val B08,B10 --seeds 1
```

---

## 9. Key References

* **AIMIYEKAGBON, O. K.** *Run-to-failure data set of ball bearings subjected to time-varying load and speed conditions*. Zenodo, 2024. DOI: [10.5281/zenodo.10868257](https://doi.org/10.5281/zenodo.10868257).
* **JAVANMARDI, A. et al.** Remaining Useful Lifetime Estimation of Bearings Operating under Time-Varying Conditions. *Proceedings of the PHM Society European Conference*, vol. 8, no. 1, 4101, 2024. DOI: [10.36001/phme.2024.v8i1.4101](https://doi.org/10.36001/phme.2024.v8i1.4101).

---

## License

This project is distributed under the **MIT** License. See the [LICENSE](LICENSE) file for further details.