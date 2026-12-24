# DEESID
### Deep Time Series Clustering via Similarity-Based Self-Supervised Learning and Dynamic Confidence-Aware Clustering

This repository provides the implementation of **DEESID**, a deep time series clustering framework that integrates similarity-based self-supervised representation learning with dynamic confidence-aware clustering.

The framework is designed to address two limitations of conventional deep time series clustering: the inability of reconstruction-based representation learning to explicitly preserve temporal similarity relationships, and the adverse effect of unreliable cluster assignments on representation learning and cluster refinement.

## Overview

DEESID combines an attention-enhanced LSTM autoencoder with similarity-based self-supervision and confidence-aware deep clustering.

The framework incorporates the following components:

- **Temporal representation learning:** An attention-enhanced LSTM autoencoder learns compact representations of input time series while preserving their temporal structure.
- **Similarity-based self-supervision:** Complexity-Invariant Distance (CID) and Shape-Based Distance (SBD) provide complementary similarity information to guide representation learning.
- **Deep clustering:** A clustering layer jointly optimizes latent representations and cluster assignments.
- **Dynamic confidence-aware clustering:** A dynamic clustering objective adaptively regulates the contribution of individual samples to the clustering objective according to the reliability of their assignments, while retaining their contribution to reconstruction and similarity-based self-supervision.

The training procedure consists of three phases:

1. **Autoencoder pretraining:** Learning temporal representations through reconstruction.
2. **Latent-space initialization:** Initializing cluster centroids using the learned representations.
3. **Joint fine-tuning:** Optimizing the representation, reconstruction, similarity-based, and clustering objectives jointly.

For a detailed description of the methodology, experimental design, and findings, please refer to the accompanying research paper.

## Repository Structure

```text
DEESID/
├── experiments/
│   └── run_experiment.py
├── src/
│   └── deesid/
│       ├── data/
│       ├── distances/
│       ├── evaluation/
│       ├── losses/
│       ├── models/
│       └── training/
├── tests/
├── data/
│   └── raw/
├── requirements.txt
├── sbd-env.txt
├── setup_sbd_env.sh
├── smoke_run.py
├── eval_results.py
├── plot_results.py
├── run_tests.py
├── plot_curves.py
├── clustering_on_features.py
├── load_pretrained_ae.py
└── README.md
```

## Installation

The implementation uses Python and scientific computing and deep learning libraries. The SBD computation is executed in a separate Python environment to isolate its dependencies from the main DEESID environment.

### 1. Main environment

Clone the repository and create a virtual environment:

```bash
git clone <REPOSITORY_URL>
cd DEESID

python -m venv .venv
source .venv/bin/activate
```

On Windows, activate the environment using:

```bash
.venv\Scripts\activate
```

Install the main dependencies:

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 2. SBD environment

The SBD computation requires a separate environment based on **Python 3.9.6**.

Create and activate the environment:

```bash
python3.9 -m venv .sbd_env
source .sbd_env/bin/activate
```

Install the SBD-specific dependencies:

```bash
pip install --upgrade pip
pip install -r sbd-env.txt
```

Deactivate the environment when installation is complete:

```bash
deactivate
```

The SBD worker uses this isolated environment to compute Shape-Based Distance matrices.

**Note:** The SBD implementation depends on the relevant code from [MTSDistEval](https://github.com/TheDatumOrg/MTSDistEval). Clone the repository into the DEESID project root before running experiments that require SBD computation:

```bash
git clone https://github.com/TheDatumOrg/MTSDistEval.git
```

## Data

The data loader expects a CSV file in which:

- Each row represents one time series.
- Each column represents one consecutive time step.
- All entries are numeric.
- Each series contains the same number of observations.

The current end-to-end experiment configuration uses a univariate dataset with **44 time steps per series**.

By default, the experiment script expects the following file:

```text
data/raw/pharmacyWeekly2.csv
```

The dataset is not intended to be distributed through this repository. Please ensure that you have the appropriate authorization to access and use the data.

If using another dataset, update the corresponding dataset path and time-series configuration in `experiments/run_experiment.py`.

## Running an Experiment

The main experiment is configured through the parameters at the beginning of:

```text
experiments/run_experiment.py
```

The current configuration includes parameters such as:

```python
DATASET_NAME = "pharmacy"
DATASET_PATH = Path("data/raw/pharmacyWeekly2.csv")

SERIES_LEN = 44
LATENT_DIM = 10
N_CLUSTERS = 4

PRETRAIN_EPOCHS = 30
TRAIN_EPOCHS = 30
BATCH_SIZE = 128

RANDOM_STATE = 42
```

Modify these settings as needed for the dataset and clustering configuration.

After preparing the main and SBD environments, configuring the dataset, and ensuring that the required SBD implementation is available, run:

```bash
python experiments/run_experiment.py
```

The script performs the end-to-end workflow, including:

1. Loading and preprocessing the time-series data.
2. Loading or computing the required distance matrices.
3. Building and pretraining the autoencoder.
4. Initializing the deep clustering model.
5. Jointly fine-tuning the model.
6. Saving the learned representations, soft assignments, cluster labels, and cluster centroids.

## Outputs

Experiment outputs are stored under the corresponding dataset directory in `results/`.

The main experiment saves:

| File | Description |
|---|---|
| `features_final.npy` | Final latent representations |
| `q_final.npy` | Final soft cluster assignments |
| `p_final.npy` | Final target distributions |
| `cluster_assignments_final.npy` | Final cluster labels |
| `cluster_centers_final.npy` | Learned cluster centroids |

Distance matrices are cached under:

```text
cache/<dataset_name>/train/
```

Caching avoids recomputing distance matrices when the same dataset configuration is used in subsequent runs.

## Evaluation and Visualization

After completing an experiment, the evaluation script can be used to calculate internal clustering metrics based on the learned representations and precomputed distance matrices:

```bash
python eval_results.py
```

The visualization utilities are provided in:

```text
plot_results.py
plot_curves.py
```

These scripts are intended to support the analysis of learned representations and clustering results.

## Tests

The repository includes tests for the data loader, distance computations, model components, loss functions, initialization, and training workflow.

Run the test suite with:

```bash
python run_tests.py
```

Some tests may require the corresponding datasets, dependencies, or SBD environment to be available.

## Citation

If you use this implementation in your research, please cite the associated paper:

```bibtex
@article{abbasimehr_deesid,
  title  = {Deep Time Series Clustering via Similarity-Based Self-Supervised Learning and Dynamic Confidence-Aware Clustering: An Application to Behavioral Customer Segmentation},
  author = {Abbasimehr, Hossein and Abri, Alireza},
  note   = {Preprint}
}
```

## Acknowledgements

The SBD computation in this project uses the relevant implementation from [MTSDistEval](https://github.com/TheDatumOrg/MTSDistEval).

Please also refer to the original MTSDistEval work when using its implementation:

```bibtex
@inproceedings{dhondt2025structured,
  title     = {A Structured Study of Multivariate Time-Series Distance Measures},
  author    = {d’Hondt, Jens E. and Li, Haojun and Yang, Fan and Papapetrou, Odysseas and Paparrizos, John},
  booktitle = {Proceedings of the 2025 ACM SIGMOD International Conference on Management of Data},
  year      = {2025}
}
```

## License

A license has not yet been specified for this repository. Please check the repository for licensing information before using, modifying, or redistributing the code.