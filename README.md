# ESOL Solubility Prediction with Graph Neural Networks

Predicting aqueous solubility (logS) of drug-like molecules from molecular structure using a Graph Convolutional Network, with MC Dropout uncertainty quantification. Benchmarked against a Random Forest + Morgan fingerprint baseline on the Delaney ESOL dataset.

## Why solubility matters

For a drug to work after oral administration it must dissolve in water and be absorbed into the bloodstream. Poor aqueous solubility is one of the most common reasons drug candidates fail. Predicting solubility computationally from molecular structure — before a compound is synthesized — saves significant experimental effort.

## Dataset

The Delaney ESOL dataset contains 1128 drug-like molecules with experimentally measured aqueous solubility (logS). It is the standard benchmark for molecular solubility prediction.

**Scaffold split** is used throughout. Molecules are grouped by their core ring scaffold, and the test set contains scaffolds not seen during training. This is much harder than random split and more predictive of real-world performance — in drug discovery you are always generalizing to structurally novel compounds, not interpolating within known chemical series.

## Methods

### GNN (Graph Convolutional Network)
Molecules are represented as graphs — atoms as nodes, bonds as edges. Each atom is described by a 75-dimensional feature vector (atomic number, aromaticity, charge, hydrogen count, etc.). A 3-layer GCN propagates information along bonds so each atom learns a representation reflecting its local chemical environment. Atom embeddings are averaged into a molecule-level vector (global mean pooling) and passed through linear layers to predict logS.

### Fingerprint baseline
Morgan (ECFP) fingerprints encode local chemical environments as fixed-length bit vectors. A Random Forest trained on these fingerprints is the standard baseline in this field — fast, interpretable, and surprisingly competitive.

### MC Dropout uncertainty quantification
Standard neural networks give point predictions with no confidence estimate. MC Dropout keeps dropout active at inference time and runs 30 stochastic forward passes. The variance across passes estimates epistemic uncertainty — how much the model is extrapolating versus interpolating. Molecules with high uncertainty would be prioritized for experimental measurement in an active learning workflow.

## Results

| Model | Test RMSE | Test R² |
|-------|-----------|---------|
| GNN (3-layer GCN, scaffold split) | 0.61 | 0.65 |
| Random Forest + ECFP (scaffold split) | 0.82 | 0.36 |

The GNN achieves ~25% lower RMSE and substantially higher R² than the fingerprint baseline. The gap is larger on scaffold split than it would be on random split — the GNN generalizes better to novel chemical scaffolds because it preserves graph structure rather than hashing it into fixed bit vectors. Two atoms three bonds apart in a ring are encoded differently from the same atoms in a chain; fingerprints lose this distinction.

![Results](esol_results.png)

The three plots show: (1) training curve, (2) predicted vs measured logS on the test set, (3) MC Dropout uncertainty estimates — error bars are 2 standard deviations across 30 stochastic forward passes.

## Key finding

The model is most uncertain on moderately insoluble compounds (logS -1.5 to -2.7). This region of chemical space is structurally diverse and underrepresented in training data, which is chemically sensible — uncertainty correlates with extrapolation.

## Limitations

- Small dataset (1128 molecules) — performance would likely improve with pretraining on larger databases like ZINC
- Single GNN architecture tested — attention-based models (GAT, Transformer) may perform better
- Uncertainty estimates are approximate — conformal prediction would give formal coverage guarantees
- logS measured under varied experimental conditions across the dataset — label noise is a known issue with ESOL

## Installation
```bash
conda create -n molml python=3.10
conda activate molml
conda install -c conda-forge rdkit
pip install torch torch-geometric deepchem scikit-learn matplotlib
export KMP_DUPLICATE_LIB_OK=TRUE  # required on Apple Silicon
```

## Usage
```bash
python3 esol_gnn.py      # train GNN and generate plots
python3 baseline.py      # run fingerprint baseline
```
