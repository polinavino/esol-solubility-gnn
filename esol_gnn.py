import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'  # Required on Apple Silicon to avoid OpenMP conflict

import torch
import torch.nn.functional as F
from torch.nn import Linear, BatchNorm1d, Dropout
from torch_geometric.nn import GCNConv, global_mean_pool
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

import deepchem as dc
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt

# Fix random seeds for reproducibility
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)


def dc_dataset_to_pyg(dataset):
    """
    Convert a DeepChem GraphConv dataset to a list of PyTorch Geometric Data objects.

    DeepChem represents molecules as its own graph objects. PyTorch Geometric (PyG)
    has its own graph format. This function bridges the two by extracting:
      - node_features: atom-level features (atomic number, charge, etc.)
      - edge_index: pairs of atom indices describing bonds (shape [2, num_bonds])
      - y: the target label (logS solubility)
    """
    data_list = []
    X = dataset.X       # array of DeepChem MolecularGraph objects
    y = dataset.y.flatten()  # solubility values (logS)
    for i in range(len(X)):
        graph = X[i]
        node_features = torch.tensor(graph.atom_features, dtype=torch.float)
        adj = graph.canon_adj_list
        src, dst = [], []
        for atom_idx, neighbors in enumerate(adj):
            for neighbor in neighbors:
                src.append(atom_idx)
                dst.append(neighbor)
        edge_index = torch.tensor([src, dst], dtype=torch.long)
        label = torch.tensor([y[i]], dtype=torch.float)
        data = Data(x=node_features, edge_index=edge_index, y=label)
        data_list.append(data)
    return data_list


class GNN(torch.nn.Module):
    """
    A 3-layer Graph Convolutional Network for molecular property prediction.

    Architecture:
      - 3 x GCNConv layers: each layer aggregates information from neighboring atoms.
        After each layer, BatchNorm stabilizes training and ReLU adds non-linearity.
      - global_mean_pool: collapses the per-atom representations into a single
        fixed-size vector representing the whole molecule (graph-level readout).
      - 2 x Linear layers: maps the molecule embedding to a scalar solubility prediction.
      - Dropout: randomly zeroes node features during training to prevent overfitting.
        We reuse dropout at inference time for MC Dropout uncertainty estimation.

    Why GCN for molecules?
      Molecules are naturally graphs — atoms are nodes, bonds are edges. GCNs
      propagate information along edges, so each atom learns a representation
      that reflects its local chemical environment. This is more expressive than
      fixed fingerprints which lose structural context.
    """
    def __init__(self, in_channels, hidden_channels=64, dropout=0.2):
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.bn1 = BatchNorm1d(hidden_channels)
        self.conv2 = GCNConv(hidden_channels, hidden_channels)
        self.bn2 = BatchNorm1d(hidden_channels)
        self.conv3 = GCNConv(hidden_channels, hidden_channels)
        self.bn3 = BatchNorm1d(hidden_channels)
        self.dropout = Dropout(dropout)
        self.lin1 = Linear(hidden_channels, 32)
        self.lin2 = Linear(32, 1)

    def forward(self, x, edge_index, batch):
        # Message passing: each atom aggregates features from its bonded neighbors
        x = F.relu(self.bn1(self.conv1(x, edge_index)))
        x = self.dropout(x)
        x = F.relu(self.bn2(self.conv2(x, edge_index)))
        x = self.dropout(x)
        x = F.relu(self.bn3(self.conv3(x, edge_index)))

        # Graph readout: average all atom embeddings into one molecule embedding
        # 'batch' is a tensor mapping each atom to its molecule index in the batch
        x = global_mean_pool(x, batch)

        # Predict solubility from molecule embedding
        x = F.relu(self.lin1(x))
        x = self.dropout(x)
        x = self.lin2(x)
        return x.squeeze(-1)


def train(model, loader, optimizer, criterion):
    """One epoch of training: forward pass, compute loss, backpropagate."""
    model.train()
    total_loss = 0
    for batch in loader:
        optimizer.zero_grad()
        out = model(batch.x, batch.edge_index, batch.batch)
        loss = criterion(out, batch.y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * batch.num_graphs
    return total_loss / len(loader.dataset)


def evaluate(model, loader):
    """Evaluate model on a dataset, returning RMSE, R², predictions, and targets."""
    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for batch in loader:
            out = model(batch.x, batch.edge_index, batch.batch)
            preds.extend(out.numpy())
            targets.extend(batch.y.numpy())
    preds = np.array(preds)
    targets = np.array(targets)
    rmse = np.sqrt(mean_squared_error(targets, preds))
    r2 = r2_score(targets, preds)
    return rmse, r2, preds, targets


def predict_with_uncertainty(model, loader, n_samples=30):
    """
    MC Dropout uncertainty estimation.

    Standard neural networks give a single point prediction with no sense of
    confidence. MC Dropout approximates a Bayesian neural network by keeping
    dropout active at inference time and running the forward pass multiple times.
    Each pass gives a slightly different prediction due to random dropout masks.
    The variance across passes estimates the model's epistemic uncertainty —
    how confident it is about each prediction.

    Molecules where the model is highly uncertain are candidates for experimental
    measurement, since the model has little training data nearby in chemical space.
    This is directly relevant to active learning workflows in drug discovery.

    Args:
        model: trained GNN (dropout kept active via model.train())
        loader: DataLoader for the molecules to predict
        n_samples: number of stochastic forward passes (30 is standard)

    Returns:
        mean_preds: mean prediction across passes
        std_preds: standard deviation (proxy for uncertainty)
    """
    model.train()  # keep dropout active during inference
    all_preds = []
    with torch.no_grad():
        for _ in range(n_samples):
            preds = []
            for batch in loader:
                out = model(batch.x, batch.edge_index, batch.batch)
                preds.extend(out.numpy())
            all_preds.append(preds)
    all_preds = np.array(all_preds)  # shape: [n_samples, n_molecules]
    mean_preds = all_preds.mean(axis=0)
    std_preds = all_preds.std(axis=0)
    return mean_preds, std_preds


# --- Data loading ---
# The ESOL (Delaney) dataset contains 1128 molecules with measured aqueous
# solubility (logS). We use scaffold split, which groups molecules by their
# core chemical scaffold, testing generalization to structurally novel molecules.
# This is much harder than random split and more predictive of real-world performance.
print("Loading ESOL dataset with scaffold split...")
tasks, datasets, transformers = dc.molnet.load_delaney(featurizer='GraphConv', splitter='scaffold')
train_dc, valid_dc, test_dc = datasets

print("Converting to PyG format...")
train_data = dc_dataset_to_pyg(train_dc)
valid_data = dc_dataset_to_pyg(valid_dc)
test_data  = dc_dataset_to_pyg(test_dc)

# DataLoader batches multiple molecules together for efficient GPU/CPU processing
train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
valid_loader = DataLoader(valid_data, batch_size=32)
test_loader  = DataLoader(test_data,  batch_size=32)

in_channels = train_data[0].x.shape[1]
print(f"Node feature dimension: {in_channels}")
print(f"Train: {len(train_data)}, Valid: {len(valid_data)}, Test: {len(test_data)}")

# --- Model, optimizer, scheduler ---
model = GNN(in_channels=in_channels, hidden_channels=64, dropout=0.2)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
# Reduce learning rate when validation RMSE plateaus
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5)
criterion = torch.nn.MSELoss()

# --- Training loop ---
print("\nTraining GNN...")
best_val_rmse = float('inf')
best_model_state = None
train_losses, val_rmses = [], []

for epoch in range(1, 151):
    train_loss = train(model, train_loader, optimizer, criterion)
    val_rmse, val_r2, _, _ = evaluate(model, valid_loader)
    scheduler.step(val_rmse)
    train_losses.append(train_loss)
    val_rmses.append(val_rmse)

    # Save the best model based on validation RMSE
    if val_rmse < best_val_rmse:
        best_val_rmse = val_rmse
        best_model_state = {k: v.clone() for k, v in model.state_dict().items()}

    if epoch % 10 == 0:
        print(f"Epoch {epoch:3d} | Train Loss: {train_loss:.4f} | Val RMSE: {val_rmse:.4f} | Val R2: {val_r2:.4f}")

# Restore best checkpoint before final evaluation
model.load_state_dict(best_model_state)
test_rmse, test_r2, test_preds, test_targets = evaluate(model, test_loader)
print(f"\nTest RMSE: {test_rmse:.4f} | Test R2: {test_r2:.4f}")

# --- Uncertainty estimation ---
print("\nRunning MC Dropout uncertainty estimation...")
mean_preds, std_preds = predict_with_uncertainty(model, test_loader, n_samples=30)

# --- Plots ---
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

# Plot 1: training curve
axes[0].plot(train_losses, label='Train Loss')
axes[0].plot(val_rmses, label='Val RMSE')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Loss / RMSE')
axes[0].set_title('Training Curve')
axes[0].legend()

# Plot 2: predicted vs measured (the standard evaluation plot in this field)
axes[1].scatter(test_targets, test_preds, alpha=0.6, edgecolors='k', linewidths=0.3)
min_val = min(test_targets.min(), test_preds.min()) - 0.5
max_val = max(test_targets.max(), test_preds.max()) + 0.5
axes[1].plot([min_val, max_val], [min_val, max_val], 'r--')
axes[1].set_xlabel('Measured logS')
axes[1].set_ylabel('Predicted logS')
axes[1].set_title(f'GNN Predictions\nRMSE={test_rmse:.3f}, R²={test_r2:.3f}')

# Plot 3: uncertainty plot — error bars show 2 standard deviations from MC Dropout
sorted_idx = np.argsort(std_preds)
axes[2].errorbar(
    test_targets[sorted_idx],
    mean_preds[sorted_idx],
    yerr=2*std_preds[sorted_idx],
    fmt='o', alpha=0.5, markersize=3, elinewidth=0.5
)
axes[2].plot([min_val, max_val], [min_val, max_val], 'r--')
axes[2].set_xlabel('Measured logS')
axes[2].set_ylabel('Predicted logS')
axes[2].set_title('MC Dropout Uncertainty\n(error bars = 2 std)')

plt.tight_layout()
plt.savefig('esol_results.png', dpi=150, bbox_inches='tight')
print("Saved esol_results.png")

# Print the molecules the model is least confident about
# In a drug discovery context these would be prioritized for experimental measurement
most_uncertain = np.argsort(std_preds)[-5:]
print("\nTop 5 most uncertain predictions:")
print(f"{'True logS':>10} {'Pred logS':>10} {'Std Dev':>10}")
for i in most_uncertain:
    print(f"{test_targets[i]:>10.3f} {mean_preds[i]:>10.3f} {std_preds[i]:>10.3f}")

torch.save(best_model_state, 'esol_gnn_best.pt')
print("\nModel saved to esol_gnn_best.pt")
