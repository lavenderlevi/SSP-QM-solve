# Python-expert

Unified `uv` workspace for practicing **Quantum Mechanics**, **Solid State Physics**, **Computational Materials Science**, and **ML/AI**.

## Quickstart (`uv`)

```bash
uv sync                                        # Sync full environment (.venv/)
uv sync --no-group dl --no-group mlip          # Lightweight sync (skip PyTorch/MACE)
uv add --group qm <package>                    # Add a package to a specific subject group
uv run pytest                                  # Run environment & unit tests
uv run ruff check .                            # Lint .py and .ipynb files
uv run pyrefly check                           # Static type check
uv run python -m ipykernel install --user --name python-expert --display-name "Python (python-expert)"
```

## Dependency Groups

- **Core**: `numpy`, `scipy`, `sympy`, `pandas`, `pyarrow`, `matplotlib`, `seaborn`, `plotly`, `py3Dmol`, `ipykernel`
- **`qm`** (Quantum Mechanics): `qutip`
- **`ssp`** (Solid State Physics): `ase`, `pymatgen`, `spglib`, `pythtb`, `seekpath`
- **`ml`** (Materials Informatics & Tabular ML): `scikit-learn`, `xgboost`, `lightgbm`, `optuna`, `shap`, `mp-api`, `matminer`
- **`dl`** (Deep Learning & GNN): `torch` (CPU index), `torch-geometric`
- **`mlip`** (ML Interatomic Potentials): `mace-torch` (includes `e3nn`, `matscipy`)
- **`dev`**: `pytest`, `ruff`, `pyrefly`

## Directory Structure

- `01-quantum-mechanics/` — Quantum Mechanics notebooks & scripts
- `02-solid-state-physics/` — Solid State Physics notebooks & scripts
- `03-computational-matsci/` — Computational Materials Science notebooks & scripts
- `04-ml-ai/` — Machine Learning & AI notebooks & scripts
- `src/pyexpert/` — Shared reusable helper modules importable from any folder (`import pyexpert`)
- `data/raw/` & `data/processed/` — Git-ignored datasets
- `tests/` — `pytest` verification & unit tests
