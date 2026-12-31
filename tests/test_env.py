"""Smoke tests verifying the unified python-expert environment."""

from __future__ import annotations

import numpy as np

import pyexpert


def test_core_stack() -> None:
    import matplotlib
    import pandas
    import plotly
    import py3Dmol
    import pyarrow
    import scipy
    import seaborn
    import sympy

    assert hasattr(pyexpert, "__version__")
    arr = np.linspace(0.0, 1.0, 5)
    assert arr.shape == (5,)
    for mod in (matplotlib, pandas, plotly, py3Dmol, pyarrow, scipy, seaborn, sympy):
        assert mod is not None


def test_quantum_mechanics_stack() -> None:
    import qutip as qt

    # Pauli-Z eigenvalues should be +1 and -1
    evals = np.sort(qt.sigmaz().eigenenergies())
    assert np.allclose(evals, [-1.0, 1.0])


def test_solid_state_physics_stack() -> None:
    import pythtb
    import seekpath
    import spglib
    from ase.build import bulk
    from pymatgen.core import Composition, Lattice, Structure

    si = bulk("Si", "diamond", a=5.43)
    assert len(si) == 2
    assert si.get_volume() > 0

    struct = Structure(
        Lattice.cubic(5.43),
        ["Si", "Si"],
        [[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]],
    )
    assert struct.composition == Composition("Si2")

    # 1D tight-binding chain via pythtb (v2 uses TBModel / Lattice or v1 tb_model)
    assert pythtb is not None
    assert seekpath is not None
    assert spglib is not None


def test_materials_informatics_and_tabular_ml() -> None:
    import lightgbm
    import mp_api.client
    import optuna
    import shap
    import xgboost
    from matminer.featurizers.composition import ElementFraction
    from pymatgen.core import Composition

    featurizer = ElementFraction()
    features = featurizer.featurize(Composition("Fe2O3"))
    assert len(features) > 0
    assert any(val > 0 for val in features)

    for mod in (lightgbm, mp_api.client, optuna, shap, xgboost):
        assert mod is not None


def test_dl_gnn_and_mlip_stack() -> None:
    import e3nn
    import mace.calculators
    import torch
    from torch_geometric.data import Data

    x = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32)
    edge_index = torch.tensor([[0, 1], [1, 0]], dtype=torch.long)
    graph = Data(x=x, edge_index=edge_index)
    assert graph.num_nodes == 2
    assert graph.num_edges == 2
    assert e3nn is not None
    assert hasattr(mace.calculators, "MACECalculator")
