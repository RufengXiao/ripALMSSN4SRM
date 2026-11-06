# A Semismooth Newton Augmented Lagrangian Method for Sparse Spectral Risk Optimization

This repository contains the implementation and experiment drivers for the
paper. The codebase is organized as `ripALMSSN`.

## Initial Setup

The validated environment is Python 3.8, PyTorch 1.13.1+ROCm 5.2, NumPy
1.24.2, SciPy 1.10.1, scikit-learn 1.2.2, pandas 2.0.0, and g++ 9.4.
Install dependencies from requirements-release.txt in a compatible
environment.

The included PAVA and linear-algebra extensions were built for the recorded
PyTorch ABI and may not load under a different Python, PyTorch, ROCm, or C++
ABI. See src/util/ and backend/ before rebuilding extensions.

Real-data inputs are not redistributed. Their expected layout is described
in data/README.txt. Pass their parent directory as --data-root for Test2.
Synthetic data are generated and fingerprinted by the experiment drivers.

## Introduction

The main ALM and semismooth Newton implementation is DPALM_solver.py.
Adaptive sieving is implemented in AS_DPALM_solver.py and as_path_core.py.
Loss, spectral-risk, data-loading, and linear-system utilities are under src/.

The frozen experiment protocol is in protocols/. The checked isolated PAVA
backend is in backend/. Auxiliary experiment runners are kept under scripts/;
the repository root exposes only the three manuscript-facing Test scripts.

## How to Get the Results

Run the manuscript stages separately:

    python3 -B -u Test1_SynData.py --out /path/to/new/results/synthetic --threads 8
    python3 -B -u Test2_RealData.py --out /path/to/new/results/real --data-root /path/to/real-data --threads 8
    python3 -B -u Test3_AS_Warm.py --out /path/to/new/results/as --synthetic-reference /path/to/completed/results/synthetic --threads 8

Run the three scripts separately in the order shown when reproducing the full
study. Each stage writes per-task results and logs as tasks finish. Existing
result directories are not overwritten. Outputs are not included in this
source package; see results/README.md for their layout.

Test3 uses the same scaled_n10 training-data protocol as Test1 and checks a
training-array hash against the completed Synthetic reference. It preserves
the AS, Cold, and Warm strategies and the 40-point regularization path.
Resume a stopped AS queue with its reporting-only guard:

    python3 -B -u Test3_AS_Warm.py --resume --out /path/to/existing/results/as --synthetic-reference /path/to/completed/results/synthetic --threads 8

This guard does not alter ALM parameters, screening, initialization, stopping
rules, or the AS policy. Code q=.85 corresponds to a 15% upper-tail mass,
written as nu=.15 in the manuscript.

## Repository Structure

- Test1_SynData.py: Synthetic ALM/ADMM experiment.
- Test2_RealData.py: Real-data ALM/ADMM experiment.
- Test3_AS_Warm.py: Adaptive Sieving, Cold, and Warm paths.
- DPALM_solver.py and AS_DPALM_solver.py: solver implementations.
- scripts/: internal, versioned stage runners and diagnostic helpers.
- protocols/: frozen experiment protocol.
- backend/: checked isolated PAVA backend.
- src/: objectives and numerical utilities.
- tests/: focused regression tests.
- data/: input-data instructions; data files are external.
- results/: generated experiment outputs.
- fig/: exported paper figures.
- plot_fig/: figure-generation code.

The three Test scripts set the required package and scripts import paths before
starting their internal runner. Users should normally invoke the Test scripts,
not the files under scripts/ directly.

## Citation

If you use this code in your research, please cite:

    @misc{xiao2026semismoothnewtonaugmentedlagrangian,
      title        = {A Semismooth Newton Augmented Lagrangian Method for Sparse Spectral Risk Optimization},
      author       = {Rufeng Xiao and Rujun Jiang and Xudong Li and Defeng Sun},
      year         = {2026},
      eprint       = {2607.05991},
      archivePrefix = {arXiv},
      primaryClass = {math.OC},
      url          = {https://arxiv.org/abs/2607.05991}
    }

The same BibTeX entry is provided in CITATION.bib.
