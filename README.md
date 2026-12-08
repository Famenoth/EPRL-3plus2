# Numerical Reproducibility Package for the Lorentzian EPRL 4-Simplex

## Overview

This repository contains numerical codes, computational data, and supporting materials associated with a study of real and complex critical points of the Lorentzian Engle–Pereira–Rovelli–Livine (EPRL) 4-simplex amplitude, focusing on an explicit symmetric (3+2) family of boundary data.

The repository is intended to support the verification and reproduction of the numerical results discussed in the associated research work.

**The full manuscript is not included in this repository.**

## Repository structure

- `code/` — Python scripts and numerical routines.
- `results/` — Numerical data, CSV tables, JSON reports, and execution logs.
- `exploratory_symmetry/` — Exploratory computational analyses related to symmetry.
- `paper/` — Supporting materials and figures, excluding the manuscript.

## Main computational components

The code directory includes routines for:

- Lorentzian frame reconstruction;
- EPRL stationarity checks;
- Hessian calculations and scans;
- Complex saddle continuation;
- Regge phase verification;
- Local degeneracy and fold analysis;
- Lyapunov–Schmidt-related numerical investigations;
- Parameter scans involving the Immirzi parameter.

## Numerical results

The `results/` directory contains computational outputs, including:

- Hessian scan data;
- Complex continuation results;
- Lorentzian frame reconstruction reports;
- Regge phase scan logs;
- Numerical branch-tracking data;
- Solver tolerance comparisons.

## Software requirements

The computational environment used for the package is documented in `run_manifest.json`.

Python dependencies are listed in `requirements.txt`.

## Reproducibility

The Python scripts and associated output files are provided to facilitate independent inspection and reproduction of the numerical calculations.

Please consult the individual scripts and accompanying documentation for their specific inputs, outputs, and execution requirements.

## Data and code availability

The source code and numerical data are publicly available in this repository.

A versioned archival record and DOI will be added through Zenodo.

## License

The license for reuse and redistribution will be specified in the repository's `LICENSE` file.
