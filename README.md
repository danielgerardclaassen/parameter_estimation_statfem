# Parameter Estimation for Statistical Finite Elements

This repository contains the source code, simulation scripts, and analysis notebooks for the paper **"Parameter Estimation for Statistical Finite Elements"**.

## Project Structure

- **`src/`**: Contains the core simulation logic and predictive models.
- **`notebooks/`**: Jupyter notebooks used to process results and generate publication figures.
- **`data/`**: (Generated locally) Stores simulation outputs.
- **`results/`**: (Generated locally) Stores model predictions and metrics.

## Installation & Environments

This project requires **Anaconda** or Miniconda. There are two distinct environments required to replicate the full suite of experiments.

### 1. Main Environment
Used for the Heat Equation simulations, the KdV predictive model (UKF/EKF), and all analysis notebooks.

```bash
conda env create -f environment.yaml
conda activate stat-fem-main  # Or whatever your env name is in the yaml
```

### 2. Dedalus Environment
Used **specifically** to generate the Ground Truth data for the KdV equation. Dedalus is a spectral PDE solver with specific dependencies.

*   Please follow the official installation instructions here: [Dedalus Installation Guide](https://dedalus-project.readthedocs.io/en/latest/pages/installation.html).

---

## Running the Simulations

### Experiment 1: Heat Equation

*Environment required: **Main Environment***

#### 1. Generate Data (DGP)
Generates the synthetic data and observations used by the predictive models.

```bash
cd src/heat
python generate_heat_data.py
```
*Configuration options can be modified at the top of `generate_heat_data.py`. Output is saved to `data/heat`.*

#### 2. Run Predictive Models
This runs the statistical finite element estimation. Configuration is managed via `predictive_config.json`.

```bash
# Ensure you are in src/heat
python ukf_ekf.py  # (Replace with your chosen script name (ukf_ekf.py, smc_smc.py, benchmark_mcmc.py) if different)
```
*Results are saved to `results/heat`.*

#### 3. Analysis & Figures
Open `notebooks/analysis_heat.ipynb` to visualize the results.

---

### Experiment 2: KdV Equation

*Note: This experiment requires switching between environments.*

#### 1. Generate Data (DGP)
*Environment required: **Dedalus Environment***

```bash
conda activate dedalus
cd src/kdv
python generate_kdv_data_dedalus.py
```
*Configuration options can be modified at the top of `generate_kdv_data_dedalus.py`. Output is saved to `data/kdv`.*

#### 2. Run Predictive Model (UKF-EKF)
*Environment required: **Main Environment***

```bash
conda activate stat-fem-main
cd src/kdv
python ukf_ekf_kdv.py
```
*Configuration is managed via `kdv_predictive_config.json`. Results are saved to `results/kdv`.*

#### 3. Analysis & Figures
Open `notebooks/analysis_kdv.ipynb` to visualize the results.

## Citation

If you use this code, please cite my paper!