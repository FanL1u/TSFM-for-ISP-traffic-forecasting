# Time-Series Foundation Models for ISP Traffic Forecasting (NOMS2026)

This repo contains the preprocessing, evaluation, and plotting scripts used for the paper.

## Structure
- `data_preprocess/` preprocessing scripts (builds `processed_data/`)
- `evaluation/` evaluation + plotting

## Reproduction (high level)
1. **Preprocess** raw data into `processed_data/`:
   ```bash
   cd data_preprocess
   ./run_processor.sh
   ```
2. **Run evaluations** to produce results in `evaluation/results/<timestamp>/`:
   ```bash
   cd evaluation
   ./run_eval_batch.sh > run_eval_batch.log 2>&1
   ```
   `run_eval_batch.sh` processes time series in batches with memory-safe pauses. Alternatively, `run_eval.sh` processes all files at once (simpler but may run out of memory on large datasets). Both produce identical results.

3. **Generate figures** to `evaluation/visual_output/`:
   ```bash
   cd evaluation
   python visual.py
   ```

## Notes
- Configure experiments in `evaluation/experiments.csv` before running evaluations.
- `visual.py` reads experiment results via `evaluation/experiments/experiment_tracker.csv`.
- Raw datasets are not included. Place them under `dataset/` at the repo root.
- We used the CESNET-TimeSeries24 dataset: https://zenodo.org/records/13382427

## Dependencies
You will need a Python environment with at least:
- `torch`, `transformers`, `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `tsfm_public`

Pin exact versions as needed for reproducibility.
