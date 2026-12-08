# Trained weights

The final weights behind every benchmark result in the dissertation: nine models, each trained on both cohorts, 18 files and about 3 MB in all.

Files are named `<cohort>_<model>.pt`, with the cohort `OHIO` or `AZ` and the model one of `LatentNODE`, `NeuralODE`, `ODE-RNN`, `GRU-ODE`, `LSTM`, `BiLSTM`, `GRU`, `Transformer` and `TCN`. For example, `AZ_LatentNODE.pt` is the proposed model trained on AZT1D.

Each file is a dictionary with the model's `state` (a PyTorch state dict) and some `meta` information about the run.

## Using them

Copy this folder to `MyDrive/v7_results/ckpt` in your Google Drive and run the notebook. As long as the configuration is unchanged, the benchmark (S3) and the personalisation study (S6) load these weights instead of retraining. If any setting that changes a model's shape is edited, the notebook notices the mismatch and trains that model again.
