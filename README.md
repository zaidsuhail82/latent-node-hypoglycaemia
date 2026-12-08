<p align="center">
  <img src="assets/banner.svg" alt="Latent Neural ODEs for Hypoglycaemia Prediction. Forecasts glucose up to an hour ahead and warns people with type 1 diabetes before it drops too low. MSc dissertation by Muhammad Zaid Suhail, supervised by Dr Enrico Grisan." width="100%">
</p>

<p align="center"><b>Built by <a href="https://www.linkedin.com/in/zaidsuhail">Muhammad Zaid Suhail</a></b>, supervised by Dr Enrico Grisan, London South Bank University</p>

<p align="center">
  <a href="https://colab.research.google.com/github/zaidsuhail82/latent-node-hypoglycaemia/blob/main/notebooks/Latent_NODE_v7_final.ipynb"><img alt="Open in Colab" src="https://img.shields.io/badge/Open%20in-Colab-12718F?style=flat-square&logo=googlecolab&logoColor=white"></a>
  <img alt="PyTorch and torchdiffeq" src="https://img.shields.io/badge/PyTorch-torchdiffeq-0A1F2E?style=flat-square&logo=pytorch&logoColor=white">
  <a href="LICENSE"><img alt="Code under the MIT licence" src="https://img.shields.io/badge/Code-MIT-9AAEB8?style=flat-square"></a>
</p>

<p align="center">
  <a href="#the-model">The model</a> &nbsp;·&nbsp;
  <a href="#results">Results</a> &nbsp;·&nbsp;
  <a href="#reproduce">Reproduce</a> &nbsp;·&nbsp;
  <a href="#limitations">Limitations</a> &nbsp;·&nbsp;
  <a href="#citation">Cite</a>
</p>

<br>

Hypoglycaemia, blood glucose below 70 mg/dL, is the most immediate danger for people living with type 1 diabetes. A continuous glucose monitor reports it as it happens but gives no warning beforehand. This project builds a forecaster that gives that warning 30 to 60 minutes ahead.

The model is a **latent neural ordinary differential equation**. Instead of matching patterns in past readings, it learns how fast glucose is changing and splits that rate into two parts: how the body evolves on its own, and how it responds to insulin and food. Every person is described by **eight numbers** that condition one shared model, so a single network serves a whole cohort while staying personal. It was tested against eight competing architectures on two independent real world cohorts, OhioT1DM (12 people) and AZT1D (25 people), with identical inputs and training for every model.

## Key findings

| | |
|---|---|
| **Most accurate on AZT1D** | 15.82 mg/dL at 30 minutes and 22.12 at 60, lowest of nine models and significantly better than all eight baselines at both horizons. |
| **Leading group on OhioT1DM** | Lowest error at 30 minutes (18.13), but on 12 people not significantly ahead of the GRU, Transformer, Neural ODE or ODE-RNN. |
| **Personalised from eight numbers** | Moved to 25 people it had never seen, adapting only the patient vector improved accuracy with every extra day of data. Fine tuning every weight left each baseline less accurate at 30 minutes than when it started. |
| **One shared model beats one per person** | At every data budget tested. The shared model on 7 days per person beats per person models trained on 15. |
| **Needs a third of the data** | Trained on 15 days per person it is more accurate at 60 minutes than an LSTM trained on the full record of about 40 days. |
| **A silent evaluation error, found** | Bidirectional encoders drift out of distribution when asked to forecast past their training horizon. Correcting it recovered 4.0 mg/dL at two hours. |

## The model

The past hour of readings is encoded into a latent state, which then evolves in continuous time under two forces: its own dynamics, and the insulin and carbohydrate that are known to be coming.

$$
\frac{d\mathbf{z}}{dt} = \underbrace{f\big(\mathbf{z}(t),\,\mathbf{z}_p\big)}_{\text{free evolution}} + \underbrace{g\big(\mathbf{z}(t),\,\mathbf{e}(t),\,\mathbf{z}_p\big)}_{\text{forced response}}
$$

The forecast is read out as a change from the last measurement, so it always starts exactly where the sensor is and cannot lag behind it, and a separate head gives the probability of hypoglycaemia.

$$
\hat{G}(t) = G(t_0) + r\big(\mathbf{z}(t)\big) - r\big(\mathbf{z}(t_0)\big), \qquad p_{\text{hypo}}(t) = \sigma\Big(h\big(\mathbf{z}(t)\big)\Big)
$$

```mermaid
flowchart LR
    X["Past hour<br/>glucose, insulin, carbs,<br/>insulin and carbs on board,<br/>time of day"] --> ENC["GRU encoder"]
    ENC --> Z0["latent state z(t₀)<br/>32 numbers"]
    U["Next hour<br/>insulin and carbs"] --> FE["BiGRU forcing<br/>encoder"]
    FE --> E["forcing e(t)"]
    P["Patient vector z_p<br/>8 numbers"] --> ODE
    Z0 --> ODE["Latent ODE<br/>integrated with RK4"]
    E --> ODE
    ODE --> G["Anchored forecast<br/>glucose for the next hour"]
    ODE --> H["Detection head<br/>hypoglycaemia alarm"]
    classDef core fill:#12718F,stroke:#12718F,color:#FFFFFF
    class ODE core
```

| Part | What it does |
|---|---|
| State encoder | A GRU reads 12 past steps of seven features (glucose, insulin, carbohydrate, insulin and carbohydrate on board, time of day as sine and cosine) and gives the initial 32 dimensional latent state. |
| Forcing encoder | A bidirectional GRU reads the insulin and carbohydrate over the next hour, with their on board values and the time of day, and produces the forcing signal $\mathbf{e}(t)$. |
| Patient vector | Eight learned numbers per person condition both the free and forced dynamics. |
| Solver | Fourth order Runge Kutta with a fixed five minute step. |
| Anchored readout | Predicts only the change from the last reading, which removes the lag common in glucose forecasters. |
| Detection head | Trained with focal loss so the rare hypoglycaemic samples are not drowned out; its threshold is chosen on validation data. |
| Loss | Mean squared error that weights hypoglycaemic targets more heavily, plus the focal term. |

## Results

### Forecast accuracy

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/benchmark-dark.png">
  <img alt="Forecast error at 30 minutes for nine models on AZT1D and OhioT1DM. The Latent NODE is lowest on both." src="assets/benchmark-light.png" width="100%">
</picture>

Root mean squared error in mg/dL, averaged over people. Bold is the best in each column.

| Model | AZT1D, 30 min | AZT1D, 60 min | OhioT1DM, 30 min | OhioT1DM, 60 min |
|---|---:|---:|---:|---:|
| **Latent NODE** | **15.82** | **22.12** | **18.13** | 29.48 |
| Transformer | 16.19 | 23.11 | 18.25 | 29.61 |
| BiLSTM | 16.66 | 23.67 | 18.90 | 30.32 |
| GRU | 17.07 | 23.15 | 18.23 | **29.44** |
| TCN | 17.14 | 23.11 | 18.89 | 29.89 |
| Neural ODE | 17.15 | 23.58 | 18.40 | 29.93 |
| ODE-RNN | 17.35 | 24.14 | 18.33 | 29.84 |
| LSTM | 17.37 | 23.66 | 19.12 | 30.35 |
| GRU-ODE | 17.67 | 24.69 | 18.36 | 29.88 |

On AZT1D the Latent NODE is significantly better than every baseline at both horizons (paired Wilcoxon signed rank test across people). On OhioT1DM at 30 minutes it is not significantly ahead of the GRU, Transformer, Neural ODE or ODE-RNN, and at 60 minutes the GRU is marginally lower. On AZT1D, 96.7 per cent of its 60 minute forecasts fall in the clinically safe zones A and B of the Clarke error grid, the highest of any model.

The alarm is less finished than the forecast, for every model. On OhioT1DM the Latent NODE has the best PR-AUC (0.57) and F1 (0.46) at 30 minutes; on AZT1D the Transformer is ahead (F1 0.31 against 0.29). At a recall of about 0.8 that still means many false alarms, so the forecast is closer to clinical use than the alarm is.

### Personalising to people the model has never seen

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/personalisation-dark.png">
  <img alt="Error on 25 unseen AZT1D people as more of their data is used. The Latent NODE improves every day; fine tuned baselines get worse first." src="assets/personalisation-light.png" width="100%">
</picture>

Every model was trained on OhioT1DM and moved to the 25 people of AZT1D, a different clinic with different sensors, pumps and therapy. The Latent NODE adapted only its eight number patient vector and improved with every extra day of data, from 21.36 to 20.21 mg/dL at 30 minutes and from 33.28 to 30.41 at 60. The baselines were fine tuned on exactly the same data, and at 30 minutes each ended the week less accurate than it had been with no adaptation at all, a direct demonstration of catastrophic forgetting in glucose forecasting.

### Pooling and data efficiency

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/pooling-dark.png">
  <img alt="A shared, conditioned model beats per person models at every data budget for both the Latent NODE and the LSTM." src="assets/pooling-light.png" width="100%">
</picture>

Much of this literature trains one model per person. A single shared model conditioned on the patient vector was better in every comparison tested, by 4.44 mg/dL at 60 minutes when only 7 days per person were available. The Latent NODE on 15 days per person (30.23 mg/dL) also beat an LSTM trained on the full record of about 40 days (30.35), which shortens the wait between a person starting continuous monitoring and having a usable predictor.

### Beyond the training horizon

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/horizon-dark.png">
  <img alt="Error up to two hours ahead. On AZT1D the Latent NODE is best at every horizon and degrades most slowly; on OhioT1DM all models stay close." src="assets/horizon-light.png" width="100%">
</picture>

Rolled forward under one rule for every model, the Latent NODE is best at every horizon up to two hours on AZT1D and degrades most slowly. On OhioT1DM all nine models stay within about 1 mg/dL of each other.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/encoding_window-dark.png">
  <img alt="Feeding the bidirectional encoder a longer window than in training raises error; holding it at its training length recovers 4.0 mg/dL at two hours." src="assets/encoding_window-light.png" width="100%">
</picture>

The most interesting finding began as a result that looked like a weakness. The first two hour test made the Latent NODE degrade faster than the recurrent baselines. The cause was in the evaluation, not the model: a bidirectional encoder's output at every step depends on the length of the window it is given, so a window longer than in training silently pushes it out of distribution. Encoding hour by hour at the training length fixed it and recovered 4.0 mg/dL at two hours. The same applies to any model that encodes known future inputs bidirectionally.

## What is in this repository

```
latent-node-hypoglycaemia/
├── notebooks/     Latent_NODE_v7_final.ipynb, all code with the outputs of the final run
├── results/       every result table behind the dissertation, stages S1 to S6
├── checkpoints/   trained weights, nine models on both cohorts (3 MB)
├── assets/        the figures on this page, light and dark
├── tools/         make_figures.py, which redraws them from results/
└── data/          how to get the two datasets (no data is included)
```

The notebook runs in six stages: S1 encoder pairs, S2 convergence, S3 the nine model benchmark, S4 forecasting past the training horizon, S5 shared against per person training, S6 personalisation to a new cohort.

## Reproduce

1. **Get the data.** Neither dataset is included. OhioT1DM is released under a data use agreement by Ohio University, and AZT1D is public; see [`data/`](data/README.md).
2. **Open the notebook in Colab** with the badge above and put the data in your Google Drive as `MyDrive/OhioT1DM` (the 24 XML files) and `MyDrive/AZT1DM` (the 25 CSV files).
3. **Skip retraining if you like.** Copy [`checkpoints/`](checkpoints/README.md) to `MyDrive/v7_results/ckpt`. With the configuration unchanged, the notebook loads these weights instead of training the benchmark from scratch, which took about 16 hours on a Colab GPU.
4. **Redraw the figures** from the result tables with `pip install numpy matplotlib` and `python tools/make_figures.py`.

## Limitations

- **Small cohorts.** Thirty seven adults in two cohorts, with no children, newly diagnosed people or periods of illness.
- **Known future inputs.** Insulin and carbohydrate over the next hour are assumed known. That holds for pump logged boluses and careful carbohydrate counting, not for unannounced meals.
- **Detection is not solved.** Every model raises too many false alarms to be deployed as an alarm.
- **Adaptation personalises the forecast, not the alarm**, because the adaptation objective leaves out the detection term.
- **One random seed**, and every evaluation is retrospective. No claim of clinical readiness is made.

## Citation

```bibtex
@mastersthesis{suhail2026latent,
  author = {Suhail, Muhammad Zaid},
  title  = {Latent Neural {ODE}s for Hypoglycaemia Prediction in Type 1 Diabetes
            from Real-World Continuous Glucose Monitoring Data},
  school = {London South Bank University},
  type   = {{MSc} dissertation},
  year   = {2026},
  url    = {https://github.com/zaidsuhail82/latent-node-hypoglycaemia}
}
```

## Acknowledgements

Supervised by Dr Enrico Grisan at London South Bank University, whose questions shaped this work at every stage and whose doubt about one result led to the encoding window finding. Thanks to the Ohio University group for the OhioT1DM dataset and to the authors of AZT1D for releasing a second real world cohort.

## Licence

The code in `notebooks/` and `tools/` is released under the [MIT licence](LICENSE). The dissertation, its text and figures are © 2026 Muhammad Zaid Suhail. The datasets are not included and remain under their own terms.

<br>

<p align="center"><sub>Muhammad Zaid Suhail &nbsp;·&nbsp; MSc Applied Artificial Intelligence &nbsp;·&nbsp; London South Bank University</sub></p>
