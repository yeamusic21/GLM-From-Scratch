# Insurance GLMs from Scratch

## About

A project dedicated to building Generalized Linear Models (GLMs) from scratch using NumPy, with a focus on understanding the underlying mathematics and mechanics of statistical modeling.

Rather than relying on high-level machine learning frameworks, this project implements the core components of GLMs directly. This provides full visibility into the model training process, including loss calculations, gradients, parameter updates, and model evaluation.

The initial focus is on insurance frequency and severity modeling using the [freMTPL2 dataset](https://www.kaggle.com/datasets/floser/french-motor-claims-datasets-fremtpl2freq).

### Learning Objectives

- Understand the mathematical foundations of Generalized Linear Models.
- Implement model training and gradient descent from scratch.
- Understand how link functions, offsets, weights, and exposure interact.
- Evaluate models using deviance and dispersion statistics.
- Explore overdispersion and its implications for insurance modeling.
- Develop an understanding of Poisson, Gamma, and Tweedie distributions.

### Scope and Expectations

This repo is about learning the math and showing that the from-scratch implementations work. It is not about building the most predictive model, so data preparation and feature engineering are kept deliberately simple: basic binning, one-hot encoding, and a random train/validation/test split.

As a result, validation and test scores are modest. Each model only does a little better than an intercept-only baseline:

| Model | Script | Result on validation |
|---|---|---|
| Poisson frequency | `02_01_poisson_full_py` | Explains about 3.6% of the null deviance |
| Gamma severity | `08_gamma.py` | Deviance per claim of 0.985, vs 0.996 for intercept-only |

That is typical for insurance data. Claim counts are mostly random noise, and claim size depends very little on the rating factors available here.

A model counts as "working" when it:

- Converges, with the gradient going to roughly zero.
- Reproduces the observed weighted average on the training data, which a log-link GLM with an intercept should do at its optimum.
- Beats the intercept-only baseline on validation data.
- Produces sensible relativities.

Better results would need richer features, tuned binning, interaction terms, and more careful handling of large claims. All of these are outside the scope of this project.

## Environment

### Python Version

Built using Python 3.12.3.

### Create Environment (Ubuntu)

```bash
python3 -m venv .venv
```

### Activate Environment

```bash
source .venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```