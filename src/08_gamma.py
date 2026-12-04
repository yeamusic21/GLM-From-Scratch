"""
08_gamma.py

Gamma GLM for insurance claim severity.

Target:
    Average claim severity = TotalClaimAmount / ClaimNb

Distribution:
    Gamma

Link:
    Log

Model:
    log(mu) = intercept + X @ beta

Weights:
    ClaimNb

Unlike the Poisson model, we do not need an exposure offset here.
We are modeling the average cost of a claim, not the number of claims.

The Gamma model only accepts strictly positive target values, so
policies without claims are excluded.
"""

from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# 1. Load Data
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed"

train = pd.read_csv(DATA_DIR / "train.csv")
validation = pd.read_csv(DATA_DIR / "validation.csv")
test = pd.read_csv(DATA_DIR / "test.csv")

print("Data loaded successfully.")


# ============================================================
# 2. Define Features and Target
# ============================================================

TARGET = "TotalClaimAmount"
WEIGHT = "ClaimNb"

# Use the already one-hot encoded features from data preparation.
EXCLUDE = [
    "IDpol",
    "ClaimNb",
    "Exposure",
    "TotalClaimAmount",
]

FEATURES = [
    col for col in train.columns
    if col not in EXCLUDE
]


# ============================================================
# 3. Calculate Average Claim Severity
# ============================================================

def prepare_severity(df):

    df = df.copy()

    df = df[
        (df[WEIGHT] > 0) &
        (df[TARGET] > 0)
    ].copy()

    df["Severity"] = df[TARGET] / df[WEIGHT]

    return df


train = prepare_severity(train)
validation = prepare_severity(validation)
test = prepare_severity(test)

print("\nObservations after removing zero-claim policies:")
print(f"Train:      {len(train):,}")
print(f"Validation: {len(validation):,}")
print(f"Test:       {len(test):,}")


# ============================================================
# 3b. Cap Large Claims
# ============================================================

# Claim severity is extremely heavy-tailed: a handful of very
# large claims (up to several million) sit next to a median of
# about $1,200. The Gamma gradient term (1 - y / mu) is unbounded
# in y, so a single large claim can dominate the coefficient of
# whichever rating cell it lands in, and the model overfits.
#
# Standard actuarial practice is to cap severity at a high
# percentile, fit the GLM on the capped values, and spread the
# excess above the cap across all policies with a flat loading
# factor.
#
# The cap is calculated on the training set only, so that the
# validation and test sets do not leak into the model.

CAP_QUANTILE = 0.99

SEVERITY_CAP = np.quantile(train["Severity"], CAP_QUANTILE)

for df in (train, validation, test):
    df["SeverityUncapped"] = df["Severity"]
    df["Severity"] = np.minimum(df["Severity"], SEVERITY_CAP)

# Ratio of uncapped to capped claim cost in the training data.
# Multiply capped predictions by this to get uncapped severity.
LARGE_LOSS_LOADING = (
    np.sum(train["SeverityUncapped"] * train[WEIGHT])
    / np.sum(train["Severity"] * train[WEIGHT])
)

print(f"\nSeverity cap ({CAP_QUANTILE:.0%} quantile): ${SEVERITY_CAP:,.2f}")
print(f"Large loss loading factor:   {LARGE_LOSS_LOADING:.4f}")


# ============================================================
# 4. Prepare Design Matrix
# ============================================================

# Features are already one-hot encoded.
# No additional encoding is necessary.

X_train = train[FEATURES].to_numpy(dtype=float)
X_validation = validation[FEATURES].to_numpy(dtype=float)
X_test = test[FEATURES].to_numpy(dtype=float)

# Add intercept.
X_train = np.column_stack([np.ones(len(X_train)), X_train])
X_validation = np.column_stack([np.ones(len(X_validation)), X_validation])
X_test = np.column_stack([np.ones(len(X_test)), X_test])

# Target and frequency weights.
y_train = train["Severity"].to_numpy(dtype=float)
y_validation = validation["Severity"].to_numpy(dtype=float)
y_test = test["Severity"].to_numpy(dtype=float)

w_train = train[WEIGHT].to_numpy(dtype=float)
w_validation = validation[WEIGHT].to_numpy(dtype=float)
w_test = test[WEIGHT].to_numpy(dtype=float)

print("\nDesign matrix:")
print(f"Training observations: {X_train.shape[0]:,}")
print(f"Number of parameters:  {X_train.shape[1]:,}")



# ============================================================
# 5. Gamma GLM and Log Link
# ============================================================

# The Gamma GLM uses a log link:
#
#   eta = intercept + X @ beta
#
#   mu = exp(eta)
#
# The exponential function guarantees positive predictions.
#
# Unlike the Poisson model, the Gamma model does not have
# a natural zero-valued response.


def predict(X, beta):

    eta = X @ beta

    # Protect against numerical overflow.
    eta = np.clip(eta, -30, 30)

    return np.exp(eta)


# ============================================================
# 6. Gamma Negative Log-Likelihood
# ============================================================

# Ignoring constants that do not depend on the coefficients,
# the Gamma negative log-likelihood is proportional to:
#
#   L = sum(w * (log(mu) + y / mu))
#
# where:
#
#   y  = observed severity
#   mu = predicted severity
#   w  = claim frequency weight
#
# Dividing by the sum of weights gives us the weighted
# average objective function.


def gamma_loss(y, mu, weights):

    loss = np.log(mu) + (y / mu)

    return np.sum(weights * loss) / np.sum(weights)


# ============================================================
# 7. Gamma Gradient
# ============================================================

# With a log link:
#
#   mu = exp(X @ beta)
#
# The derivative of the negative log-likelihood with
# respect to the linear predictor is:
#
#   dL / d(eta) = 1 - (y / mu)
#
# Applying the chain rule:
#
#   gradient = X.T @ (w * (1 - y / mu))
#
# We divide by the sum of weights to match the
# normalized loss function.


def gamma_gradient(X, y, mu, weights):

    error = 1 - (y / mu)

    gradient = X.T @ (weights * error)

    return gradient / np.sum(weights)


# ============================================================
# 8. Initialize Parameters
# ============================================================

# Initialize the intercept using the weighted average severity.
#
# This gives the model a reasonable starting point before
# it begins learning individual rating relativities.

weighted_mean_severity = np.average(
    y_train,
    weights=w_train
)

beta = np.zeros(X_train.shape[1])

beta[0] = np.log(weighted_mean_severity)

print("\nInitial parameters:")
print(f"Weighted mean severity: ${weighted_mean_severity:,.2f}")
print(f"Initial intercept:      {beta[0]:.6f}")


# ============================================================
# 9. Optimize Using Adam
# ============================================================

# Adam maintains moving averages of:
#
#   m = first moment (gradient)
#   v = second moment (squared gradient)
#
# These are used to adapt the learning rate for each parameter.
#
# All parameter updates are implemented explicitly using NumPy.

LEARNING_RATE = 0.01
EPOCHS = 10000

BETA1 = 0.9
BETA2 = 0.999
EPSILON = 1e-8

# L2 penalty strength, tuned on the validation set.
# Values near 1e-6 have no visible effect; 0.01 gave the
# lowest validation deviance.
L2 = 0.01

m = np.zeros_like(beta)
v = np.zeros_like(beta)

best_beta = beta.copy()
best_validation_deviance = np.inf

patience = 1000
epochs_without_improvement = 0

print("\nStarting Gamma GLM optimization...")

for epoch in range(1, EPOCHS + 1):

    # Forward pass.
    mu_train = predict(X_train, beta)

    # Calculate gradient.
    gradient = gamma_gradient(
        X_train,
        y_train,
        mu_train,
        w_train
    )

    # Small L2 penalty to discourage excessively large
    # coefficients. Do not penalize the intercept.
    gradient[1:] += L2 * beta[1:]

    # Update moving averages.
    m = BETA1 * m + (1 - BETA1) * gradient
    v = BETA2 * v + (1 - BETA2) * (gradient ** 2)

    # Bias correction.
    m_hat = m / (1 - BETA1 ** epoch)
    v_hat = v / (1 - BETA2 ** epoch)

    # Update parameters.
    beta -= LEARNING_RATE * (
        m_hat / (np.sqrt(v_hat) + EPSILON)
    )

    # Evaluate validation deviance.
    mu_validation = predict(X_validation, beta)

    validation_deviance = 2 * np.sum(
        w_validation * (
            (y_validation / mu_validation)
            - 1
            - np.log(y_validation / mu_validation)
        )
    )

    validation_deviance /= np.sum(w_validation)

    # Save the best model.
    if validation_deviance < best_validation_deviance:

        best_validation_deviance = validation_deviance
        best_beta = beta.copy()
        epochs_without_improvement = 0

    else:

        epochs_without_improvement += 1

    # Print progress.
    if epoch == 1 or epoch % 500 == 0:

        print(
            f"Epoch: {epoch:5d} | "
            f"Loss: {gamma_loss(y_train, mu_train, w_train):.6f} | "
            f"Gradient Norm: {np.linalg.norm(gradient):.8f} | "
            f"Max Gradient: {np.max(np.abs(gradient)):.8f} | "
            f"Validation Deviance: {validation_deviance:.6f}"
        )

    # Early stopping.
    if epochs_without_improvement >= patience:

        print(f"\nEarly stopping at epoch {epoch:,}.")
        break


# Restore the best parameters.
beta = best_beta

print("\nOptimization complete.")
print(f"Best validation deviance: {best_validation_deviance:.6f}")


# ============================================================
# 10. Gamma Deviance
# ============================================================

# The Gamma deviance is:
#
#   D = 2 * sum(
#       w * (
#           y / mu - 1 - log(y / mu)
#       )
#   )
#
# This measures the discrepancy between observed and
# predicted severity.
#
# A perfect prediction produces zero deviance.
#
# The logarithmic term ensures that positive and negative
# prediction errors are not simply allowed to cancel out.


def gamma_deviance(y, mu, weights):

    ratio = y / mu

    deviance = 2 * np.sum(
        weights * (
            ratio - 1 - np.log(ratio)
        )
    )

    return deviance


def evaluate_model(name, X, y, y_uncapped, weights, beta):

    mu = predict(X, beta)

    deviance = gamma_deviance(
        y,
        mu,
        weights
    )

    # Normalize by the total number of claims.
    normalized_deviance = deviance / np.sum(weights)

    weighted_mae = np.average(
        np.abs(y - mu),
        weights=weights
    )

    weighted_rmse = np.sqrt(
        np.average(
            (y - mu) ** 2,
            weights=weights
        )
    )

    print(f"\n{name}")
    print("-" * 40)
    print(f"Gamma Deviance:           {deviance:,.4f}")
    print(f"Deviance per claim:       {normalized_deviance:.6f}")
    print(f"Weighted MAE:             ${weighted_mae:,.2f}")
    print(f"Weighted RMSE:            ${weighted_rmse:,.2f}")
    print(f"Predicted severity:       ${np.average(mu, weights=weights):,.2f}")
    print(f"Observed severity:        ${np.average(y, weights=weights):,.2f}")

    # Uncapped view: apply the flat large loss loading.
    mu_loaded = mu * LARGE_LOSS_LOADING
    print(f"Predicted (uncapped):     ${np.average(mu_loaded, weights=weights):,.2f}")
    print(f"Observed (uncapped):      ${np.average(y_uncapped, weights=weights):,.2f}")


# ============================================================
# 11. Evaluate Train, Validation, and Test
# ============================================================

evaluate_model(
    "TRAIN",
    X_train,
    y_train,
    train["SeverityUncapped"].to_numpy(dtype=float),
    w_train,
    beta
)

evaluate_model(
    "VALIDATION",
    X_validation,
    y_validation,
    validation["SeverityUncapped"].to_numpy(dtype=float),
    w_validation,
    beta
)

evaluate_model(
    "TEST",
    X_test,
    y_test,
    test["SeverityUncapped"].to_numpy(dtype=float),
    w_test,
    beta
)


# ============================================================
# 12. Display Model Coefficients
# ============================================================

# Under the log link:
#
#   mu = exp(intercept + X @ beta)
#
# Exponentiating a coefficient gives its multiplicative
# effect on expected claim severity, relative to its
# reference category.


# FEATURES are already one-hot encoded, so they map one-to-one
# onto the columns of the design matrix (after the intercept).
feature_names = ["Intercept"] + FEATURES

coefficients = pd.DataFrame({
    "Feature": feature_names,
    "Coefficient": beta,
    "Relativity": np.exp(beta)
})

coefficients = coefficients.sort_values(
    "Relativity",
    ascending=False
)

print("\nModel Coefficients:")
print(coefficients.to_string(index=False))

print("\nGamma GLM complete.")

# ============================================================
# Baseline: Intercept-Only Gamma Model
# ============================================================

baseline_mu = np.full(
    len(y_validation),
    weighted_mean_severity
)

baseline_deviance = gamma_deviance(
    y_validation,
    baseline_mu,
    w_validation
) / np.sum(w_validation)

print("\nIntercept-Only Baseline (capped severity)")
print("-" * 40)
print(f"Intercept-only validation deviance: {baseline_deviance:.6f}")
print(f"GLM validation deviance:            {best_validation_deviance:.6f}")
print(f"Improvement:                        {baseline_deviance - best_validation_deviance:.6f}")
