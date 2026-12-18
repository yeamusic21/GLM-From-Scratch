"""
09_tweedie.py

Build a Tweedie GLM from scratch using NumPy.

The Tweedie distribution with a variance power between 1 and 2
represents a compound Poisson-Gamma distribution.

This makes it particularly useful for insurance pricing because
it models aggregate losses:

    Claim Frequency x Claim Severity

Unlike a Gamma model, Tweedie can accommodate zero losses.

Unlike a Poisson model, Tweedie models the dollar amount of losses.

We model pure premium:

    Pure Premium = TotalClaimAmount / Exposure

Exposure is used as the observation weight.

The model uses:

    - Log link
    - Tweedie variance power p = 1.5
    - Batch gradient descent
    - Analytical gradients
    - Tweedie unit deviance for model evaluation

No PyTorch or GLM libraries are used.
"""

from pathlib import Path

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

TRAIN_FILE = Path("data/processed/train.csv")
VALIDATION_FILE = Path("data/processed/validation.csv")

TARGET = "TotalClaimAmount"
EXPOSURE = "Exposure"

# Tweedie variance power.
#
# p must be between 1 and 2 for the compound Poisson-Gamma model.
#
# p = 1.0: Poisson
# p = 1.5: Compound Poisson-Gamma
# p = 2.0: Gamma
#
# For now, we will hold p constant at 1.5.
POWER = 1.5

LEARNING_RATE = 0.01
EPOCHS = 1000

# Large loss cap.
#
# Policy-level claim amounts are extremely heavy-tailed (median
# around $1,200, maximum over $4 million). The Tweedie gradient is
# linear in the claim amount, so a handful of very large losses can
# dominate the fit. As in 08_gamma.py, we cap each policy's total
# claim amount at a high percentile of the positive training losses
# and spread the excess back with a flat loading factor.
#
# The cap is calculated on the training set only.
CAP_QUANTILE = 0.99

# Prevent extremely large or small predictions.
ETA_MIN = -20
ETA_MAX = 20


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_data():

    train = pd.read_csv(TRAIN_FILE)
    validation = pd.read_csv(VALIDATION_FILE)

    return train, validation


# ---------------------------------------------------------------------------
# Feature preparation
# ---------------------------------------------------------------------------

def prepare_features(train, validation):

    """
    Separate the target, exposure, and independent variables.

    Target:
        TotalClaimAmount / Exposure

    Exposure:
        Used as the observation weight.

    Independent variables:
        All remaining numeric columns.

    We retain observations with zero claims.

    This is important because Tweedie can model zero losses.
    """

    # Cap large losses using the training data only.
    loss_train = train[TARGET].to_numpy(dtype=float)
    loss_validation = validation[TARGET].to_numpy(dtype=float)

    loss_cap = np.quantile(
        loss_train[loss_train > 0],
        CAP_QUANTILE,
    )

    capped_loss_train = np.minimum(loss_train, loss_cap)
    capped_loss_validation = np.minimum(loss_validation, loss_cap)

    # Multiply capped predictions by this to get uncapped losses.
    large_loss_loading = (
        loss_train.sum() / capped_loss_train.sum()
    )

    # Calculate pure premium on the capped losses.
    y_train = (
        capped_loss_train
        / train[EXPOSURE].to_numpy(dtype=float)
    )

    y_validation = (
        capped_loss_validation
        / validation[EXPOSURE].to_numpy(dtype=float)
    )

    # Exposure weights.
    exposure_train = train[EXPOSURE].to_numpy(dtype=float)

    exposure_validation = validation[EXPOSURE].to_numpy(dtype=float)

    # Independent variables.
    #
    # IDpol is a row identifier (values in the millions), not a
    # rating factor. Leaving it in makes the gradient explode.
    excluded_columns = [
        "IDpol",
        TARGET,
        EXPOSURE,
        "ClaimNb",
    ]

    feature_columns = [
        column
        for column in train.columns
        if column not in excluded_columns
    ]

    X_train = train[feature_columns].to_numpy(dtype=float)

    X_validation = validation[feature_columns].to_numpy(dtype=float)

    # Add an intercept column.
    X_train = np.column_stack([
        np.ones(len(X_train)),
        X_train,
    ])

    X_validation = np.column_stack([
        np.ones(len(X_validation)),
        X_validation,
    ])

    return (
        X_train,
        X_validation,
        y_train,
        y_validation,
        exposure_train,
        exposure_validation,
        feature_columns,
        loss_cap,
        large_loss_loading,
    )


# ---------------------------------------------------------------------------
# Tweedie mean function
# ---------------------------------------------------------------------------

def predict_mean(X, beta):

    """
    Calculate expected pure premium using a log link.

        eta = X @ beta

        mu = exp(eta)

    The log link guarantees positive predictions.

    mu represents expected pure premium, not total claim amount.
    """

    eta = X @ beta

    eta = np.clip(
        eta,
        ETA_MIN,
        ETA_MAX,
    )

    mu = np.exp(eta)

    return mu


# ---------------------------------------------------------------------------
# Tweedie unit deviance
# ---------------------------------------------------------------------------

def tweedie_deviance(y, mu, power):

    """
    Calculate Tweedie unit deviance.

    General formula for 1 < p < 2:

        D = 2 * sum(
            y^(2-p) / ((1-p)(2-p))
            - y * mu^(1-p) / (1-p)
            + mu^(2-p) / (2-p)
        )

    The unit deviance measures how far our predictions are
    from the observed values.

    Important:

        - y can equal zero.
        - mu must be strictly positive.
        - Deviance is always nonnegative.

    This function returns the individual observation deviances.
    """

    term_1 = (
        np.power(y, 2 - power)
        / ((1 - power) * (2 - power))
    )

    term_2 = (
        -y * np.power(mu, 1 - power)
        / (1 - power)
    )

    term_3 = (
        np.power(mu, 2 - power)
        / (2 - power)
    )

    deviance = 2 * (
        term_1 + term_2 + term_3
    )

    return deviance


# ---------------------------------------------------------------------------
# Weighted Tweedie deviance
# ---------------------------------------------------------------------------

def weighted_deviance(y, mu, exposure, power):

    """
    Calculate exposure-weighted Tweedie deviance.

    Because our target is pure premium, exposure acts as the
    observation weight.

        Weighted Deviance = sum(exposure * unit_deviance)

    We divide by total exposure to obtain an average deviance.

    This allows us to compare model performance across datasets.
    """

    individual_deviance = tweedie_deviance(
        y,
        mu,
        power,
    )

    total_deviance = np.sum(
        exposure * individual_deviance
    )

    return total_deviance / np.sum(exposure)


# ---------------------------------------------------------------------------
# Gradient calculation
# ---------------------------------------------------------------------------

def calculate_gradient(X, y, mu, exposure, power):

    """
    Calculate the analytical gradient of the Tweedie deviance.

    Starting with the Tweedie unit deviance:

        dD/dmu = 2 * (mu - y) / mu^p

    With the log link:

        mu = exp(eta)

        dmu/deta = mu

    By the chain rule:

        dD/deta = 2 * (mu - y) * mu^(1-p)

    Since:

        eta = X @ beta

    We get:

        Gradient = X.T @ [2 * exposure * (mu-y) * mu^(1-p)]

    We divide by total exposure and remove the constant 2.

    Removing the constant does not change the direction of
    the gradient. It only changes its magnitude, which can
    be accounted for through the learning rate.
    """

    errors = (
        exposure
        * (mu - y)
        * np.power(mu, 1 - power)
    )

    gradient = X.T @ errors

    gradient /= np.sum(exposure)

    return gradient


# ---------------------------------------------------------------------------
# Model training
# ---------------------------------------------------------------------------

def fit_tweedie(X, y, exposure, power):

    """
    Fit Tweedie regression using batch gradient descent.

    We initialize the intercept using the exposure-weighted
    average pure premium.

    All other coefficients start at zero.

    Each epoch:

        1. Calculate predictions.
        2. Calculate Tweedie deviance.
        3. Calculate the analytical gradient.
        4. Update beta coefficients.
    """

    # Initialize coefficients.
    beta = np.zeros(X.shape[1])

    # Initialize intercept using the weighted average pure premium.
    weighted_mean = np.average(
        y,
        weights=exposure,
    )

    beta[0] = np.log(weighted_mean)

    print("\nStarting Tweedie model training...")
    print(f"Variance Power: {power}")
    print(f"Learning Rate:  {LEARNING_RATE}")
    print(f"Epochs:         {EPOCHS}")

    for epoch in range(EPOCHS):

        # -------------------------------------------------------
        # 1. Calculate predictions
        # -------------------------------------------------------

        mu = predict_mean(
            X,
            beta,
        )

        # -------------------------------------------------------
        # 2. Calculate deviance
        # -------------------------------------------------------

        deviance = weighted_deviance(
            y,
            mu,
            exposure,
            power,
        )

        # -------------------------------------------------------
        # 3. Calculate gradient
        # -------------------------------------------------------

        gradient = calculate_gradient(
            X,
            y,
            mu,
            exposure,
            power,
        )

        # -------------------------------------------------------
        # 4. Update coefficients
        # -------------------------------------------------------

        beta -= LEARNING_RATE * gradient

        # Print progress.
        if epoch % 100 == 0:

            print(
                f"Epoch {epoch:4d} | "
                f"Deviance: {deviance:.6f}"
            )

    print("\nTraining complete.")

    return beta


# ---------------------------------------------------------------------------
# Intercept-only baseline
# ---------------------------------------------------------------------------

def calculate_baseline(y_train, exposure_train, y, exposure, power):

    """
    Calculate the intercept-only Tweedie model.

    This model predicts the same pure premium for every policy.

    The baseline provides a reference point for determining
    whether our independent variables actually improve
    predictive performance.

    The constant prediction is estimated on the training data and
    scored on the validation data, exactly like the full model.
    """

    weighted_mean = np.average(
        y_train,
        weights=exposure_train,
    )

    mu = np.full(
        len(y),
        weighted_mean,
    )

    deviance = weighted_deviance(
        y,
        mu,
        exposure,
        power,
    )

    return weighted_mean, deviance


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():

    print("Loading data...")

    train, validation = load_data()

    print("Data loaded successfully.")

    # Prepare modeling data.
    (
        X_train,
        X_validation,
        y_train,
        y_validation,
        exposure_train,
        exposure_validation,
        feature_columns,
        loss_cap,
        large_loss_loading,
    ) = prepare_features(
        train,
        validation,
    )

    print("\nDataset Summary")
    print("----------------------------------------")

    print(f"Training observations:   {len(y_train):,}")
    print(f"Validation observations: {len(y_validation):,}")
    print(f"Number of features:      {len(feature_columns):,}")

    print(
        f"Zero-loss training policies: "
        f"{np.sum(y_train == 0):,}"
    )

    print(f"Large loss cap ({CAP_QUANTILE:.0%} quantile): {loss_cap:,.2f}")
    print(f"Large loss loading factor:    {large_loss_loading:.4f}")

    # -----------------------------------------------------------
    # Baseline
    # -----------------------------------------------------------

    baseline_mean, baseline_deviance = calculate_baseline(
        y_train,
        exposure_train,
        y_validation,
        exposure_validation,
        POWER,
    )

    print("\nIntercept-Only Baseline (capped losses)")
    print("----------------------------------------")

    print(f"Average Pure Premium: {baseline_mean:.6f}")

    print(f"Validation Deviance:  {baseline_deviance:.6f}")

    # -----------------------------------------------------------
    # Train model
    # -----------------------------------------------------------

    beta = fit_tweedie(
        X_train,
        y_train,
        exposure_train,
        POWER,
    )

    # -----------------------------------------------------------
    # Evaluate model
    # -----------------------------------------------------------

    validation_predictions = predict_mean(
        X_validation,
        beta,
    )

    validation_deviance = weighted_deviance(
        y_validation,
        validation_predictions,
        exposure_validation,
        POWER,
    )

    print("\nTweedie Model Results")
    print("----------------------------------------")

    print(f"Variance Power:      {POWER}")
    print(f"Validation Deviance: {validation_deviance:.6f}")

    improvement = (
        1 - validation_deviance / baseline_deviance
    ) * 100

    print(f"Improvement:         {improvement:.2f}%")

    # Balance check: predicted vs observed capped losses.
    predicted_loss = np.sum(validation_predictions * exposure_validation)
    observed_loss = np.sum(y_validation * exposure_validation)

    print(f"Predicted / Observed: {predicted_loss / observed_loss:.4f}")

    # -----------------------------------------------------------
    # Coefficients
    # -----------------------------------------------------------

    coefficient_names = [
        "Intercept"
    ] + feature_columns

    coefficients = pd.DataFrame({
        "Variable": coefficient_names,
        "Coefficient": beta,
        "Relativity": np.exp(beta),
    })

    print("\nModel Coefficients")
    print("----------------------------------------")

    print(
        coefficients.to_string(index=False)
    )


if __name__ == "__main__":

    main()