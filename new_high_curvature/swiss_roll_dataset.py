from sklearn.datasets import make_swiss_roll
import numpy as np


# ==================================================
# LABELING UTILITIES
# ==================================================

def labels_geodesic(t, n_classes=3):
    """
    Generate class labels consistent with the manifold geodesic structure.
    Classes are defined by contiguous intervals of the intrinsic parameter t.
    """
    t_norm = (t - t.min()) / (t.max() - t.min())
    bins = np.linspace(0, 1, n_classes + 1)
    y = np.digitize(t_norm, bins) - 1
    y[y == n_classes] = n_classes - 1
    return y


def labels_non_geodesic(t):
    """
    Generate labels that violate the manifold geodesic structure.
    The same class may appear in distant regions of the manifold.
    """
    return (np.sin(t) > 0).astype(int)


# ==================================================
# DENSITY CONTROL
# ==================================================

def apply_non_uniform_density(X, t, n_samples, bias="power_10", random_state=42):
    """
    Create strong non-uniform sampling density by probabilistic resampling.
    """
    rng = np.random.default_rng(random_state)

    t_norm = (t - t.min()) / (t.max() - t.min())

    if bias == "quadratic":
        prob = t_norm ** 2
    elif bias == "power_6":
        prob = t_norm ** 6
    elif bias == "power_10":
        prob = t_norm ** 10
    elif bias == "inverse":
        prob = (1.0 - t_norm) ** 10
    elif bias == "sin":
        prob = np.sin(2.0 * np.pi * t_norm) ** 2 + 1e-6
    elif bias == "extreme_piece":
        prob = np.where(t_norm > 0.7, 50.0, 1.0)
    elif bias == "uniform":
        prob = np.ones_like(t_norm)
    else:
        raise ValueError(
            "bias must be one of: "
            "'quadratic', 'power_6', 'power_10', 'inverse', "
            "'sin', 'extreme_piece', or 'uniform'."
        )

    prob = prob / prob.sum()

    idx = rng.choice(len(X), size=n_samples, replace=False, p=prob)
    return X[idx], t[idx]


# ==================================================
# STANDARD DATASETS
# ==================================================

def swiss_roll_standard(n_samples=2000, n_classes=3, random_state=42):
    """
    Standard Swiss roll with geodesic class labels.
    Compatible with supervised pipelines.
    """
    X, t = make_swiss_roll(
        n_samples=n_samples,
        noise=0.0,
        random_state=random_state
    )
    y = labels_geodesic(t, n_classes=n_classes)
    return X, y


def swiss_roll_with_classes(
    n_samples=2000,
    noise=0.0,
    n_classes=3,
    random_state=42
):
    """
    Swiss roll with geodesically consistent class labels.
    """
    X, t = make_swiss_roll(
        n_samples=n_samples,
        noise=noise,
        random_state=random_state
    )
    y = labels_geodesic(t, n_classes=n_classes)
    return X, y


def swiss_roll_non_uniform(
    n_samples=2000,
    n_classes=3,
    bias="power_6",
    random_state=42
):
    """
    Swiss roll with non-uniform density and geodesic class labels.
    """
    X, t = make_swiss_roll(
        n_samples=n_samples * 10,
        noise=0.0,
        random_state=random_state
    )

    X, t = apply_non_uniform_density(
        X,
        t,
        n_samples=n_samples,
        bias=bias,
        random_state=random_state
    )

    y = labels_geodesic(t, n_classes=n_classes)
    return X, y


# ==================================================
# CONTROLLED SCENARIOS
# ==================================================

def generate_swiss_roll_scenario(
    n_samples=2000,
    label_type="geodesic",
    density_type="uniform",
    n_classes=3,
    density_bias="power_6",
    random_state=42
):
    """
    Generate controlled Swiss roll scenarios combining:
    - label consistency
    - sampling density
    """
    X, t = make_swiss_roll(
        n_samples=n_samples * 10,
        noise=0.0,
        random_state=random_state
    )

    if density_type == "non_uniform":
        X, t = apply_non_uniform_density(
            X,
            t,
            n_samples=n_samples,
            bias=density_bias,
            random_state=random_state
        )
    elif density_type == "extreme":
        X, t = apply_non_uniform_density(
            X,
            t,
            n_samples=n_samples,
            bias="extreme_piece",
            random_state=random_state
        )
    elif density_type == "uniform":
        X = X[:n_samples]
        t = t[:n_samples]
    else:
        raise ValueError("density_type must be 'uniform', 'non_uniform', or 'extreme'.")

    if label_type == "geodesic":
        y = labels_geodesic(t, n_classes=n_classes)
    elif label_type == "non_geodesic":
        y = labels_non_geodesic(t)
    else:
        raise ValueError("label_type must be 'geodesic' or 'non_geodesic'.")

    return X, y


# ==================================================
# PUBLIC LOADER
# ==================================================

def load_swiss_roll_dataset(name, n_samples=2000, random_state=42):
    """
    Load one of the predefined Swiss roll scenarios.

    All returned targets are discrete and compatible with supervised methods.
    """
    if name == "swiss_roll_standard":
        return swiss_roll_standard(
            n_samples=n_samples,
            n_classes=3,
            random_state=random_state
        )

    if name == "swiss_roll_with_classes":
        return swiss_roll_with_classes(
            n_samples=n_samples,
            noise=0.0,
            n_classes=3,
            random_state=random_state
        )

    if name == "swiss_roll_non_uniform":
        return swiss_roll_non_uniform(
            n_samples=n_samples,
            n_classes=3,
            bias="power_10",
            random_state=random_state
        )

    if name == "swiss_roll_geodesic_uniform":
        return generate_swiss_roll_scenario(
            n_samples=n_samples,
            label_type="geodesic",
            density_type="uniform",
            n_classes=3,
            density_bias="power_10",
            random_state=random_state
        )

    if name == "swiss_roll_non_geodesic_uniform":
        return generate_swiss_roll_scenario(
            n_samples=n_samples,
            label_type="non_geodesic",
            density_type="uniform",
            n_classes=3,
            density_bias="power_10",
            random_state=random_state
        )

    if name == "swiss_roll_geodesic_non_uniform":
        return generate_swiss_roll_scenario(
            n_samples=n_samples,
            label_type="geodesic",
            density_type="non_uniform",
            n_classes=3,
            density_bias="power_10",
            random_state=random_state
        )

    if name == "swiss_roll_non_geodesic_non_uniform":
        return generate_swiss_roll_scenario(
            n_samples=n_samples,
            label_type="non_geodesic",
            density_type="non_uniform",
            n_classes=3,
            density_bias="power_10",
            random_state=random_state
        )

    if name == "swiss_roll_geodesic_extreme":
        return generate_swiss_roll_scenario(
            n_samples=n_samples,
            label_type="geodesic",
            density_type="extreme",
            n_classes=3,
            density_bias="power_10",
            random_state=random_state
        )

    if name == "swiss_roll_non_geodesic_extreme":
        return generate_swiss_roll_scenario(
            n_samples=n_samples,
            label_type="non_geodesic",
            density_type="extreme",
            n_classes=3,
            density_bias="power_10",
            random_state=random_state
        )

    raise ValueError(f"Unknown Swiss roll dataset: {name}")