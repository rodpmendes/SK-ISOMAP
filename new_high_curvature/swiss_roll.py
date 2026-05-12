from sklearn.datasets import make_swiss_roll
import matplotlib.pyplot as plt
import numpy as np

# ==================================================
# LABELING UTILITIES
# ==================================================

def labels_geodesic(t, n_classes=3):
    """
    Generate class labels consistent with the manifold geodesic structure.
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

def apply_non_uniform_density(X, t, n_samples, bias="power_6", random_state=42):
    """
    Create non-uniform sampling density by probabilistic resampling.

    Parameters
    ----------
    X : ndarray
        Input data.
    t : ndarray
        Intrinsic Swiss roll parameter.
    n_samples : int
        Number of output samples.
    bias : str
        Density profile:
        - "quadratic"
        - "power_6"
        - "power_10"
        - "inverse"
        - "sin"
        - "extreme_piece"
        - "uniform"
    random_state : int
        Random seed.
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
    X, t = make_swiss_roll(
        n_samples=n_samples,
        noise=0.0,
        random_state=random_state
    )
    y = labels_geodesic(t, n_classes=n_classes)
    return X, y, t


def swiss_roll_with_classes(
    n_samples=2000,
    noise=0.0,
    n_classes=3,
    random_state=42
):
    X, t = make_swiss_roll(
        n_samples=n_samples,
        noise=noise,
        random_state=random_state
    )
    y = labels_geodesic(t, n_classes=n_classes)
    return X, y, t


def swiss_roll_non_uniform(
    n_samples=2000,
    n_classes=3,
    bias="power_6",
    random_state=42
):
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
    return X, y, t


# ==================================================
# CONTROLLED SCENARIOS
# ==================================================

def generate_swiss_roll_scenario(
    n_samples=2000,
    label_type="geodesic",      # "geodesic" or "non_geodesic"
    density_type="uniform",     # "uniform", "non_uniform", or "extreme"
    n_classes=3,
    density_bias="power_6",
    random_state=42
):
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

    return X, y, t


# ==================================================
# GENERATE ALL SCENARIOS
# ==================================================

# -------- INITIAL 7 SCENARIOS --------
X_std, y_std, t_std = swiss_roll_standard(
    n_samples=2000,
    n_classes=3,
    random_state=42
)

X_cls, y_cls, t_cls = swiss_roll_with_classes(
    n_samples=2000,
    noise=0.0,
    n_classes=3,
    random_state=42
)

X_non, y_non, t_non = swiss_roll_non_uniform(
    n_samples=2000,
    n_classes=3,
    bias="power_6",
    random_state=42
)

X_s1, y_s1, t_s1 = generate_swiss_roll_scenario(
    n_samples=2000,
    label_type="geodesic",
    density_type="uniform",
    n_classes=3,
    density_bias="power_6",
    random_state=42
)

X_s2, y_s2, t_s2 = generate_swiss_roll_scenario(
    n_samples=2000,
    label_type="non_geodesic",
    density_type="uniform",
    n_classes=3,
    density_bias="power_6",
    random_state=42
)

X_s3, y_s3, t_s3 = generate_swiss_roll_scenario(
    n_samples=2000,
    label_type="geodesic",
    density_type="non_uniform",
    n_classes=3,
    density_bias="power_6",
    random_state=42
)

X_s4, y_s4, t_s4 = generate_swiss_roll_scenario(
    n_samples=2000,
    label_type="non_geodesic",
    density_type="non_uniform",
    n_classes=3,
    density_bias="power_6",
    random_state=42
)

# -------- 2 NEW EXTREME DENSITY SCENARIOS --------
X_s5, y_s5, t_s5 = generate_swiss_roll_scenario(
    n_samples=2000,
    label_type="geodesic",
    density_type="extreme",
    n_classes=3,
    random_state=42
)

X_s6, y_s6, t_s6 = generate_swiss_roll_scenario(
    n_samples=2000,
    label_type="non_geodesic",
    density_type="extreme",
    n_classes=3,
    random_state=42
)

# ==================================================
# PLOT ALL SCENARIOS IN A SINGLE FIGURE
# ==================================================

fig = plt.figure(figsize=(24, 12))

scenarios = [
    ("Standard Swiss Roll", X_std, y_std),
    ("Swiss Roll with Classes", X_cls, y_cls),
    ("Non-uniform Density Swiss Roll", X_non, y_non),
    ("S1: Geodesic + Uniform", X_s1, y_s1),
    ("S2: Non-Geodesic + Uniform", X_s2, y_s2),
    ("S3: Geodesic + Non-Uniform", X_s3, y_s3),
    ("S4: Non-Geodesic + Non-Uniform", X_s4, y_s4),
    ("S5: Geodesic + Extreme Density", X_s5, y_s5),
    ("S6: Non-Geodesic + Extreme Density", X_s6, y_s6),
]

for i, (title, X, labels) in enumerate(scenarios, start=1):
    ax = fig.add_subplot(3, 3, i, projection='3d')
    ax.scatter(
        X[:, 0], X[:, 1], X[:, 2],
        c=labels,
        cmap="viridis",
        s=5
    )
    ax.set_title(title, fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])

plt.tight_layout()
plt.show()

a = ""