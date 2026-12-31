"""Says where a class is that scikit-learn's module of the same name has and ours does not."""


# Classes that scikit-learn 1.10 removed, and what does the same here.
GONE = {
    "PassiveAggressiveClassifier": 'SGDClassifier(loss="hinge", penalty=None, learning_rate="pa1", eta0=C)',
    "PassiveAggressiveRegressor": 'SGDRegressor(loss="epsilon_insensitive", penalty=None, learning_rate="pa1", eta0=C)',
}


def elsewhere(module: str, names: set[str]):
    """A module's `__getattr__`. `from x import Name` shows our text only if it is an ImportError."""
    package = __name__.partition(".")[0]

    def __getattr__(name: str):
        if name in GONE and name in names:
            raise ImportError(f"{package}.{module} has no {name}. Use {GONE[name]}, or up to scikit-learn 1.9 `from sklearn.{module} import {name}`.")
        if name in names:
            raise ImportError(f"{package}.{module} has no {name}. Import it with `from sklearn.{module} import {name}`; it works together with the estimators of {package}.")
        raise AttributeError(f"module '{package}.{module}' has no attribute '{name}'")

    return __getattr__
