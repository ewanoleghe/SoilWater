try:
    from gplearn.genetic import SymbolicRegressor
    HAS_GPLEARN = True
except ImportError:
    HAS_GPLEARN = False


def fit_symbolic(X, y, random_state=42):
    if not HAS_GPLEARN:
        raise ImportError("Install gplearn: pip install gplearn")
    sr = SymbolicRegressor(
        population_size=1000, generations=20,
        function_set=("add", "sub", "mul", "div", "sqrt", "log"),
        random_state=random_state, n_jobs=-1, verbose=0,
    )
    sr.fit(X, y)
    return sr