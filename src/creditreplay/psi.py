"""Population Stability Index. Not implemented yet (planned for v2)."""

import numpy as np


def psi(
    reference: np.ndarray,
    current: np.ndarray,
    n_bins: int = 10,
    discrete: bool = False,
    epsilon: float = 1e-4,
) -> float:
    """PSI = sum over bins of (cur - ref) * ln(cur / ref), using shares of rows.

    - Continuous: quantile bin edges from reference, with open outer edges so that new
      extreme values still land in a bin.
    - Discrete: one bin per distinct value in either sample.
    - Missing values always get their own bin.
    - Replace an empty share with epsilon.
    """
    raise NotImplementedError("PSI is planned for v2")
