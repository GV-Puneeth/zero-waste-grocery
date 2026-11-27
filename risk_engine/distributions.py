"""Demand distribution fitting from quantile triplets for Monte Carlo simulation.

Methodology
-----------
We fit a Gamma distribution to match the P10/P50/P90 quantile constraints from
the LightGBM probabilistic demand forecasts.  The Gamma distribution is chosen
because:

  * Demand is strictly non-negative (Gamma support = [0, ∞)).
  * It is flexible enough to capture right-skewed perishable-goods demand.
  * Shape and scale can be estimated numerically from two quantile equations.

Fitting procedure
~~~~~~~~~~~~~~~~~
Given three quantiles q₁₀, q₅₀, q₉₀ we minimise the sum of squared errors:

    SSE = Σᵢ [Gamma.ppf(pᵢ | shape, scale) - qᵢ]²

using `scipy.optimize.minimize` with Nelder-Mead.  If the optimiser fails (e.g.
all three quantiles are zero or the forecast is degenerate), we fall back to a
truncated-normal distribution clipped at zero.

Limitations
~~~~~~~~~~~
  * The Gamma distribution may not perfectly fit heavy-tailed or bimodal demand.
  * When P10 = P50 = P90 = 0 (zero-demand SKU) we return a constant-zero sample.
  * We do not use any ground-truth demand; only the LightGBM quantile predictions.
"""

from __future__ import annotations

import numpy as np
from scipy import optimize, stats


class QuantileDemandDistribution:
    """Fit a demand distribution from (P10, P50, P90) quantile triplets and sample from it.

    Parameters
    ----------
    p10, p50, p90:
        Non-negative quantile demand values from LightGBM forecasts.
        Must satisfy p10 <= p50 <= p90.  If not, we clip to the median.
    """

    _MIN_SPREAD: float = 0.5  # Minimum inter-quantile spread to trigger distribution fitting

    def __init__(self, p10: float, p50: float, p90: float) -> None:
        # Clamp to non-negative
        self.p10 = max(0.0, float(p10))
        self.p50 = max(0.0, float(p50))
        self.p90 = max(0.0, float(p90))

        # Enforce monotonicity
        if not (self.p10 <= self.p50 <= self.p90):
            self.p10 = min(self.p10, self.p50)
            self.p90 = max(self.p90, self.p50)

        self._dist_type: str
        self._params: dict[str, float]
        self._fitted = False
        self._fit()

    # ------------------------------------------------------------------
    # Fitting
    # ------------------------------------------------------------------

    def _fit(self) -> None:
        """Fit distribution parameters; fall back gracefully on degenerate inputs."""
        # Degenerate case: zero demand
        if self.p90 < 1e-9:
            self._dist_type = "zero"
            self._params = {}
            self._fitted = True
            return

        # Degenerate case: very narrow uncertainty → use Poisson-like (Gamma with shape>>1)
        if (self.p90 - self.p10) < self._MIN_SPREAD:
            # Use Normal approximation clipped at 0 with tiny std
            self._dist_type = "truncnorm"
            self._params = {"mu": self.p50, "sigma": max(0.01 * self.p50, 0.5)}
            self._fitted = True
            return

        # Attempt Gamma fit
        gamma_params = self._fit_gamma()
        if gamma_params is not None:
            self._dist_type = "gamma"
            self._params = gamma_params
            self._fitted = True
            return

        # Fallback: truncated-normal
        self._dist_type = "truncnorm"
        sigma = (self.p90 - self.p10) / (
            stats.norm.ppf(0.90) - stats.norm.ppf(0.10)
        )
        self._params = {"mu": self.p50, "sigma": max(sigma, 0.1)}
        self._fitted = True

    def _fit_gamma(self) -> dict[str, float] | None:
        """Fit Gamma(shape, scale) parameters by minimising quantile SSE.

        Returns None if the optimiser fails to converge or returns invalid params.
        """
        # Initial guess: method-of-moments from P10/P50/P90
        mean_guess = self.p50
        # Approximate variance using IQR heuristic
        iqr_approx = (self.p90 - self.p10) / 1.34
        var_guess = max(iqr_approx**2, 0.1)

        shape0 = max(mean_guess**2 / var_guess, 0.5)
        scale0 = max(var_guess / mean_guess, 0.1)

        def objective(params: np.ndarray) -> float:
            shape, scale = params
            if shape <= 0 or scale <= 0:
                return 1e12
            try:
                q10_hat = stats.gamma.ppf(0.10, a=shape, scale=scale)
                q50_hat = stats.gamma.ppf(0.50, a=shape, scale=scale)
                q90_hat = stats.gamma.ppf(0.90, a=shape, scale=scale)
                sse = (q10_hat - self.p10) ** 2 + (q50_hat - self.p50) ** 2 + (q90_hat - self.p90) ** 2
                return float(sse)
            except Exception:
                return 1e12

        result = optimize.minimize(
            objective,
            x0=[shape0, scale0],
            method="Nelder-Mead",
            options={"xatol": 1e-4, "fatol": 1e-4, "maxiter": 2000},
        )

        if not result.success and result.fun > 1.0:
            return None

        shape_fit, scale_fit = result.x
        if shape_fit <= 0 or scale_fit <= 0:
            return None

        return {"shape": float(shape_fit), "scale": float(scale_fit)}

    # ------------------------------------------------------------------
    # Sampling
    # ------------------------------------------------------------------

    def sample(self, n_simulations: int, rng: np.random.Generator) -> np.ndarray:
        """Draw *n_simulations* non-negative demand samples.

        Parameters
        ----------
        n_simulations:
            Number of Monte Carlo scenarios to generate.
        rng:
            NumPy random generator (use ``np.random.default_rng(seed)``).

        Returns
        -------
        np.ndarray of shape (n_simulations,) with dtype float64, all values >= 0.
        """
        if self._dist_type == "zero":
            return np.zeros(n_simulations, dtype=np.float64)

        if self._dist_type == "gamma":
            shape = self._params["shape"]
            scale = self._params["scale"]
            samples = rng.gamma(shape=shape, scale=scale, size=n_simulations)
        else:  # truncnorm
            mu = self._params["mu"]
            sigma = self._params["sigma"]
            # Truncated at 0 from below: a = -mu/sigma
            a = -mu / sigma
            samples = stats.truncnorm.rvs(
                a=a, b=np.inf, loc=mu, scale=sigma, size=n_simulations, random_state=rng
            )

        return np.clip(samples, 0.0, None)

    # ------------------------------------------------------------------
    # Repr
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return (
            f"QuantileDemandDistribution(p10={self.p10:.2f}, p50={self.p50:.2f}, "
            f"p90={self.p90:.2f}, dist={self._dist_type!r}, params={self._params})"
        )
