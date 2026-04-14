"""Tool 2 — compute_pc: Foster 2D short-encounter collision probability.

Foster's method (the industry standard for short-duration LEO conjunctions):
  1. Build an orthonormal B-plane basis from the relative velocity unit vector.
  2. Project the relative position vector into the B-plane: that is the
     "miss vector" in 2D.
  3. Project the *combined* 3x3 position covariance (primary + secondary,
     both expressed in the same RTN-style frame) into the B-plane as a 2x2.
  4. Rotate so the covariance is diagonal with principal sigmas (s1, s2).
  5. Integrate the 2D Gaussian over the hard-body disk (radius HBR), centred
     at the miss vector, in that rotated frame.

We use a bounded 2D trapezoid quadrature — fast enough for the agent loop
(<10 ms) and independent of scipy.integrate fragility for thin ellipses.
"""
from __future__ import annotations
import numpy as np

__all__ = ["compute_pc", "pc_from_bplane"]


def _envelope(ok: bool, data=None, error: str | None = None,
              confidence: float | None = None) -> dict:
    return {"ok": ok, "data": data, "error": error, "confidence": confidence}


def _bplane_basis(v_rel: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    u = v_rel / np.linalg.norm(v_rel)
    seed = np.array([1.0, 0.0, 0.0])
    if abs(np.dot(seed, u)) > 0.95:
        seed = np.array([0.0, 1.0, 0.0])
    xhat = np.cross(u, seed); xhat /= np.linalg.norm(xhat)
    yhat = np.cross(u, xhat)
    return u, xhat, yhat


def pc_from_bplane(miss_2d: np.ndarray, cov_2d: np.ndarray, hbr_m: float,
                   grid: int = 121) -> float:
    """Integrate the 2D Gaussian N(0, cov_2d) over a disk of radius `hbr_m`
    centred at `miss_2d`. Returns Pc in [0, 1]."""
    vals, vecs = np.linalg.eigh(cov_2d)
    vals = np.clip(vals, 1e-12, None)           # guard against zero eigenvalue
    s1, s2 = np.sqrt(vals)
    # Rotate miss vector into eigen-frame (covariance becomes diagonal).
    m_rot = vecs.T @ miss_2d
    # Grid the HBR disk and evaluate pdf.
    r = np.linspace(-hbr_m, hbr_m, grid)
    dx = r[1] - r[0]
    X, Y = np.meshgrid(r, r, indexing="xy")
    mask = (X * X + Y * Y) <= hbr_m * hbr_m
    xs = m_rot[0] + X
    ys = m_rot[1] + Y
    pdf = np.exp(-0.5 * ((xs / s1) ** 2 + (ys / s2) ** 2)) / (2 * np.pi * s1 * s2)
    return float(np.sum(pdf[mask]) * dx * dx)


def compute_pc(
    relative_position_rtn_m: list | tuple,
    relative_velocity_rtn_m_s: list | tuple,
    cov_primary_pos_3x3: list | np.ndarray,
    cov_secondary_pos_3x3: list | np.ndarray,
    hbr_m: float = 10.0,
) -> dict:
    """Foster 2D Pc. Inputs are expressed in a common RTN-type frame."""
    try:
        r = np.asarray(relative_position_rtn_m, dtype=float).reshape(3)
        v = np.asarray(relative_velocity_rtn_m_s, dtype=float).reshape(3)
        Cp = np.asarray(cov_primary_pos_3x3, dtype=float).reshape(3, 3)
        Cs = np.asarray(cov_secondary_pos_3x3, dtype=float).reshape(3, 3)
    except Exception as e:
        return _envelope(False, error=f"input shape error: {e}")

    if hbr_m <= 0:
        return _envelope(False, error="hbr_m must be positive")

    u, xhat, yhat = _bplane_basis(v)
    B = np.vstack([xhat, yhat])                        # 2x3
    miss_2d = B @ r                                    # 2
    cov_2d = B @ (Cp + Cs) @ B.T                       # 2x2

    pc = pc_from_bplane(miss_2d, cov_2d, hbr_m)
    # Clip to machine-safe range for downstream log10.
    pc = max(pc, 1e-30)
    risk = float(np.log10(pc))

    # Eigen-decomp for reporting.
    vals, _ = np.linalg.eigh(cov_2d)
    s1, s2 = sorted(map(float, np.sqrt(np.clip(vals, 0, None))), reverse=True)

    return _envelope(True, data={
        "pc": pc,
        "risk_log10": risk,
        "miss_bplane_m": miss_2d.tolist(),
        "miss_bplane_magnitude_m": float(np.linalg.norm(miss_2d)),
        "combined_sigma_major_m": s1,
        "combined_sigma_minor_m": s2,
        "hbr_m": float(hbr_m),
    }, confidence=0.9)
