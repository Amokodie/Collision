"""B-plane projection and plot for a conjunction screening report.

The B-plane is the plane passing through the secondary object at TCA, oriented
perpendicular to the relative velocity vector. Relative position and combined
position covariance are projected onto it. For the plot we use a 2D basis:
  x-axis = component of (-R_hat cross u_rel) normalised   ("cross-track-ish")
  y-axis = u_rel cross x-axis                             ("radial-ish")
where u_rel = v_rel / |v_rel| and R_hat = primary radial direction (which in
RTN is simply [1,0,0]). The exact axis labels don't matter for the plot — what
matters is that it is an orthonormal 2D basis spanning the plane perpendicular
to u_rel.
"""
from __future__ import annotations
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Ellipse


def build_bplane_basis(v_rel: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (u, xhat, yhat) — u along v_rel, xhat & yhat spanning the B-plane."""
    u = v_rel / np.linalg.norm(v_rel)
    # Pick an arbitrary seed not parallel to u
    seed = np.array([1.0, 0.0, 0.0])
    if abs(np.dot(seed, u)) > 0.95:
        seed = np.array([0.0, 1.0, 0.0])
    xhat = np.cross(u, seed)
    xhat /= np.linalg.norm(xhat)
    yhat = np.cross(u, xhat)
    return u, xhat, yhat


def project_to_bplane(vec: np.ndarray, xhat: np.ndarray, yhat: np.ndarray) -> np.ndarray:
    return np.array([np.dot(vec, xhat), np.dot(vec, yhat)])


def project_cov_to_bplane(cov3: np.ndarray, xhat: np.ndarray, yhat: np.ndarray) -> np.ndarray:
    B = np.vstack([xhat, yhat])   # 2x3
    return B @ cov3 @ B.T          # 2x2


def make_bplane_figure(
    rel_pos_rtn: tuple[float, float, float],
    rel_vel_rtn: tuple[float, float, float],
    cov_primary_pos_rtn: np.ndarray,
    cov_secondary_pos_rtn: np.ndarray,
    hbr_m: float = 10.0,
    out_path: str | None = None,
    dpi: int = 200,
) -> dict:
    """Render the B-plane plot to `out_path` (if given). Returns plot metadata."""
    r = np.asarray(rel_pos_rtn, dtype=float)
    v = np.asarray(rel_vel_rtn, dtype=float)
    u, xhat, yhat = build_bplane_basis(v)
    miss_vec_2d = project_to_bplane(r, xhat, yhat)

    cov_pri_2d = project_cov_to_bplane(cov_primary_pos_rtn, xhat, yhat)
    cov_sec_2d = project_cov_to_bplane(cov_secondary_pos_rtn, xhat, yhat)
    cov_comb = cov_pri_2d + cov_sec_2d

    # 3-sigma ellipse from 2x2 covariance.
    vals, vecs = np.linalg.eigh(cov_comb)
    vals = np.maximum(vals, 0)
    order = np.argsort(vals)[::-1]
    vals = vals[order]
    vecs = vecs[:, order]
    angle_deg = float(np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0])))
    width_3sig = float(2 * 3 * np.sqrt(vals[0]))
    height_3sig = float(2 * 3 * np.sqrt(vals[1]))

    # Set plot bounds so we see ellipse + miss vector + HBR.
    pad = max(width_3sig, height_3sig, abs(miss_vec_2d[0]), abs(miss_vec_2d[1]), hbr_m * 2) * 0.7
    half = max(pad, hbr_m * 3)

    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    # 1- and 3-sigma combined ellipses
    ax.add_patch(Ellipse(xy=(0, 0), width=width_3sig, height=height_3sig,
                         angle=angle_deg, facecolor="#ffd9d9", edgecolor="#c04040",
                         lw=1.2, label="Combined 3σ"))
    ax.add_patch(Ellipse(xy=(0, 0), width=width_3sig / 3, height=height_3sig / 3,
                         angle=angle_deg, facecolor="none", edgecolor="#c04040",
                         lw=0.8, ls="--", label="Combined 1σ"))
    # Hard-body-radius circle at the secondary (origin of B-plane)
    ax.add_patch(Circle((0, 0), hbr_m, facecolor="#303030", edgecolor="black",
                        lw=0.8, alpha=0.9, label=f"HBR = {hbr_m:.0f} m"))
    # Miss vector: primary projected position in the B-plane, with arrow from origin
    ax.annotate("",
                xy=(miss_vec_2d[0], miss_vec_2d[1]),
                xytext=(0, 0),
                arrowprops=dict(arrowstyle="->", lw=1.5, color="#1f4e8c"))
    ax.plot(miss_vec_2d[0], miss_vec_2d[1], "o", color="#1f4e8c", ms=6,
            label=f"Primary @ TCA ({np.linalg.norm(miss_vec_2d):.0f} m)")

    ax.set_xlim(-half, half)
    ax.set_ylim(-half, half)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    ax.axhline(0, color="k", lw=0.4, alpha=0.4)
    ax.axvline(0, color="k", lw=0.4, alpha=0.4)
    ax.set_xlabel("B-plane X (m)")
    ax.set_ylabel("B-plane Y (m)")
    ax.set_title("B-plane encounter geometry at TCA", fontsize=10)
    ax.legend(loc="lower right", fontsize=7, framealpha=0.9)

    plt.tight_layout()
    if out_path:
        fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)

    return {
        "miss_bplane_m": (float(miss_vec_2d[0]), float(miss_vec_2d[1])),
        "miss_bplane_magnitude_m": float(np.linalg.norm(miss_vec_2d)),
        "combined_cov_2x2": cov_comb.tolist(),
        "sigma_major_m": float(np.sqrt(vals[0])),
        "sigma_minor_m": float(np.sqrt(vals[1])),
        "ellipse_angle_deg": angle_deg,
        "hbr_m": hbr_m,
    }
