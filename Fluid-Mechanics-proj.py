"""
fluid_market_1d.py

Simple 1D CFD code for:
- Advection–diffusion equation, OR
- Viscous Burgers' equation

Interpretable as:
- Liquidity density evolving over a price axis.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import os

# ==========================
#   CONFIGURATION
# ==========================

# Choose model: "advection_diffusion" or "burgers"
MODEL = "advection_diffusion"  # or "burgers"

# --- Output directory ---
RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)


# Physical / modeling parameters
L = 1.0            # Domain length (price interval non-dimensionalized to [0,1])
N = 201            # Number of spatial grid points
T_final = 1.0      # Final simulation time (non-dimensional)
v = 0.5            # Advection speed (for advection–diffusion model)
D = 0.005         # "Viscosity" (diffusion coefficient)

# Time-stepping
dp = L / (N - 1)
p = np.linspace(0, L, N)

# CFL-like condition (you can tweak factor if you want finer/coarser dt)
if MODEL == "advection_diffusion":
    # Avoid division by zero if v == 0
    adv_dt = dp / abs(v) if abs(v) > 1e-12 else 1e9
    diff_dt = dp**2 / (2 * D)
    dt = 0.4 * min(adv_dt, diff_dt)
elif MODEL == "burgers":
    # Start with a safe dt, will be updated based on max|q|
    dt = 1e-4
else:
    raise ValueError("Unknown MODEL. Use 'advection_diffusion' or 'burgers'.")

print(f"dp = {dp:.4e}, dt = {dt:.4e}, N_steps ~ {int(T_final/dt)}")

# Number of time steps
n_steps = int(T_final / dt)

# How many snapshots to save for plotting
n_snapshots = 5
snapshot_times = np.linspace(0, T_final, n_snapshots)
snapshot_indices = set(int(t / dt) for t in snapshot_times)


# ==========================
#   INITIAL CONDITION
# ==========================

def initial_condition(p_array):
    """
    Define initial condition q(p,0).
    Here: Gaussian bump in the middle (like a localized liquidity cluster).
    You can replace this with piecewise constants, multiple bumps, etc.
    """
    center = 0.5 * L
    width = 0.1 * L
    q0 = np.exp(-((p_array - center)**2) / (2 * width**2))

    # Optionally add a smaller second bump:
    # q0 += 0.5 * np.exp(-((p_array - 0.75*L)**2) / (2 * (0.05*L)**2))

    return q0


# ==========================
#   NUMERICAL SCHEMES
# ==========================

def periodic_first_derivative(q, dp):
    """Compute dq/dp with central differences and periodic BC."""
    return (np.roll(q, -1) - np.roll(q, 1)) / (2 * dp)


def periodic_second_derivative(q, dp):
    """Compute d^2q/dp^2 with central differences and periodic BC."""
    return (np.roll(q, -1) - 2*q + np.roll(q, 1)) / dp**2


def step_advection_diffusion(q, v, D, dp, dt):
    """
    Forward Euler step for:
        q_t + v q_p = D q_pp
    with periodic boundary conditions.
    """
    qp = periodic_first_derivative(q, dp)
    qpp = periodic_second_derivative(q, dp)
    return q + dt * (-v * qp + D * qpp)


def step_burgers(q, D, dp, dt):
    """
    Forward Euler step for viscous Burgers':
        q_t + q q_p = D q_pp
    with periodic boundary conditions.
    """
    qp = periodic_first_derivative(q, dp)
    qpp = periodic_second_derivative(q, dp)
    return q + dt * (-q * qp + D * qpp)


# ==========================
#   MAIN TIME INTEGRATION
# ==========================

q = initial_condition(p)
t = 0.0

snapshots = []
times = []

snapshots.append(q.copy())
times.append(t)

for n in range(1, n_steps + 1):
    if MODEL == "advection_diffusion":
        q = step_advection_diffusion(q, v, D, dp, dt)
    else:  # MODEL == "burgers"
        # Update dt based on max |q| for stability (simple adaptive CFL)
        qmax = np.max(np.abs(q))
        if qmax < 1e-6:
            qmax = 1e-6
        adv_dt = dp / qmax
        diff_dt = dp**2 / (2 * D)
        dt = 0.4 * min(adv_dt, diff_dt)

        q = step_burgers(q, D, dp, dt)

    t += dt

    if n in snapshot_indices:
        snapshots.append(q.copy())
        times.append(t)

print("Simulation finished.")


# ==========================
#   SAVE NUMERICAL RESULTS
# ==========================
results_path = os.path.join(RESULTS_DIR, f"{MODEL}_results.csv")
# Stack the snapshots horizontally, with p as the first column
results_array = np.hstack([p.reshape(-1, 1)] + [s.reshape(-1, 1) for s in snapshots])
# Create a header string
header = "price," + ",".join([f"t={t:.3f}" for t in times])
# Save to CSV
np.savetxt(results_path, results_array, delimiter=",", header=header, comments="")
print(f"Numerical results saved to {results_path}")


# ==========================
#   STATIC PLOTS
# ==========================

plt.figure(figsize=(8, 5))
for q_snap, time_snap in zip(snapshots, times):
    plt.plot(p, q_snap, label=f"t = {time_snap:.3f}")

plt.xlabel("Price (nondimensional)")
plt.ylabel("Liquidity density  q(p,t)")
plt.title("1D Liquidity Advection–Diffusion Evolution")

plt.legend()
plt.tight_layout()

static_plot_path = os.path.join(RESULTS_DIR, "liquidity_advection_diffusion_snapshots.png")
plt.savefig(static_plot_path, dpi=200)
print(f"Snapshot plot saved to {static_plot_path}")

plt.show()



# ==========================
#   ANIMATION (OPTIONAL)
# ==========================

do_animation = True

if do_animation:
    # Re-run integration with frames stored for animation (coarser saving)
    q = initial_condition(p)
    t = 0.0

    frames = [q.copy()]
    frame_times = [t]

    # Save every k-th step as a frame
    k_save = max(n_steps // 200, 1)  # at most 200 frames

    for n in range(1, n_steps + 1):
        if MODEL == "advection_diffusion":
            q = step_advection_diffusion(q, v, D, dp, dt)
        else:
            qmax = np.max(np.abs(q))
            if qmax < 1e-6:
                qmax = 1e-6
            adv_dt = dp / qmax
            diff_dt = dp**2 / (2 * D)
            dt = 0.4 * min(adv_dt, diff_dt)
            q = step_burgers(q, D, dp, dt)

        t += dt

        if n % k_save == 0:
            frames.append(q.copy())
            frame_times.append(t)

    fig, ax = plt.subplots(figsize=(8, 5))
    line, = ax.plot(p, frames[0])
    ax.set_xlim(0, L)
    ax.set_ylim(min(np.min(f) for f in frames) * 1.1,
                max(np.max(f) for f in frames) * 1.1)
    ax.set_xlabel("price")
    ax.set_ylabel("liquidity density")
    title = ax.set_title(f"{MODEL.replace('_', ' ').title()} t = 0.000")

    def update(frame_idx):
        line.set_ydata(frames[frame_idx])
        title.set_text(f"{MODEL.replace('_', ' ').title()} t = {frame_times[frame_idx]:.3f}")
        return line, title

    anim = FuncAnimation(fig, update, frames=len(frames), interval=50, blit=True)

    # If you have ffmpeg installed, this will save an mp4 you can embed in slides:
    try:
        animation_path = os.path.join(RESULTS_DIR, f"{MODEL}_evolution.mp4")
        anim.save(animation_path, fps=30, dpi=200)
        print(f"Animation saved as {animation_path}")
    except Exception as e:
        print("Could not save animation (missing ffmpeg?). Showing inline instead.")
        plt.show()
