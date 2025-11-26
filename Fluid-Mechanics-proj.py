"""
fluid_market_1d.py

Simple 1D CFD code for:
- Advection–diffusion equation, OR
- Viscous Burgers' equation

Interpretable as:
- Fluid in a 1D channel, OR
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
L = 1.0            # Domain length (e.g. price interval non-dimensionalized to [0,1])
N = 201            # Number of spatial grid points
T_final = 1.0      # Final simulation time (non-dimensional)
c = 0.5            # Advection speed (for advection–diffusion model)
nu = 0.005         # "Viscosity" (diffusion coefficient)

# Time-stepping
dx = L / (N - 1)
x = np.linspace(0, L, N)

# CFL-like condition (you can tweak factor if you want finer/coarser dt)
if MODEL == "advection_diffusion":
    # Avoid division by zero if c == 0
    adv_dt = dx / abs(c) if abs(c) > 1e-12 else 1e9
    diff_dt = dx**2 / (2 * nu)
    dt = 0.4 * min(adv_dt, diff_dt)
elif MODEL == "burgers":
    # Start with a safe dt, will be updated based on max|u|
    dt = 1e-4
else:
    raise ValueError("Unknown MODEL. Use 'advection_diffusion' or 'burgers'.")

print(f"dx = {dx:.4e}, dt = {dt:.4e}, N_steps ~ {int(T_final/dt)}")

# Number of time steps
n_steps = int(T_final / dt)

# How many snapshots to save for plotting
n_snapshots = 5
snapshot_times = np.linspace(0, T_final, n_snapshots)
snapshot_indices = set(int(t / dt) for t in snapshot_times)


# ==========================
#   INITIAL CONDITION
# ==========================

def initial_condition(x_array):
    """
    Define initial condition u(x,0).
    Here: Gaussian bump in the middle (like a localized liquidity cluster).
    You can replace this with piecewise constants, multiple bumps, etc.
    """
    center = 0.5 * L
    width = 0.1 * L
    u0 = np.exp(-((x_array - center)**2) / (2 * width**2))

    # Optionally add a smaller second bump:
    # u0 += 0.5 * np.exp(-((x_array - 0.75*L)**2) / (2 * (0.05*L)**2))

    return u0


# ==========================
#   NUMERICAL SCHEMES
# ==========================

def periodic_first_derivative(u, dx):
    """Compute du/dx with central differences and periodic BC."""
    return (np.roll(u, -1) - np.roll(u, 1)) / (2 * dx)


def periodic_second_derivative(u, dx):
    """Compute d^2u/dx^2 with central differences and periodic BC."""
    return (np.roll(u, -1) - 2*u + np.roll(u, 1)) / dx**2


def step_advection_diffusion(u, c, nu, dx, dt):
    """
    Forward Euler step for:
        u_t + c u_x = nu u_xx
    with periodic boundary conditions.
    """
    ux = periodic_first_derivative(u, dx)
    uxx = periodic_second_derivative(u, dx)
    return u + dt * (-c * ux + nu * uxx)


def step_burgers(u, nu, dx, dt):
    """
    Forward Euler step for viscous Burgers':
        u_t + u u_x = nu u_xx
    with periodic boundary conditions.
    """
    ux = periodic_first_derivative(u, dx)
    uxx = periodic_second_derivative(u, dx)
    return u + dt * (-u * ux + nu * uxx)


# ==========================
#   MAIN TIME INTEGRATION
# ==========================

u = initial_condition(x)
t = 0.0

snapshots = []
times = []

snapshots.append(u.copy())
times.append(t)

for n in range(1, n_steps + 1):
    if MODEL == "advection_diffusion":
        u = step_advection_diffusion(u, c, nu, dx, dt)
    else:  # MODEL == "burgers"
        # Update dt based on max |u| for stability (simple adaptive CFL)
        umax = np.max(np.abs(u))
        if umax < 1e-6:
            umax = 1e-6
        adv_dt = dx / umax
        diff_dt = dx**2 / (2 * nu)
        dt = 0.4 * min(adv_dt, diff_dt)

        u = step_burgers(u, nu, dx, dt)

    t += dt

    if n in snapshot_indices:
        snapshots.append(u.copy())
        times.append(t)

print("Simulation finished.")


# ==========================
#   SAVE NUMERICAL RESULTS
# ==========================
results_path = os.path.join(RESULTS_DIR, f"{MODEL}_results.csv")
# Stack the snapshots horizontally, with x as the first column
results_array = np.hstack([x.reshape(-1, 1)] + [s.reshape(-1, 1) for s in snapshots])
# Create a header string
header = "x," + ",".join([f"t={t:.3f}" for t in times])
# Save to CSV
np.savetxt(results_path, results_array, delimiter=",", header=header, comments="")
print(f"Numerical results saved to {results_path}")


# ==========================
#   STATIC PLOTS
# ==========================

plt.figure(figsize=(8, 5))
for u_snap, time_snap in zip(snapshots, times):
    plt.plot(x, u_snap, label=f"t = {time_snap:.3f}")
plt.xlabel("x (e.g. non-dimensional price)")
plt.ylabel("u(x,t) (e.g. fluid height / liquidity density)")
plt.title(f"1D {MODEL.replace('_', ' ').title()} evolution")
plt.legend()
plt.tight_layout()
# Save the figure to the results directory
static_plot_path = os.path.join(RESULTS_DIR, f"{MODEL}_snapshots.png")
plt.savefig(static_plot_path, dpi=200)
print(f"Snapshot plot saved to {static_plot_path}")
plt.show()


# ==========================
#   ANIMATION (OPTIONAL)
# ==========================

do_animation = True

if do_animation:
    # Re-run integration with frames stored for animation (coarser saving)
    u = initial_condition(x)
    t = 0.0

    frames = [u.copy()]
    frame_times = [t]

    # Save every k-th step as a frame
    k_save = max(n_steps // 200, 1)  # at most 200 frames

    for n in range(1, n_steps + 1):
        if MODEL == "advection_diffusion":
            u = step_advection_diffusion(u, c, nu, dx, dt)
        else:
            umax = np.max(np.abs(u))
            if umax < 1e-6:
                umax = 1e-6
            adv_dt = dx / umax
            diff_dt = dx**2 / (2 * nu)
            dt = 0.4 * min(adv_dt, diff_dt)
            u = step_burgers(u, nu, dx, dt)

        t += dt

        if n % k_save == 0:
            frames.append(u.copy())
            frame_times.append(t)

    fig, ax = plt.subplots(figsize=(8, 5))
    line, = ax.plot(x, frames[0])
    ax.set_xlim(0, L)
    ax.set_ylim(min(np.min(f) for f in frames) * 1.1,
                max(np.max(f) for f in frames) * 1.1)
    ax.set_xlabel("x (e.g. non-dimensional price)")
    ax.set_ylabel("u(x,t) (fluid height / liquidity density)")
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
