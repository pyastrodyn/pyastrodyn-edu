# %% [markdown]
# # Example problem 8.10: Relative motion, the Hill-Clohessy-Wiltshire equations against two Keplerian orbits
#
# **Lecture 8, the equations of relative motion.** Inspired by Clohessy and
# Wiltshire (1960) and by Alfriend et al., *Spacecraft Formation Flying*; the
# statement and the numbers were written for this library.
#
# **Problem.** A chief moves on a circular orbit. (a) A deputy starts at a
# radial offset, with the along-track velocity that keeps the offset
# constant: find its drift per revolution, with the closed-form solution and
# with two exact Keplerian orbits. (b) Repeat with the velocity that gives
# equal semimajor axes. (c) For a chief on an elliptic orbit, compare the
# linearized equations of relative motion with the two exact orbits after
# one revolution.
#
# This is the example of the slides "The circular chief: the
# Hill-Clohessy-Wiltshire equations" and "Reading the solution" of Lecture 8.
#
# This example exists as a notebook and as a script with the same content.
# How to use them: Step 11 of `docs/getting_started.md`.
#
# Units: km and s. The relative state is [x, y, z, x_dot, y_dot, z_dot] in
# the Hill base of the chief: x radial, y along the track, z along the
# angular momentum.

# %%
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

import pyastrodyn_edu as ad
from pyastrodyn_edu import validation

# %% [markdown]
# ## 1. Given data
#
# These are the numbers to play with. To return to the original problem,
# type the original values back (they are given in the comments) and run
# everything again.

# %%
mu = ad.MU_EARTH          # gravitational parameter, km^3/s^2 (original: ad.MU_EARTH)
a = 7000.0                # semimajor axis of the chief, km (original: 7000.0)
i = 51.6                  # inclination of the chief, deg (original: 51.6)
radial_offset = 1.0       # initial radial offset of the deputy, km (original: 1.0)
e_elliptic = 0.2          # eccentricity of the chief in part (c) (original: 0.2)
state_elliptic = [0.3, -0.5, 0.2, 1.0e-4, -2.0e-4, 1.5e-4]   # initial relative state in part (c), km and km/s
#                           (original: [0.3, -0.5, 0.2, 1.0e-4, -2.0e-4, 1.5e-4])

# %% [markdown]
# ## 2. Solution with the library: the circular chief
#
# With y_dot = -(3/2) n x the radial offset stays constant and the deputy
# drifts along the track: it is on a circular orbit of larger radius, and
# therefore slower. With y_dot = -2 n x the two semimajor axes are equal (to
# first order): the relative orbit closes.

# %%
n = np.sqrt(mu / a**3)
period = 2.0 * np.pi / n
x0 = radial_offset
hold = np.array([x0, 0.0, 0.0, 0.0, -1.5 * n * x0, 0.0])
closed = np.array([x0, 0.0, 0.0, 0.0, -2.0 * n * x0, 0.0])
after_hold = ad.hcw_propagate(hold, n, period)
after_closed = ad.hcw_propagate(closed, n, period)
drift_rate = ad.hcw_drift_rate(hold, n)

print(f"mean motion {n:.6e} rad/s, period {period / 60.0:.2f} min")
print(f"constant offset: drift rate {drift_rate * 1e3:.4f} m/s, {after_hold[1]:.4f} km per revolution "
      f"(-3 pi x0 = {-3.0 * np.pi * x0:.4f} km)")
print(f"equal semimajor axes: distance from the start after one revolution {np.linalg.norm(after_closed[:3] - closed[:3]):.2e} km")
assert np.isclose(after_hold[1], -3.0 * np.pi * x0)

# %% [markdown]
# ## 3. The same two cases with two exact Keplerian orbits
#
# Build the inertial state of the deputy from the relative state, propagate
# chief and deputy with Kepler's equation, and come back to the Hill base.
# The differences from section 2 are the terms neglected by the
# linearization: they are of second order in x0 / a.

# %%
r_c, v_c = ad.coe2rv(a, 0.0, np.radians(i), 0.0, 0.0, 0.0, mu)


def inertial_state_of_deputy(r_chief, v_chief, state):
    h = np.cross(r_chief, v_chief)
    e_r, e_h = r_chief / np.linalg.norm(r_chief), h / np.linalg.norm(h)
    C = np.vstack((e_r, np.cross(e_h, e_r), e_h))                 # rows: the Hill base in inertial components
    omega = h / np.linalg.norm(r_chief) ** 2                      # angular velocity of the Hill base
    rho = C.T @ state[:3]
    return r_chief + rho, v_chief + C.T @ state[3:] + np.cross(omega, rho)


def exact_after(r_chief, v_chief, state, t):
    r_d, v_d = inertial_state_of_deputy(r_chief, v_chief, state)
    r1, v1 = ad.propagate_kepler_rv(r_chief, v_chief, t, mu)
    r2, v2 = ad.propagate_kepler_rv(r_d, v_d, t, mu)
    return ad.relative_state_hill(r1, v1, r2, v2)


exact_hold = exact_after(r_c, v_c, hold, period)
exact_closed = exact_after(r_c, v_c, closed, period)
print(f"constant offset, exact: x = {exact_hold[0]:.5f} km, y = {exact_hold[1]:.4f} km "
      f"(linear: {after_hold[1]:.4f} km)")
print(f"equal semimajor axes, exact: y = {exact_closed[1] * 1e3:.2f} m after one revolution (linear: 0)")
assert np.isclose(exact_hold[1], after_hold[1], rtol=1e-3)

# %% [markdown]
# ## 4. The elliptic chief: the linearized equations of relative motion
#
# For an elliptic chief the coefficients of the linearized equations change
# with time: they contain r_c, the rate of the true anomaly and its
# derivative. Integrate them numerically and compare with the two exact
# orbits.

# %%
rc, vc = ad.coe2rv(a, e_elliptic, np.radians(i), 0.0, 0.0, 0.0, mu)
d0 = np.array(state_elliptic, float)


def rhs(t, y):
    r, v = ad.propagate_kepler_rv(rc, vc, t, mu)
    rr = np.linalg.norm(r)
    f_dot = np.linalg.norm(np.cross(r, v)) / rr**2
    f_ddot = -2.0 * f_dot * np.dot(r, v) / rr**2
    return ad.lerm_derivatives(y, rr, f_dot, f_ddot, mu)


linear = solve_ivp(rhs, (0.0, period), d0, rtol=1e-11, atol=1e-13).y[:, -1]
exact = exact_after(rc, vc, d0, period)
elliptic_error = np.linalg.norm(linear[:3] - exact[:3]) * 1e3
print(f"elliptic chief, after one revolution: linear {np.round(linear[:3], 4)} km")
print(f"                                      exact  {np.round(exact[:3], 4)} km  (difference {elliptic_error:.1f} m)")

# %% [markdown]
# ## 5. Independent check: the drift from the difference of the periods
#
# The deputy of part (a) is on a circular orbit of radius a + x0. Its mean
# motion differs by dn = -(3/2) n x0 / a: in one revolution it falls behind
# by a dn T = -3 pi x0.

# %%
dn = -1.5 * n * x0 / a
print(f"drift from the periods: {a * dn * period:.4f} km per revolution")
assert np.isclose(a * dn * period, after_hold[1])

# %% [markdown]
# ## 6. Figure
#
# The two relative orbits of parts (a) and (b), in the orbital plane of the
# chief, over three revolutions.

# %%
times = np.linspace(0.0, 3.0 * period, 600)
fig, ax = plt.subplots(figsize=(7.0, 3.6))
for state, name in ((hold, "constant offset: drift"), (closed, "equal semimajor axes: closed 2 x 1 ellipse")):
    path = np.array([ad.hcw_propagate(state, n, t) for t in times])
    ax.plot(path[:, 1], path[:, 0], label=name)
ax.plot(0.0, 0.0, "k+", markersize=10)
ax.invert_xaxis()                                             # along-track positive to the left, radial upward
ax.set_xlabel("along the track y, km")
ax.set_ylabel("radial x, km")
ax.legend(fontsize=8)
ax.grid(True, alpha=0.3)
fig.tight_layout()
plt.show()

# %% [markdown]
# ## 7. Comparison with the stored results
#
# The comparison applies only to the original data of section 1.

# %%
data = {"a": a, "i": i, "radial_offset": radial_offset, "e_elliptic": e_elliptic,
        "state_elliptic": state_elliptic, "mu": mu}
results = {"mean_motion": n, "drift_rate": drift_rate * 1e3, "drift_per_revolution": after_hold[1],
           "drift_exact": exact_hold[1], "radial_exact": exact_hold[0],
           "closed_orbit_return": float(np.linalg.norm(after_closed[:3] - closed[:3])),
           "closed_orbit_exact_drift": exact_closed[1], "elliptic_position_linear": linear[:3],
           "elliptic_position_exact": exact[:3], "elliptic_error": elliptic_error}
validation.compare("L8-10", data, results)

# %% [markdown]
# ## Now try
#
# 1. Make the radial offset 10 km, then 100 km. How does the difference
#    between the linear and the exact drift grow?
# 2. Start with a pure along-track offset, `[0, 1, 0, 0, 0, 0]`: what does
#    the deputy do? Why?
# 3. In part (c) set `e_elliptic = 0.0`: the linearized equations must give
#    the closed-form solution of section 2. Check it.
