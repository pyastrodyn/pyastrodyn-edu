# %% [markdown]
# # Example problem 7.7: Two impulses between two arbitrary orbits
#
# **Lecture 7, coplanar and general transfers.** Inspired by the
# two-focus construction of the orbits through two points in Battin, *An
# Introduction to the Mathematics and Methods of Astrodynamics*; the
# statement and the numbers were written for this library.
#
# **Problem.** A spacecraft is on an orbit with a = 7000 km, e = 0.02,
# i = 30 deg, right ascension of the node 40 deg, argument of periapsis
# 20 deg. It must reach the orbit with a = 13000 km, e = 0.25, i = 45 deg,
# node at 60 deg, argument of periapsis 50 deg. The first impulse is given
# at the true anomaly of 10 deg on the first orbit, the second at the true
# anomaly of 100 deg on the second orbit. The transfer orbit is an ellipse
# through the two points: find the smallest semi-major axis it can have;
# then, for a semi-major axis 1.2 times larger and the second focus on the
# side of the centre of attraction, find the two impulses, their sum and
# the time of flight. How does the cost change with the semi-major axis and
# with the choice of the focus?
#
# This is the construction of the slide "Two impulses are enough between
# any two orbits" of Lecture 7.
#
# This example exists as a notebook and as a script with the same content.
# How to use them: Step 11 of `docs/getting_started.md`.
#
# Units: km and s. Angles are in radians inside the library and are converted
# to degrees to print them.

# %%
import matplotlib.pyplot as plt
import numpy as np

import pyastrodyn_edu as ad
from pyastrodyn_edu import validation

# %% [markdown]
# ## 1. Given data
#
# These are the numbers to play with. To return to the original problem,
# type the original values back (they are given in the comments) and run
# everything again.
#
# What is given: the two orbits, and the point of each orbit where the
# impulse is applied. What is free: the semi-major axis of the transfer
# ellipse, not smaller than a minimum (there is no maximum: the ellipse
# becomes longer and longer, towards a parabola), and which of the two
# ellipses with that semi-major axis is used.

# %%
# Initial orbit, and the point of the first impulse.
a_1 = 7000.0          # semi-major axis, km (original: 7000.0)
e_1 = 0.02            # eccentricity (original: 0.02)
i_1_deg = 30.0        # inclination, degrees (original: 30.0)
raan_1_deg = 40.0     # right ascension of the ascending node, degrees (original: 40.0)
argp_1_deg = 20.0     # argument of periapsis, degrees (original: 20.0)
f_1_deg = 10.0        # true anomaly of the first impulse, degrees (original: 10.0)

# Final orbit, and the point of the second impulse.
a_2 = 13000.0         # km (original: 13000.0)
e_2 = 0.25            # (original: 0.25)
i_2_deg = 45.0        # degrees (original: 45.0)
raan_2_deg = 60.0     # degrees (original: 60.0)
argp_2_deg = 50.0     # degrees (original: 50.0)
f_2_deg = 100.0       # true anomaly of the second impulse, degrees (original: 100.0)

# The free choices.
a_ratio = 1.2         # semi-major axis of the transfer ellipse / its minimum; at least 1 (original: 1.2)
focus = 1             # which ellipse: 0 or 1 (original: 1)

# Scan of the free parameter, for the figure and for the cheapest choice.
scan_from, scan_to, scan_points = 1.0, 3.0, 201   # (original: 1.0, 3.0, 201)

R = ad.R_EARTH        # equatorial radius of the Earth, km (original: ad.R_EARTH)
mu = ad.MU_EARTH      # gravitational parameter, km^3/s^2 (original: ad.MU_EARTH)

# %% [markdown]
# ## 2. Solution with the library
#
# `coe2rv` gives position and velocity at the two points.
# `two_impulse_transfer` gives the two impulses, the time of flight and the
# eccentricity of the transfer ellipse.

# %%
r1_N, v1_N = ad.coe2rv(a_1, e_1, np.radians(i_1_deg), np.radians(raan_1_deg), np.radians(argp_1_deg), np.radians(f_1_deg), mu)
r2_N, v2_N = ad.coe2rv(a_2, e_2, np.radians(i_2_deg), np.radians(raan_2_deg), np.radians(argp_2_deg), np.radians(f_2_deg), mu)
r1, r2 = np.linalg.norm(r1_N), np.linalg.norm(r2_N)
c = np.linalg.norm(r2_N - r1_N)                       # chord
angle_at_centre = np.arccos(r1_N @ r2_N / (r1 * r2))

a_min = 0.25 * (r1 + r2 + c)
a = a_ratio * a_min
dv1_N, dv2_N, tof, e = ad.two_impulse_transfer(r1_N, v1_N, r2_N, v2_N, a, mu, focus)
dv1, dv2 = np.linalg.norm(dv1_N), np.linalg.norm(dv2_N)

print(f"r1 = {r1:.1f} km, r2 = {r2:.1f} km, chord = {c:.1f} km, angle between them at the centre = {np.degrees(angle_at_centre):.1f} deg")
print(f"smallest semi-major axis of the transfer: {a_min:.1f} km; chosen: {a:.1f} km")
print(f"transfer ellipse: e = {e:.4f}, periapsis radius = {a * (1 - e):.1f} km")
print(f"first impulse  (basis N): {np.round(dv1_N, 4)} km/s, magnitude {dv1:.4f} km/s")
print(f"second impulse (basis N): {np.round(dv2_N, 4)} km/s, magnitude {dv2:.4f} km/s")
print(f"total: {dv1 + dv2:.4f} km/s; time of flight: {tof / 60:.1f} min")

# %% [markdown]
# ## 3. The same solution, step by step
#
# **The second focus.** A point is on an ellipse if its distances from the
# two foci add up to 2a. One focus is the centre of attraction O. The second
# focus is then at the distance 2a - r1 from the first point and 2a - r2
# from the second: it is where two circles meet. They meet only if the sum
# of their radii is at least the chord, which gives the minimum of a.

# %%
radius_1, radius_2 = 2 * a - r1, 2 * a - r2
along_N = (r2_N - r1_N) / c                           # along the chord
normal_N = np.cross(r1_N, r2_N) / np.linalg.norm(np.cross(r1_N, r2_N))
across_N = np.cross(normal_N, along_N)                # in the plane, towards O
x = (radius_1**2 - radius_2**2 + c**2) / (2 * c)
y = np.sqrt(radius_1**2 - x**2)
foci_N = (r1_N + x * along_N - y * across_N,          # 0: on the side away from O
          r1_N + x * along_N + y * across_N)          # 1: on the side of O
focus_N = foci_N[focus]
assert np.allclose(foci_N, ad.vacant_foci(r1_N, r2_N, a))
print("second focus (basis N):", np.round(focus_N, 1), "km")

# %% [markdown]
# **The ellipse and its velocities.** The eccentricity vector points from O
# away from the second focus, with magnitude (distance of the foci) / 2a.
# The angular momentum has magnitude sqrt(mu p) and is normal to the plane
# of O and the two points. The velocity follows from the definition of the
# eccentricity vector: v = (mu / h) h_hat x (e + r_hat).

# %%
e_N = -focus_N / (2 * a)
p = a * (1 - e_N @ e_N)
h = np.sqrt(mu * p)
vt1_N = (mu / h) * np.cross(normal_N, e_N + r1_N / r1)   # on the transfer, at point 1
vt2_N = (mu / h) * np.cross(normal_N, e_N + r2_N / r2)   # on the transfer, at point 2

dv1_steps_N = vt1_N - v1_N
dv2_steps_N = v2_N - vt2_N
assert np.allclose(dv1_steps_N, dv1_N) and np.allclose(dv2_steps_N, dv2_N)
print("speed on the transfer at point 1:", round(np.linalg.norm(vt1_N), 4), "km/s; from the vis-viva equation:",
      round(ad.visviva_speed(r1, a, mu), 4))
print("Sections 2 and 3 agree.")

# %% [markdown]
# ## 4. Independent check: fly the transfer
#
# Apply the first impulse, let the spacecraft coast for the time of flight,
# apply the second impulse: the orbital elements must be those of the final
# orbit, with the true anomaly of the second point.

# %%
r_N, v_N = ad.propagate_kepler_rv(r1_N, v1_N + dv1_N, tof, mu)
print("distance from the second point at arrival:", f"{np.linalg.norm(r_N - r2_N):.1e}", "km")
after = ad.rv2coe(r_N, v_N + dv2_N, mu)
print("elements after the second impulse:")
print(f"  a = {after[0]:.3f} km, e = {after[1]:.5f}, i = {np.degrees(after[2]):.3f} deg, "
      f"node = {np.degrees(after[3]):.3f} deg, argument of periapsis = {np.degrees(after[4]):.3f} deg, "
      f"f = {np.degrees(after[5]):.3f} deg")
assert np.allclose(r_N, r2_N, atol=1e-6)
assert np.allclose(after[:2], [a_2, e_2]) and np.allclose(np.degrees(after[2:]), [i_2_deg, raan_2_deg, argp_2_deg, f_2_deg])

# Does the spacecraft pass through the periapsis of the transfer ellipse?
# Only then the periapsis radius must be compared with the radius of the Earth.
f_start = ad.rv2coe(r1_N, v1_N + dv1_N, mu)[5]
f_end = ad.rv2coe(r_N, v_N, mu)[5]
passes_periapsis = np.mod(f_end - f_start, 2 * np.pi) > np.mod(-f_start, 2 * np.pi)
print(f"on the transfer: from f = {np.degrees(f_start):.1f} deg to f = {np.degrees(f_end):.1f} deg;",
      "passes the periapsis" if passes_periapsis else "does not pass the periapsis",
      f"(periapsis altitude {a * (1 - e) - R:.0f} km)")

# %% [markdown]
# ## 5. Figures
#
# **Left: the construction,** in the plane of the transfer. The two circles
# about the two points meet at the two possible second foci.
#
# **Right: the cost against the free parameter,** for the two ellipses. For
# the minimum semi-major axis the two ellipses are the same.

# %%
ratios = np.linspace(scan_from, scan_to, scan_points)
cost = np.array([[sum(np.linalg.norm(dv) for dv in ad.two_impulse_transfer(r1_N, v1_N, r2_N, v2_N, k * a_min, mu, which)[:2])
                  for k in ratios] for which in (0, 1)])
best = np.unravel_index(np.argmin(cost), cost.shape)
best_focus, best_ratio, best_dv_total = int(best[0]), ratios[best[1]], cost[best]
print(f"cheapest in the scan: focus {best_focus}, a = {best_ratio:.2f} a_min, total {best_dv_total:.4f} km/s")

# Coordinates in the plane of the transfer: x along r1, y at 90 degrees, towards r2.
x_N = r1_N / r1
y_N = np.cross(normal_N, x_N)
flat = lambda v_N: np.array([v_N @ x_N, v_N @ y_N])           # noqa: E731
angle = np.linspace(0.0, 2 * np.pi, 400)

fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4.8))
P1, P2 = flat(r1_N), flat(r2_N)
for centre, radius, colour in ((P1, radius_1, "tab:blue"), (P2, radius_2, "tab:red")):
    ax.plot(centre[0] + radius * np.cos(angle), centre[1] + radius * np.sin(angle), color=colour, linestyle=":", linewidth=1)
# The transfer ellipse, drawn from its eccentricity vector.
e_flat = flat(e_N)
theta = angle + np.arctan2(e_flat[1], e_flat[0])
radius = p / (1 + np.linalg.norm(e_flat) * np.cos(angle))
ax.plot(radius * np.cos(theta), radius * np.sin(theta), color="k", linewidth=1.2, label="transfer ellipse")
ax.plot([0, P1[0]], [0, P1[1]], color="tab:blue")
ax.plot([0, P2[0]], [0, P2[1]], color="tab:red")
ax.plot(0, 0, "ko")
ax.annotate("O", (0, 0), textcoords="offset points", xytext=(6, -12))
for point, name in ((P1, "P1"), (P2, "P2")):
    ax.plot(*point, "ko", markersize=4)
    ax.annotate(name, point, textcoords="offset points", xytext=(6, 6))
for which, marker in ((0, "s"), (1, "*")):
    F = flat(foci_N[which])
    ax.plot(*F, marker, color="tab:green", markersize=9 if which == focus else 6,
            markerfacecolor="tab:green" if which == focus else "none", label=f"second focus {which}")
ax.set_aspect("equal")
ax.set_xlabel("km")
ax.set_ylabel("km")
ax.legend(loc="upper right", fontsize=8)
ax.grid(True, alpha=0.3)

for which, style in ((0, "--"), (1, "-")):
    bx.plot(ratios, cost[which], style, label=f"focus {which}")
bx.plot(a_ratio, dv1 + dv2, "ko", label="this example")
bx.set_xlabel("semi-major axis of the transfer / its minimum")
bx.set_ylabel("sum of the two impulses, km/s")
bx.grid(True, alpha=0.3)
bx.legend()
plt.show()

# %% [markdown]
# ## 6. Comparison with the stored results
#
# The comparison applies only to the original data of section 1.

# %%
data = {"a_1": a_1, "e_1": e_1, "i_1": i_1_deg, "raan_1": raan_1_deg, "argp_1": argp_1_deg, "f_1": f_1_deg,
        "a_2": a_2, "e_2": e_2, "i_2": i_2_deg, "raan_2": raan_2_deg, "argp_2": argp_2_deg, "f_2": f_2_deg,
        "a_ratio": a_ratio, "focus": focus, "scan_from": scan_from, "scan_to": scan_to, "scan_points": scan_points,
        "mu": mu}
results = {"r1": r1, "r2": r2, "angle_at_centre": np.degrees(angle_at_centre), "a_min": a_min, "a": a,
           "focus_N": focus_N, "e": e, "r_periapsis": a * (1 - e), "dv1_N": dv1_N, "dv2_N": dv2_N,
           "dv1": dv1, "dv2": dv2, "dv_total": dv1 + dv2, "tof_minutes": tof / 60,
           "best_ratio": best_ratio, "best_focus": best_focus, "best_dv_total": best_dv_total}
validation.compare("L7-7", data, results)

# %% [markdown]
# ## Now try
#
# 1. Set `focus = 0`. The time of flight and the cost grow: why? Look at
#    the left figure, and at where the spacecraft goes.
# 2. Set `a_ratio = 1.0`. The two foci coincide, on the chord. This is the
#    minimum-energy transfer of the Lambert problem (Lecture 9).
# 3. Keep the two orbits and move the two points: change `f_1_deg` and
#    `f_2_deg`. Can you find a pair of points that costs less than 4 km/s?
# 4. Make the two orbits circular and coplanar, with the two points 180
#    degrees apart (the function refuses exactly 180: try 179.9). Compare
#    the cheapest transfer with `ad.hohmann`.
