# %% [markdown]
# # Example problem 8.4: A large plane change: go far first
#
# **Lecture 8, changes of the orbital plane.** Inspired by the worked
# examples of Vallado, *Fundamentals of Astrodynamics and Applications*; the
# statement and the numbers were written for this library.
#
# **Problem.** The plane of a circular orbit at 400 km altitude must rotate
# by 60 degrees. Compare the single impulse with three impulses: raise the
# apoapsis to the geostationary radius, rotate the plane there, come back and
# circularise. Find also the two angles that separate the three regimes of
# this maneuver.
#
# This is the example of the slide "Large plane changes: go far first" of
# Lecture 8.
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

# %%
altitude = 400.0                 # altitude of the circular orbit, km (original: 400.0)
beta_deg = 60.0                  # plane change, degrees (original: 60.0)
sidereal_day = ad.SIDEREAL_DAY   # rotation period of the Earth, s (original: ad.SIDEREAL_DAY)
R = ad.R_EARTH                   # equatorial radius of the Earth, km (original: ad.R_EARTH)
mu = ad.MU_EARTH                 # gravitational parameter, km^3/s^2 (original: ad.MU_EARTH)

# %% [markdown]
# ## 2. Solution with the library
#
# `bielliptic_plane_change(rb / r, beta)` gives the total cost of the three
# impulses divided by the circular speed.

# %%
beta = np.radians(beta_deg)
r = R + altitude
rb = ad.synchronous_radius(sidereal_day, mu)       # radius where the plane is rotated
v = ad.circular_speed(r, mu)
rb_ratio = rb / r

dv_single = ad.plane_change_dv(v, beta)
dv_three = v * ad.bielliptic_plane_change(rb_ratio, beta)
dv_limit = v * 2.0 * (np.sqrt(2.0) - 1.0)          # rotation done infinitely far away

print(f"one impulse:                       {dv_single:.2f} km/s")
print(f"three impulses, rb / r = {rb_ratio:.2f}:     {dv_three:.2f} km/s")
print(f"limit for rb going to infinity:    {dv_limit:.2f} km/s")

# The two thresholds: sin(beta / 2) = 1/3 and sin(beta / 2) = 1/2.
threshold_low = 2.0 * np.arcsin(1.0 / 3.0)
threshold_high = 2.0 * np.arcsin(1.0 / 2.0)
print(f"thresholds: {np.degrees(threshold_low):.2f} deg and {np.degrees(threshold_high):.2f} deg")

# %% [markdown]
# ## 3. The same solution, step by step
#
# 1. Prograde impulse at r: the opposite apse rises to rb.
# 2. At rb the satellite is slow: rotate its velocity by beta.
# 3. Back at r: retrograde impulse, equal to the first one, to circularise.

# %%
dv_up = ad.apse_change_dv(r, r, rb, mu)                       # impulse 1 (impulse 3 is equal and opposite)
v_far = ad.visviva_speed(rb, 0.5 * (r + rb), mu)              # speed at the apoapsis
dv_rotation = ad.plane_change_dv(v_far, beta)                 # impulse 2
dv_three_steps = 2.0 * dv_up + dv_rotation

print(f"impulses: {dv_up:.3f} + {dv_rotation:.3f} + {dv_up:.3f} = {dv_three_steps:.3f} km/s")
assert np.isclose(dv_three_steps, dv_three)
print("Sections 2 and 3 agree.")

# %% [markdown]
# ## 4. Independent check: the thresholds, numerically
#
# Below the first threshold the cost increases as soon as rb leaves r.
# Above the second one the cost keeps decreasing however far rb goes.

# %%
def slope_at_start(angle):
    return (ad.bielliptic_plane_change(1.0 + 1e-6, angle) - ad.bielliptic_plane_change(1.0, angle)) / 1e-6


small = np.radians(0.01)
assert slope_at_start(threshold_low - small) > 0.0 > slope_at_start(threshold_low + small)
limit = 2.0 * (np.sqrt(2.0) - 1.0)
assert ad.bielliptic_plane_change(1e6, threshold_high + small) > limit > ad.bielliptic_plane_change(1e6, threshold_high - small)
print("Both thresholds are confirmed numerically.")

# %% [markdown]
# ## 5. Figure
#
# Total cost, divided by the circular speed, against rb / r. The dots are
# the single impulse (rb = r).

# %%
ratio = np.logspace(0.0, 2.0, 300)
fig, ax = plt.subplots()
for angle in (30.0, 45.0, beta_deg, 90.0):
    line, = ax.semilogx(ratio, ad.bielliptic_plane_change(ratio, np.radians(angle)), label=f"beta = {angle:g} deg")
    ax.plot(1.0, 2.0 * np.sin(np.radians(angle) / 2.0), "o", color=line.get_color())
ax.axhline(2.0 * (np.sqrt(2.0) - 1.0), color="k", linestyle="--", linewidth=0.8, label="limit")
ax.set_xlabel("rb / r")
ax.set_ylabel("total velocity change / circular speed")
ax.grid(True, alpha=0.3)
ax.legend()
plt.show()

# %% [markdown]
# ## 6. Comparison with the stored results
#
# The comparison applies only to the original data of section 1.

# %%
data = {"altitude": altitude, "beta": beta_deg, "sidereal_day": sidereal_day, "R": R, "mu": mu}
results = {"dv_single": dv_single, "rb_ratio": rb_ratio, "dv_three": dv_three, "dv_limit": dv_limit,
           "threshold_low": np.degrees(threshold_low), "threshold_high": np.degrees(threshold_high)}
validation.compare("L8-4", data, results)

# %% [markdown]
# ## Now try
#
# 1. Set `beta_deg = 45.0`: from the figure, which rb / r is the cheapest?
#    Check it with `ad.bielliptic_plane_change`.
# 2. Set `beta_deg = 30.0`: is going far ever useful?
# 3. The transfer takes time. How long do the two half-ellipses to the
#    geostationary radius and back take? Use `ad.period`.
