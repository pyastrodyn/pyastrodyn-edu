# %% [markdown]
# # Example problem 8.3: Splitting the plane change between the two impulses
#
# **Lecture 8, the combined maneuver.** Inspired by the worked examples of
# Vallado, *Fundamentals of Astrodynamics and Applications*; the statement
# and the numbers were written for this library.
#
# **Problem.** A Hohmann transfer goes from a circular orbit at 400 km
# altitude and 28.5 degrees inclination to the geostationary orbit. Find the
# total cost if the whole plane change is done at the apoapsis, if it is done
# at the periapsis, and with the best split between the two impulses.
#
# This is the example of the slide "Splitting the plane change between the
# two impulses" of Lecture 8.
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
altitude = 400.0                 # altitude of the low orbit, km (original: 400.0)
beta_deg = 28.5                  # total plane change, degrees (original: 28.5)
sidereal_day = ad.SIDEREAL_DAY   # rotation period of the Earth, s (original: ad.SIDEREAL_DAY)
R = ad.R_EARTH                   # equatorial radius of the Earth, km (original: ad.R_EARTH)
mu = ad.MU_EARTH                 # gravitational parameter, km^3/s^2 (original: ad.MU_EARTH)

# %% [markdown]
# ## 2. Solution with the library
#
# `hohmann_plane_change` gives the two impulses when the first one rotates
# the plane by beta1 and the second one by the rest. `optimal_plane_split`
# finds the cheapest beta1.

# %%
beta = np.radians(beta_deg)
r1 = R + altitude
r2 = ad.synchronous_radius(sidereal_day, mu)


def total_cost(beta1):
    dv1, dv2 = ad.hohmann_plane_change(r1, r2, beta1, beta - beta1, mu)
    return dv1 + dv2


beta1_optimal = ad.optimal_plane_split(r1, r2, beta, mu)
dv_all_at_apoapsis = total_cost(0.0)
dv_optimal = total_cost(beta1_optimal)
dv_all_at_periapsis = total_cost(beta)
saving = dv_all_at_apoapsis - dv_optimal

print(f"all at the apoapsis:   {dv_all_at_apoapsis:.3f} km/s")
print(f"optimal split:         {dv_optimal:.3f} km/s, with {np.degrees(beta1_optimal):.2f} deg at the first impulse")
print(f"all at the periapsis:  {dv_all_at_periapsis:.3f} km/s")
print(f"the split saves {1000 * saving:.0f} m/s")

# %% [markdown]
# ## 3. The same solution, step by step
#
# Four speeds enter: the two circular speeds, and the speeds at the two
# apses of the transfer orbit. Each impulse is a combined maneuver (law of
# cosines). The minimum is searched on a fine grid of beta1.

# %%
a_transfer = 0.5 * (r1 + r2)
v_c1 = np.sqrt(mu / r1)
v_periapsis = np.sqrt(mu * (2.0 / r1 - 1.0 / a_transfer))
v_apoapsis = np.sqrt(mu * (2.0 / r2 - 1.0 / a_transfer))
v_c2 = np.sqrt(mu / r2)

grid = np.linspace(0.0, beta, 20001)
first = np.sqrt(v_c1**2 + v_periapsis**2 - 2.0 * v_c1 * v_periapsis * np.cos(grid))
second = np.sqrt(v_apoapsis**2 + v_c2**2 - 2.0 * v_apoapsis * v_c2 * np.cos(beta - grid))
k = np.argmin(first + second)

print(f"grid search: beta1 = {np.degrees(grid[k]):.2f} deg, total = {(first + second)[k]:.3f} km/s")
assert np.isclose((first + second)[k], dv_optimal, rtol=1e-7)
assert abs(grid[k] - beta1_optimal) <= 2.0 * (grid[1] - grid[0])
print("Sections 2 and 3 agree.")

# %% [markdown]
# ## 4. Independent check: the slope at the optimum
#
# At the optimum a little more rotation at the first impulse costs there
# exactly what it saves at the second one: the two slopes are equal and
# opposite. (This holds when the optimum is inside the interval.)

# %%
step = 1e-6
slope_first = (ad.hohmann_plane_change(r1, r2, beta1_optimal + step, 0.0, mu)[0]
               - ad.hohmann_plane_change(r1, r2, beta1_optimal - step, 0.0, mu)[0]) / (2.0 * step)
slope_second = (ad.hohmann_plane_change(r1, r2, 0.0, beta - beta1_optimal + step, mu)[1]
                - ad.hohmann_plane_change(r1, r2, 0.0, beta - beta1_optimal - step, mu)[1]) / (2.0 * step)
print(f"slope of the first impulse {slope_first:.5f} km/s per rad, of the second {slope_second:.5f} km/s per rad")
if 0.0 < beta1_optimal < beta:
    assert np.isclose(slope_first, slope_second, rtol=1e-4)

# %% [markdown]
# ## 5. Figure
#
# Total cost against the rotation done at the first impulse. The curve is
# flat near the minimum and rises steeply toward the right: rotating the
# plane where the satellite is fast is expensive.

# %%
fig, ax = plt.subplots()
ax.plot(np.degrees(grid), first + second)
ax.plot(np.degrees(beta1_optimal), dv_optimal, "ko", label="optimal split")
ax.set_xlabel("rotation at the first impulse, degrees")
ax.set_ylabel("total velocity change, km/s")
ax.grid(True, alpha=0.3)
ax.legend()
plt.show()

# %% [markdown]
# ## 6. Comparison with the stored results
#
# The comparison applies only to the original data of section 1.

# %%
data = {"altitude": altitude, "beta": beta_deg, "sidereal_day": sidereal_day, "R": R, "mu": mu}
results = {"dv_all_at_apoapsis": dv_all_at_apoapsis, "beta1_optimal": np.degrees(beta1_optimal),
           "dv_optimal": dv_optimal, "dv_all_at_periapsis": dv_all_at_periapsis, "saving": saving}
validation.compare("L8-3", data, results)

# %% [markdown]
# ## Now try
#
# 1. Launch from Kourou: `beta_deg = 5.2`. Is the split worth it?
# 2. Launch from Baikonur: `beta_deg = 51.6`. How large is the best first
#    rotation now, and how much does it save?
# 3. Set `altitude = 20000.0`: the two orbits are closer. Why does the best
#    first rotation grow?
