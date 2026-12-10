# %% [markdown]
# # Example problem 8.8: Repositioning a geostationary satellite
#
# **Lecture 8, phasing maneuvers.** Inspired by the worked examples of Soop,
# *Handbook of Geostationary Orbits*; the statement and the numbers were
# written for this library.
#
# **Problem.** (a) A geostationary satellite receives a prograde impulse of 1
# m/s: find the change of the semi-major axis and the drift in longitude. (b)
# The satellite must move by 30 degrees toward the east in 30 days: find the
# two impulses and the change of the orbit. (c) Find the total cost if the
# move must take 10 days.
#
# This is the example of the slide "Example: repositioning a geostationary
# satellite" of Lecture 8.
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
dv_test = 0.001                  # test impulse, prograde, km/s (original: 0.001)
shift_deg = 30.0                 # move toward the east, degrees (original: 30.0)
days = 30.0                      # time allowed, days (original: 30.0)
days_fast = 10.0                 # shorter time allowed, days (original: 10.0)
sidereal_day = ad.SIDEREAL_DAY   # rotation period of the Earth, s (original: ad.SIDEREAL_DAY)
mu = ad.MU_EARTH                 # gravitational parameter, km^3/s^2 (original: ad.MU_EARTH)

# %% [markdown]
# ## 2. Solution with the library
#
# `drift_rate(dv, a)` is the change of the mean motion after a small
# tangential impulse: -3 dv / a. A positive (prograde) impulse raises the
# orbit, the satellite becomes slower than the Earth and drifts toward the
# west.

# %%
day = 86400.0
a = ad.synchronous_radius(sidereal_day, mu)
v_geo = ad.circular_speed(a, mu)
n = ad.mean_motion(a, mu)
print(f"geostationary orbit: a = {a:.1f} km, v = {v_geo:.4f} km/s, n = {np.degrees(n) * day:.2f} deg per day")

# (a) The test impulse.
a_change_test = 2.0 * a * dv_test / v_geo
drift_test = np.degrees(ad.drift_rate(dv_test, a)) * day              # degrees per day, positive toward the east
print(f"(a) {1000 * dv_test:g} m/s prograde: orbit raised by {a_change_test:.1f} km, drift {drift_test:.3f} deg per day")

# (b) The move: a drift toward the east needs a retrograde impulse.
rate = np.radians(shift_deg) / (days * day)                           # rad/s, toward the east
dv_each = rate * a / 3.0                                              # magnitude of each impulse
a_change = -2.0 * a * dv_each / v_geo
dv_total = 2.0 * dv_each
print(f"(b) {shift_deg:g} deg in {days:g} days: {1000 * dv_each:.2f} m/s retrograde, then the same prograde; "
      f"orbit lowered by {-a_change:.0f} km; total {1000 * dv_total:.1f} m/s")

# (c) The same move in less time.
dv_total_fast = 2.0 * np.radians(shift_deg) / (days_fast * day) * a / 3.0
print(f"(c) in {days_fast:g} days: total {1000 * dv_total_fast:.0f} m/s")
assert np.isclose(np.degrees(ad.drift_rate(-dv_each, a)) * day * days, shift_deg)

# %% [markdown]
# ## 3. The same solution, step by step
#
# 1. Vis-viva equation, differentiated at constant radius: da = 2 a dv / v.
# 2. Kepler's third law, differentiated: dn / n = -(3/2) da / a.
# 3. Together: dn = -3 n dv / v = -3 dv / a, since v = n a.

# %%
da_steps = 2.0 * a * dv_test / v_geo
dn_steps = -1.5 * n * da_steps / a
assert np.isclose(da_steps, a_change_test) and np.isclose(np.degrees(dn_steps) * day, drift_test)
print("Sections 2 and 3 agree.")

# %% [markdown]
# ## 4. Independent check: the exact orbit after the impulse
#
# Apply the impulse to the state and compute the new orbit exactly. The
# formulas above are of first order: for these small impulses the
# difference is tiny.

# %%
r_N, v_N = ad.coe2rv(a, 0.0, 0.0, 0.0, 0.0, 0.0, mu)


def exact_drift(dv):
    a_new = ad.rv2coe(r_N, ad.apply_impulse(r_N, v_N, np.array([0.0, dv, 0.0])), mu)[0]
    return a_new - a, np.degrees(ad.mean_motion(a_new, mu) - n) * day


da_exact, drift_exact = exact_drift(-dv_each)
print(f"exact: orbit lowered by {-da_exact:.2f} km (first order: {-a_change:.2f} km)")
print(f"exact: {drift_exact * days:.3f} deg in {days:g} days (requested: {shift_deg:g} deg)")
assert np.isclose(drift_exact * days, shift_deg, rtol=5e-3)

# %% [markdown]
# ## 5. Figure
#
# Total cost of the move against the time allowed: again, time is traded
# against velocity change.

# %%
time_allowed = np.linspace(2.0, 60.0, 200)
fig, ax = plt.subplots()
for shift in (10.0, shift_deg, 90.0):
    ax.plot(time_allowed, 1000 * 2.0 * np.radians(shift) / (time_allowed * day) * a / 3.0, label=f"{shift:g} deg")
ax.plot([days, days_fast], [1000 * dv_total, 1000 * dv_total_fast], "ko")
ax.set_ylim(0.0, 60.0)
ax.set_xlabel("time allowed, days")
ax.set_ylabel("total velocity change, m/s")
ax.grid(True, alpha=0.3)
ax.legend(title="move in longitude")
plt.show()

# %% [markdown]
# ## 6. Comparison with the stored results
#
# The comparison applies only to the original data of section 1.

# %%
data = {"dv_test": dv_test, "shift": shift_deg, "days": days, "days_fast": days_fast,
        "sidereal_day": sidereal_day, "mu": mu}
results = {"v_geostationary": v_geo, "mean_motion_deg_per_day": np.degrees(n) * day,
           "a_change_test": a_change_test, "drift_test_deg_per_day": drift_test, "dv_each": dv_each,
           "a_change": a_change, "dv_total": dv_total, "dv_total_fast": dv_total_fast}
validation.compare("L8-8", data, results)

# %% [markdown]
# ## Now try
#
# 1. Move the satellite toward the west: `shift_deg = -30.0`. Which signs
#    change?
# 2. A satellite at the end of its life is raised by 300 km. Which impulse
#    is needed, and how fast does it drift afterwards?
# 3. The drift orbit is slightly elliptic after one impulse. Use `rv2coe`
#    to find its eccentricity for part (b).
