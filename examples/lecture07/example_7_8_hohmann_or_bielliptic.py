# %% [markdown]
# # Example problem 7.8: Hohmann or bi-elliptic?
#
# **Coplanar transfers; the bi-elliptic transfer (Lecture 7).**
# Inspired by the worked examples of Curtis, *Orbital Mechanics for
# Engineering Students*; the statement and the numbers were written for this
# library.
#
# **Problem.** A spacecraft must go from a circular orbit of radius 6800 km
# to a coplanar circular orbit of radius 122400 km, 18 times larger. Compare
# the Hohmann transfer with the bi-elliptic transfer whose intermediate
# apogee is at 250000 km: velocity changes and transfer times.
#
# This example exists as a notebook and as a script with the same content.
# How to use them: Step 11 of `docs/getting_started.md`.
#
# Units: km and s. Velocity changes are signed: positive along the velocity
# (prograde), negative against it (retrograde).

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
r1 = 6800.0          # radius of the initial orbit, km (original: 6800.0)
r2 = 122400.0        # radius of the final orbit, km (original: 122400.0)
rb = 250000.0        # intermediate apogee of the bi-elliptic transfer, km (original: 250000.0)
mu = ad.MU_EARTH     # gravitational parameter, km^3/s^2 (original: ad.MU_EARTH)

# %% [markdown]
# ## 2. Solution with the library
#
# The Hohmann transfer uses two burns and one half ellipse (Example problem
# 7.9). The bi-elliptic transfer uses three burns and two half ellipses: it
# first goes out beyond the final orbit, to the distance rb, and comes back.

# %%
dv1, dv2, tof = ad.hohmann(r1, r2, mu)
hohmann_total = abs(dv1) + abs(dv2)

db1, db2, db3, tof_b = ad.bielliptic(r1, r2, rb, mu)
bielliptic_total = abs(db1) + abs(db2) + abs(db3)

print(f"Hohmann:     burns {dv1:+.6f}, {dv2:+.6f} km/s")
print(f"             total {hohmann_total:.6f} km/s, time {tof / 3600.0:.3f} h")
print(f"bi-elliptic: burns {db1:+.6f}, {db2:+.6f}, {db3:+.6f} km/s")
print(f"             total {bielliptic_total:.6f} km/s, time {tof_b / 3600.0:.3f} h")
print(f"the bi-elliptic transfer saves {1000.0 * (hohmann_total - bielliptic_total):.2f} m/s "
      f"and takes {tof_b / tof:.1f} times as long")

# %% [markdown]
# ## 3. The bi-elliptic transfer, step by step
#
# - First ellipse: from r1 out to rb, semi-major axis (r1 + rb) / 2.
# - Second ellipse: from rb back in to r2, semi-major axis (rb + r2) / 2.
#
# Each burn is the difference of the speeds after and before, at the point
# where it is made; the speeds come from the vis-viva equation. The third
# burn slows the spacecraft down onto the final circle: it is retrograde.

# %%
a_first = 0.5 * (r1 + rb)
a_second = 0.5 * (rb + r2)

db1_steps = ad.visviva_speed(r1, a_first, mu) - ad.circular_speed(r1, mu)        # leave the first circle
db2_steps = ad.visviva_speed(rb, a_second, mu) - ad.visviva_speed(rb, a_first, mu)   # at rb: raise the periapsis to r2
db3_steps = ad.circular_speed(r2, mu) - ad.visviva_speed(r2, a_second, mu)       # at r2: make the orbit circular
tof_b_steps = 0.5 * ad.period(a_first, mu) + 0.5 * ad.period(a_second, mu)       # two half ellipses

assert np.allclose([db1_steps, db2_steps, db3_steps, tof_b_steps], [db1, db2, db3, tof_b])
print("Sections 2 and 3 agree.")

# %% [markdown]
# ## 4. Independent check: fly the transfer
#
# Start on the first circle, apply each burn along the velocity, and coast
# by numerical integration for half a revolution of the orbit that results.
# After the third burn the spacecraft must be on the final circle.

# %%
r_N = np.array([r1, 0.0, 0.0])
v_N = np.array([0.0, ad.circular_speed(r1, mu), 0.0])
elapsed = 0.0
for burn, coast in ((db1, True), (db2, True), (db3, False)):
    v_N = v_N + burn * v_N / np.linalg.norm(v_N)            # a burn along the velocity
    if coast:
        a_now = ad.rv2coe(r_N, v_N, mu)[0]                  # the orbit after the burn
        half_period = 0.5 * ad.period(a_now, mu)
        r_all_N, v_all_N = ad.propagate_numerical(r_N, v_N, [half_period], mu)
        r_N, v_N = r_all_N[0], v_all_N[0]
        elapsed = elapsed + half_period
        print(f"after a coast of {half_period / 3600.0:.2f} h: distance {np.linalg.norm(r_N):.3f} km")

print(f"final distance {np.linalg.norm(r_N):.3f} km, final speed {np.linalg.norm(v_N):.6f} km/s")
assert np.isclose(np.linalg.norm(r_N), r2) and np.isclose(np.linalg.norm(v_N), ad.circular_speed(r2, mu))
assert np.isclose(elapsed, tof_b)
print("The three burns lead to the final orbit.")

# %% [markdown]
# ## 5. Figure: when does the bi-elliptic transfer win?
#
# The total velocity change of the two transfers, divided by the speed on
# the initial orbit, against the ratio r2 / r1. Below a ratio of about 11.94
# the Hohmann transfer is always cheaper; above about 15.58 any bi-elliptic
# transfer that goes beyond the final orbit is cheaper; in between it
# depends on rb.

# %%
ratios = np.linspace(2.0, 30.0, 300)
cost_hohmann, cost_bielliptic = ad.hohmann_vs_bielliptic(ratios, rb / r1)
cost_far = ad.hohmann_vs_bielliptic(ratios, 1.0e6)[1]       # rb very far away: the limit

fig, ax = plt.subplots()
ax.plot(ratios, cost_hohmann, label="Hohmann")
valid = ratios <= rb / r1                                   # rb must be beyond the final orbit
ax.plot(ratios[valid], cost_bielliptic[valid], "--", label=f"bi-elliptic, rb / r1 = {rb / r1:.0f}")
ax.plot(ratios, cost_far, ":", label="bi-elliptic, rb very large")
ax.axvline(11.94, color="k", linewidth=0.5)
ax.axvline(15.58, color="k", linewidth=0.5)
ax.plot(r2 / r1, hohmann_total / ad.circular_speed(r1, mu), "ko", label="this problem (Hohmann)")
ax.set_xlabel("r2 / r1")
ax.set_ylabel("total velocity change / initial circular speed")
ax.set_ylim(0.3, 0.6)
ax.grid(True, alpha=0.3)
ax.legend()
plt.show()

# %% [markdown]
# ## 6. Comparison with the stored results
#
# The comparison applies only to the original data of section 1.

# %%
data = {"r1": r1, "r2": r2, "rb": rb, "mu": mu}
results = {"hohmann_dv_total": hohmann_total, "hohmann_tof_hours": tof / 3600.0,
           "bielliptic_dv1": db1, "bielliptic_dv2": db2, "bielliptic_dv3": db3,
           "bielliptic_dv_total": bielliptic_total, "bielliptic_tof_hours": tof_b / 3600.0}
validation.compare("L7-8", data, results)

# %% [markdown]
# ## Now try
#
# 1. Set `r2 = 68000.0` (ratio 10). Which transfer is cheaper now?
# 2. With the original r2, increase `rb` to 1000000 km. How much more is
#    saved, and what does it cost in time?
# 3. A saving of some tens of m/s for a transfer several times longer: when
#    would you accept it?
