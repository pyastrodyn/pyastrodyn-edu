# %% [markdown]
# # Example problem 7.9: Hohmann transfer from low Earth orbit to geostationary orbit
#
# **Coplanar transfers (Lecture 7).** Inspired by the
# worked examples of Curtis, *Orbital Mechanics for Engineering Students*;
# the statement and the numbers were written for this library.
#
# **Problem.** Find the two velocity changes, their sum and the transfer time
# of the Hohmann transfer from a circular orbit at 400 km altitude to the
# geostationary orbit, in the same plane.
#
# This is the example of the slide "Example: from low Earth orbit to the
# geostationary radius", of Lecture 7.
#
# This example exists as a notebook and as a script with the same content.
# How to use them: Step 11 of `docs/getting_started.md`.
#
# Units: km and s. In this idealised problem the data contain no angles: the
# two orbits are circular and in the same plane, so two radii describe them,
# and the velocity changes are the same wherever the first burn is made.
#
# In a real mission angles do matter: the point of the first burn fixes the
# point of arrival, half a revolution later; reaching a given geostationary
# longitude requires timing the first burn (phasing); and the low orbit is
# usually inclined, so a plane change is needed as well.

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
altitude_1 = 400.0                  # altitude of the initial circular orbit, km (original: 400.0)
rotation_period = ad.SIDEREAL_DAY   # rotation period of the Earth, s (original: ad.SIDEREAL_DAY)
R = ad.R_EARTH                      # equatorial radius of the Earth, km (original: ad.R_EARTH)
mu = ad.MU_EARTH                    # gravitational parameter of the Earth, km^3/s^2 (original: ad.MU_EARTH)

# %% [markdown]
# ## 2. Radii of the two circular orbits
#
# The initial radius is the radius of the Earth plus the altitude. The final
# orbit is geostationary: circular, with period equal to the rotation period
# of the Earth. Its radius follows from the period of a circular orbit,
# T = 2 pi sqrt(r^3 / mu), solved for r.

# %%
r1 = R + altitude_1
r2 = ad.synchronous_radius(rotation_period, mu)

print(f"r1 = {r1:.3f} km")
print(f"r2 = {r2:.3f} km   (altitude {r2 - R:.1f} km)")

# %% [markdown]
# ## 3. Solution with the library
#
# One call. The velocity changes are signed: positive means along the
# velocity (prograde).

# %%
dv1, dv2, tof = ad.hohmann(r1, r2, mu)
dv_total = abs(dv1) + abs(dv2)

print(f"dv1      = {dv1:.6f} km/s")
print(f"dv2      = {dv2:.6f} km/s")
print(f"dv_total = {dv_total:.6f} km/s")
print(f"transfer time = {tof / 3600.0:.4f} h")

# %% [markdown]
# ## 4. The same solution, step by step
#
# What `hohmann` does inside, written out with the vis-viva equation.
#
# The transfer orbit is the ellipse that touches both circles: one apse is
# on the initial orbit and the other on the final one, so its semi-major
# axis is a_t = (r1 + r2) / 2. Each burn is the difference between the speed
# on the ellipse and the speed on the circle, at the point where they touch.

# %%
a_t = 0.5 * (r1 + r2)                          # semi-major axis of the transfer ellipse

v_circular_1 = ad.circular_speed(r1, mu)       # speed on the initial orbit
v_transfer_1 = ad.visviva_speed(r1, a_t, mu)   # speed on the ellipse where it touches r1
v_transfer_2 = ad.visviva_speed(r2, a_t, mu)   # speed on the ellipse where it touches r2
v_circular_2 = ad.circular_speed(r2, mu)       # speed on the final orbit

dv1_steps = v_transfer_1 - v_circular_1        # first burn: enter the ellipse
dv2_steps = v_circular_2 - v_transfer_2        # second burn: make the orbit circular
tof_steps = 0.5 * ad.period(a_t, mu)           # half a revolution on the ellipse

print(f"a_t = {a_t:.3f} km")
print(f"speeds at r1: circle {v_circular_1:.6f}, ellipse {v_transfer_1:.6f} km/s")
print(f"speeds at r2: ellipse {v_transfer_2:.6f}, circle {v_circular_2:.6f} km/s")
print(f"dv1 = {dv1_steps:.6f} km/s, dv2 = {dv2_steps:.6f} km/s, time = {tof_steps / 3600.0:.4f} h")

assert np.isclose(dv1_steps, dv1) and np.isclose(dv2_steps, dv2) and np.isclose(tof_steps, tof)
print("Sections 3 and 4 agree.")

# %% [markdown]
# ## 5. Independent check: apply the burns to the state
#
# A different route, which uses no transfer formula. Start from a position
# and velocity on the initial orbit, add the first burn to the velocity, and
# ask which orbit results: its far apse must be on the final orbit. Then
# coast to that apse, add the second burn, and ask again: the orbit must be
# circular with radius r2.
#
# A burn is given by its components in the Hill basis H of the orbit
# (radial, transverse, normal); a prograde burn on a circular orbit is along
# the transverse direction.

# %%
# State on the initial orbit: circular, in the reference plane, at the node.
r_N, v_N = ad.coe2rv(r1, 0.0, 0.0, 0.0, 0.0, 0.0, mu)

# First burn, then the orbit that results.
v_N = ad.apply_impulse(r_N, v_N, np.array([0.0, dv1, 0.0]))
a, e, i, raan, argp, f = ad.rv2coe(r_N, v_N, mu)
print(f"after burn 1: periapsis {ad.periapsis_radius(a, e):.3f} km, "
      f"apoapsis {ad.apoapsis_radius(a, e):.3f} km")
# The far apse is the apoapsis when going outward, the periapsis when going
# inward.
far_apse = ad.apoapsis_radius(a, e) if r2 > r1 else ad.periapsis_radius(a, e)
assert np.isclose(far_apse, r2)

# Coast for the transfer time: half a revolution, to the far apse.
r_N, v_N = ad.propagate_kepler_rv(r_N, v_N, tof, mu)

# Second burn, then the orbit that results.
v_N = ad.apply_impulse(r_N, v_N, np.array([0.0, dv2, 0.0]))
a, e, i, raan, argp, f = ad.rv2coe(r_N, v_N, mu)
print(f"after burn 2: semi-major axis {a:.3f} km, eccentricity {e:.2e}")
assert np.isclose(a, r2) and e < 1e-8
print("The two burns lead to the final orbit.")

# %% [markdown]
# ## 6. Figure
#
# The two circular orbits and the transfer ellipse, in the plane of the
# orbits. The dots mark the two burns; only half of the ellipse is flown.

# %%
e_t = abs(r2 - r1) / (r2 + r1)                 # eccentricity of the transfer ellipse
argp_t = 0.0 if r2 > r1 else np.pi             # its periapsis is on the smaller orbit

fig, ax = ad.plot_orbit_plane(r1, 0.0, body_radius=R, label="initial orbit")
ad.plot_orbit_plane(r2, 0.0, ax=ax, label="final orbit")
ad.plot_orbit_plane(a_t, e_t, argp_t, ax=ax, linestyle="--", label="transfer ellipse")
ax.plot([r1, -r2], [0.0, 0.0], "k.", markersize=8)   # the two burns
ax.set_title("Hohmann transfer")
ax.legend(loc="upper right")
plt.show()

# %% [markdown]
# ## 7. Comparison with the stored results
#
# The comparison applies only to the original data of section 1.

# %%
data = {"altitude_1": altitude_1, "sidereal_day": rotation_period, "R": R, "mu": mu}
results = {"r2": r2, "dv1": dv1, "dv2": dv2, "dv_total": dv_total, "tof_hours": tof / 3600.0}
validation.compare("L7-9", data, results)

# %% [markdown]
# ## Now try
#
# 1. Set `altitude_1 = 800.0` in section 1 and run again. Does the total
#    velocity change go up or down? Why?
# 2. Start above the geostationary orbit: set `altitude_1 = 60000.0`. What
#    are the signs of the two burns, and where is the periapsis of the
#    transfer ellipse?
# 3. Read `hohmann` in `pyastrodyn_edu/maneuvers.py` and find the lines that
#    correspond to section 4.
# 4. The spacecraft must arrive at a given geostationary slot. By what angle
#    must the slot be ahead of the spacecraft at the first burn? (Hint: the
#    slot moves through 360 degrees in one rotation period, and the transfer
#    takes the time `tof`.)
