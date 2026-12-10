# %% [markdown]
# # Example problem 8.1: Moving the node: where to burn, and the cost
#
# **Lecture 8, changes of the orbital plane.** Inspired by the worked
# examples of Vallado, *Fundamentals of Astrodynamics and Applications*; the
# statement and the numbers were written for this library.
#
# **Problem.** A satellite is on a circular orbit at 400 km altitude with an
# inclination of 51.6 degrees. The ascending node must move by 10 degrees,
# and the inclination must stay the same. Find the angle between the old and
# the new plane, the argument of latitude of the maneuver point, and the
# velocity change.
#
# This is the example of the slide "Inclination or node? Where to burn along
# the orbit" of Lecture 8.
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
altitude = 400.0       # altitude of the circular orbit, km (original: 400.0)
i_deg = 51.6           # inclination, degrees (original: 51.6)
delta_raan_deg = 10.0  # change of the node, degrees (original: 10.0)
R = ad.R_EARTH         # equatorial radius of the Earth, km (original: ad.R_EARTH)
mu = ad.MU_EARTH       # gravitational parameter, km^3/s^2 (original: ad.MU_EARTH)

# %% [markdown]
# ## 2. Solution with the library
#
# `node_change` gives the angle between the two planes and the maneuver
# point; `plane_change_dv` gives the cost of rotating the velocity.

# %%
i = np.radians(i_deg)
delta_raan = np.radians(delta_raan_deg)
r = R + altitude
v_circular = ad.circular_speed(r, mu)

beta, u = ad.node_change(i, delta_raan)
dv = ad.plane_change_dv(v_circular, beta)

print(f"angle between the planes: beta = {np.degrees(beta):.3f} deg")
print(f"maneuver point: argument of latitude u = {np.degrees(u):.2f} deg (or {np.degrees(u) + 180.0:.2f} deg)")
print(f"circular speed = {v_circular:.4f} km/s, velocity change = {dv:.4f} km/s")

# %% [markdown]
# ## 3. The same solution, step by step
#
# **Angle between the planes.** The unit vector of the angular momentum,
# in ECI components, is (sin i sin raan, -sin i cos raan, cos i). The angle
# between two planes is the angle between their two unit vectors.
#
# **Maneuver point.** A single impulse can change the plane only at a point
# that belongs to both planes: on the line of intersection, which is
# perpendicular to both unit vectors.

# %%
def h_unit(i, raan):
    return np.array([np.sin(i) * np.sin(raan), -np.sin(i) * np.cos(raan), np.cos(i)])


h_old = h_unit(i, 0.0)                       # the old node is taken as the reference direction
h_new = h_unit(i, delta_raan)
beta_steps = np.arccos(np.dot(h_old, h_new))

line = np.cross(h_old, h_new)                # direction of the intersection of the two planes
line = line / np.linalg.norm(line)
if line[2] < 0.0:
    line = -line                             # choose the point in the northern hemisphere
node = np.array([1.0, 0.0, 0.0])             # direction of the old ascending node
u_steps = np.arctan2(np.dot(np.cross(node, line), h_old), np.dot(node, line))
dv_steps = 2.0 * v_circular * np.sin(0.5 * beta_steps)

print(f"beta = {np.degrees(beta_steps):.3f} deg, u = {np.degrees(u_steps):.2f} deg, dv = {dv_steps:.4f} km/s")
assert np.isclose(beta_steps, beta) and np.isclose(dv_steps, dv)
if 0.0 < delta_raan < np.pi:
    assert np.isclose(u_steps, u)
print("Sections 2 and 3 agree.")

# %% [markdown]
# ## 4. Independent check: apply the impulse to the state
#
# Build the state at the maneuver point, rotate the velocity into the new
# plane without changing its length, and compute the elements of the new
# orbit.

# %%
r_N, v_N = ad.coe2rv(r, 0.0, i, 0.0, 0.0, u, mu)            # on a circular orbit f counts from the node
v_new_N = np.cross(h_new, r_N)
v_new_N = v_new_N * np.linalg.norm(v_N) / np.linalg.norm(v_new_N)

a_new, e_new, i_new, raan_new, *_ = ad.rv2coe(r_N, v_new_N, mu)
print(f"velocity change from the two vectors = {np.linalg.norm(v_new_N - v_N):.4f} km/s")
print(f"new orbit: i = {np.degrees(i_new):.3f} deg, node moved by {np.degrees(raan_new):.3f} deg")
assert np.isclose(np.linalg.norm(v_new_N - v_N), dv)
assert np.isclose(i_new, i) and np.isclose(np.mod(raan_new - delta_raan + np.pi, 2 * np.pi), np.pi)

# %% [markdown]
# ## 5. Figure
#
# The cost of moving the node, for several inclinations. The dashed line is
# the cost of rotating the plane by the same angle: at low inclination a
# change of the node is a small rotation of the plane.

# %%
change = np.radians(np.linspace(0.0, 90.0, 181))
fig, ax = plt.subplots()
for inclination in (10.0, 30.0, i_deg, 90.0):
    angle, _ = ad.node_change(np.radians(inclination), change)
    ax.plot(np.degrees(change), ad.plane_change_dv(v_circular, angle), label=f"i = {inclination:g} deg")
ax.plot(np.degrees(change), ad.plane_change_dv(v_circular, change), "k--", linewidth=0.8, label="beta = change of the node")
ax.plot(delta_raan_deg, dv, "ko")
ax.set_xlabel("change of the node, degrees")
ax.set_ylabel("velocity change, km/s")
ax.grid(True, alpha=0.3)
ax.legend()
plt.show()

# %% [markdown]
# ## 6. Comparison with the stored results
#
# The comparison applies only to the original data of section 1.

# %%
data = {"altitude": altitude, "i": i_deg, "delta_raan": delta_raan_deg, "R": R, "mu": mu}
results = {"beta": np.degrees(beta), "u": np.degrees(u), "v_circular": v_circular, "dv": dv}
validation.compare("L8-1", data, results)

# %% [markdown]
# ## Now try
#
# 1. Make the change of the node small, `delta_raan_deg = 0.1`. Where is
#    the maneuver point? Compare with the rule "burn at the maximum latitude".
# 2. Set `i_deg = 90.0`. Why is beta now equal to the change of the node?
# 3. The same change of the node at 20000 km altitude: how does the cost
#    change, and why?
