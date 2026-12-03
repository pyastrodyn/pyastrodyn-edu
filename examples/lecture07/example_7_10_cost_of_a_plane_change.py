# %% [markdown]
# # Example problem 7.10: Why changing the plane is expensive
#
# **Lecture 7, changes of the orbital plane.** Inspired by the worked
# examples of Curtis, *Orbital Mechanics for Engineering Students*; the
# statement and the numbers were written for this library.
#
# **Problem.** For a circular orbit at 400 km altitude find the cost of a
# pure plane change of 1, 5, 10, 28.5, 60 and 90 degrees, as a fraction of
# the speed and in km/s. Compare with the cost of raising the same orbit to
# the geostationary radius: to which plane change is it equal? Find the cost
# of one degree on the low orbit, on the geostationary orbit, and at the
# apoapsis of the transfer orbit between them.
#
# This is the example of the slide "Why changing the plane is expensive" of
# Lecture 7.
#
# The orbit of the table: circular, at 400 km of altitude above the
# equatorial radius of the Earth (r = 6778.137 km, speed 7.669 km/s).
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
altitude = 400.0                                              # altitude of the circular orbit, km (original: 400.0)
beta_table_deg = np.array([1.0, 5.0, 10.0, 28.5, 60.0, 90.0])  # plane changes, degrees (original: 1, 5, 10, 28.5, 60, 90)
sidereal_day = ad.SIDEREAL_DAY                                # rotation period of the Earth, s (original: ad.SIDEREAL_DAY)
R = ad.R_EARTH                                                # equatorial radius of the Earth, km (original: ad.R_EARTH)
mu = ad.MU_EARTH                                              # gravitational parameter, km^3/s^2 (original: ad.MU_EARTH)

# %% [markdown]
# ## 2. Solution with the library
#
# `plane_change_dv(v, beta)` is the cost of rotating a transverse velocity v
# by the angle beta.

# %%
beta_table = np.radians(beta_table_deg)
r1 = R + altitude
r2 = ad.synchronous_radius(sidereal_day, mu)
v1 = ad.circular_speed(r1, mu)
v2 = ad.circular_speed(r2, mu)

table_dv = ad.plane_change_dv(v1, beta_table)
table_fraction = 100.0 * table_dv / v1

print("plane change [deg]   dv / v [%]   dv [km/s]")
for b, fraction, dv in zip(beta_table_deg, table_fraction, table_dv):
    print(f"{b:12.1f} {fraction:14.1f} {dv:11.2f}")

# Raising the orbit to the geostationary radius (Example problem 7.9).
dv1, dv2, _ = ad.hohmann(r1, r2, mu)
raise_dv = dv1 + dv2
equivalent_beta = 2.0 * np.arcsin(raise_dv / (2.0 * v1))
print(f"\nraising the orbit to the geostationary radius: {raise_dv:.3f} km/s,")
print(f"as much as a plane change of {np.degrees(equivalent_beta):.1f} deg")

# One degree, at three different speeds.
v_apoapsis = ad.visviva_speed(r2, 0.5 * (r1 + r2), mu)       # apoapsis of the transfer orbit
one_degree = ad.plane_change_dv(np.array([v1, v2, v_apoapsis]), np.radians(1.0))
print(f"\none degree costs {1000 * one_degree[0]:.0f} m/s in low orbit, {1000 * one_degree[1]:.0f} m/s on the "
      f"geostationary orbit, {1000 * one_degree[2]:.0f} m/s at the apoapsis of the transfer orbit")

# %% [markdown]
# ## 3. The same solution, step by step
#
# The velocity before and the velocity after have the same length v and
# form the angle beta: with the velocity change they make an isosceles
# triangle, whose base is 2 v sin(beta / 2).

# %%
table_steps = 2.0 * v1 * np.sin(0.5 * beta_table)
assert np.allclose(table_steps, table_dv)
print("at 60 degrees the triangle is equilateral: dv / v =", round(2.0 * np.sin(np.radians(30.0)), 6))
print("Sections 2 and 3 agree.")

# %% [markdown]
# ## 4. Independent check: rotate the velocity vector
#
# Take a state on the orbit, rotate its velocity about the radial direction,
# and measure the difference of the two vectors.

# %%
r_N, v_N = ad.coe2rv(r1, 0.0, 0.0, 0.0, 0.0, 0.0, mu)
radial = r_N / np.linalg.norm(r_N)
for b, dv in zip(beta_table, table_dv):
    # Rotation of v_N about the radial direction (v_N is perpendicular to it).
    v_rotated_N = v_N * np.cos(b) + np.cross(radial, v_N) * np.sin(b)
    assert np.isclose(np.linalg.norm(v_rotated_N - v_N), dv)
print("The differences of the rotated vectors agree with the formula.")

# %% [markdown]
# ## 5. Figure
#
# Cost of a plane change against the radius of the circular orbit where it
# is done: far from the Earth the satellite is slow, and the plane change
# is cheap.

# %%
radius = np.linspace(r1, 1.2 * r2, 300)
fig, ax = plt.subplots()
for b in (5.0, 28.5, 60.0):
    ax.plot(radius / 1000.0, ad.plane_change_dv(ad.circular_speed(radius, mu), np.radians(b)), label=f"beta = {b:g} deg")
ax.axvline(r2 / 1000.0, color="k", linestyle="--", linewidth=0.8)
ax.set_xlabel("radius of the circular orbit, thousands of km")
ax.set_ylabel("velocity change, km/s")
ax.grid(True, alpha=0.3)
ax.legend()
plt.show()

# %% [markdown]
# ## 6. Comparison with the stored results
#
# The comparison applies only to the original data of section 1.

# %%
data = {"altitude": altitude, "beta_table": beta_table_deg, "sidereal_day": sidereal_day, "R": R, "mu": mu}
results = {"table_dv_fraction_percent": table_fraction, "table_dv": table_dv, "raise_dv": raise_dv,
           "equivalent_beta": np.degrees(equivalent_beta), "one_degree_low_orbit": one_degree[0],
           "one_degree_geostationary": one_degree[1], "one_degree_transfer_apoapsis": one_degree[2]}
validation.compare("L7-10", data, results)

# %% [markdown]
# ## 7. Which plane change is needed? From the desired plane to the angle
#
# The table gives the cost of a plane change of a given angle beta. In
# practice the desired orbit is given by its inclination and by the right
# ascension of its ascending node: `plane_angle` gives the angle beta
# between the present plane and the desired one (slide "Orbits in different
# planes"), and `plane_change_dv` its cost. This section is not part of the
# stored results: change its data freely.

# %%
i_now_deg, raan_now_deg = 51.6, 40.0          # present plane, degrees
cases = [("same node, new inclination", 28.5, 40.0),
         ("same inclination, node moved by 10 deg", 51.6, 50.0),
         ("both", 28.5, 50.0)]
for name, i_new_deg, raan_new_deg in cases:
    beta = ad.plane_angle(np.radians(i_now_deg), np.radians(raan_now_deg), np.radians(i_new_deg), np.radians(raan_new_deg))
    print(f"{name}: beta = {np.degrees(beta):.2f} deg, velocity change on the circular orbit of section 1: "
          f"{ad.plane_change_dv(v1, beta):.3f} km/s")

# The two special cases: with the same node the angle is the difference of
# the inclinations; with the same inclination and a small change of the
# node it is about the change of the node times sin(i).
assert np.isclose(np.degrees(ad.plane_angle(np.radians(51.6), np.radians(40.0), np.radians(28.5), np.radians(40.0))), 51.6 - 28.5)
print("small change of the node:", round(10.0 * np.sin(np.radians(51.6)), 2), "deg from the approximation, against the exact value above")

# %% [markdown]
# ## Now try
#
# 1. Which plane change costs exactly the circular speed? And twice the
#    circular speed: what happens to the orbit then?
# 2. Set `altitude = 20000.0`. Which rows of the table change, and which
#    do not?
# 3. On an elliptic orbit, where is a plane change cheapest? Use
#    `ad.visviva_speed` at the two apses of the transfer orbit.
