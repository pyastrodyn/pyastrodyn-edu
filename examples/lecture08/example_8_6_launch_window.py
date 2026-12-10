# %% [markdown]
# # Example problem 8.6: The launch window
#
# **Lecture 8, launch into a given orbital plane.** Inspired by the worked
# examples of Vallado, *Fundamentals of Astrodynamics and Applications*; the
# statement and the numbers were written for this library.
#
# **Problem.** A launch from Cape Canaveral (latitude 28.5 degrees) must
# enter the plane of a circular orbit at 400 km altitude and 51.6 degrees
# inclination. Find the angle from the ascending node to the meridian of the
# site at the two launch opportunities. The node moves because of the
# oblateness of the Earth: find its rate, the time after which the same
# opportunity comes back, and how much earlier it comes each day.
#
# This is the example of the slide "When to launch: the launch window" of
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
latitude_deg = 28.5        # latitude of the launch site, degrees (original: 28.5)
i_deg = 51.6               # inclination of the orbit, degrees (original: 51.6)
altitude = 400.0           # altitude of the orbit, km (original: 400.0)
J2 = ad.J2_EARTH           # oblateness coefficient of the Earth (original: ad.J2_EARTH)
omega = ad.OMEGA_EARTH     # rotation rate of the Earth, rad/s (original: ad.OMEGA_EARTH)
R = ad.R_EARTH             # equatorial radius of the Earth, km (original: ad.R_EARTH)
mu = ad.MU_EARTH           # gravitational parameter, km^3/s^2 (original: ad.MU_EARTH)

# %% [markdown]
# ## 2. Solution with the library
#
# The launch must happen when the site is in the orbital plane. Then the
# local sidereal angle of the site is raan + delta_alpha (launch toward the
# north) or raan + 180 deg - delta_alpha (toward the south).

# %%
latitude, i = np.radians(latitude_deg), np.radians(i_deg)

delta_alpha = ad.launch_window_angle(i, latitude)
angle_north = delta_alpha
angle_south = np.pi - delta_alpha
print(f"delta_alpha = {np.degrees(delta_alpha):.1f} deg")
print(f"local sidereal angle minus raan: {np.degrees(angle_north):.1f} deg (north) or {np.degrees(angle_south):.1f} deg (south)")

# The plane is not fixed: the node moves (Lecture 10).
node_rate = ad.nodal_regression_rate(R + altitude, 0.0, i, mu, R, J2)        # rad/s
day = 86400.0
print(f"rate of the node: {np.degrees(node_rate) * day:.1f} deg per day")

# The site turns at the rate omega, the node at node_rate: the site meets
# the plane again after one turn of the difference.
repeat = 2.0 * np.pi / (omega - node_rate)
earlier = day - repeat
print(f"the opportunity comes back every {int(repeat // 3600)} h {repeat % 3600 / 60:.0f} min, "
      f"{earlier / 60:.0f} min earlier each day")

# %% [markdown]
# ## 3. The same solution, step by step
#
# On the celestial sphere the node, the site and the foot of its meridian
# on the equator make a right spherical triangle: the side along the equator
# is delta_alpha, the side along the meridian is the latitude, and the angle
# at the node is the inclination. Napier's rule gives
# sin(delta_alpha) = tan(latitude) / tan(i).

# %%
delta_alpha_steps = np.arcsin(np.tan(latitude) / np.tan(i))
n = np.sqrt(mu / (R + altitude) ** 3)
node_rate_steps = -1.5 * J2 * n * (R / (R + altitude)) ** 2 * np.cos(i)
assert np.isclose(delta_alpha_steps, delta_alpha) and np.isclose(node_rate_steps, node_rate)
print("Sections 2 and 3 agree.")

# %% [markdown]
# ## 4. Independent check: the site is in the plane
#
# At the two opportunities the position vector of the site must be
# perpendicular to the angular momentum of the orbit. Any value of the node
# can be used for the check.

# %%
raan = np.radians(40.0)
h_N = ad.angular_momentum(*ad.coe2rv(R + altitude, 0.0, i, raan, 0.0, 0.0, mu))
for angle in (angle_north, angle_south):
    theta = raan + angle                                     # local sidereal angle of the site
    site_N = np.array([np.cos(latitude) * np.cos(theta), np.cos(latitude) * np.sin(theta), np.sin(latitude)])
    assert abs(np.dot(site_N, h_N)) < 1e-9 * np.linalg.norm(h_N)
print("At both opportunities the site lies in the orbital plane.")

# %% [markdown]
# ## 5. Figure
#
# Distance of the site from the orbital plane during one sidereal day,
# as an angle. It is zero twice: the two opportunities.

# %%
theta = np.radians(np.linspace(0.0, 360.0, 721))             # local sidereal angle minus raan
site = np.array([np.cos(latitude) * np.cos(theta), np.cos(latitude) * np.sin(theta), np.full_like(theta, np.sin(latitude))])
h_unit = np.array([0.0, -np.sin(i), np.cos(i)])              # node along the first axis
out_of_plane = np.degrees(np.arcsin(h_unit @ site))

fig, ax = plt.subplots()
ax.plot(np.degrees(theta), out_of_plane)
ax.axhline(0.0, color="k", linewidth=0.8)
ax.plot(np.degrees([angle_north, angle_south]), [0.0, 0.0], "ko")
ax.set_xlabel("local sidereal angle of the site minus raan, degrees")
ax.set_ylabel("angle of the site from the orbital plane, degrees")
ax.grid(True, alpha=0.3)
plt.show()

# %% [markdown]
# ## 6. Comparison with the stored results
#
# The comparison applies only to the original data of section 1.

# %%
data = {"latitude": latitude_deg, "i": i_deg, "altitude": altitude, "J2": J2, "omega": omega, "R": R, "mu": mu}
results = {"delta_alpha": np.degrees(delta_alpha),
           "sidereal_angle_minus_raan_north": np.degrees(angle_north),
           "sidereal_angle_minus_raan_south": np.degrees(angle_south),
           "node_rate": np.degrees(node_rate) * day, "repeat_hours": repeat / 3600.0,
           "minutes_earlier_each_day": earlier / 60.0}
validation.compare("L8-6", data, results)

# %% [markdown]
# ## Now try
#
# 1. Set `i_deg = 28.5`, a launch due east. What happens to the two
#    opportunities?
# 2. Set `i_deg = 20.0`. The site never crosses the plane: what does the
#    figure show, and what does the library return?
# 3. Set `J2 = 0.0`. After how long does the opportunity come back now?
#    Which period is this?
