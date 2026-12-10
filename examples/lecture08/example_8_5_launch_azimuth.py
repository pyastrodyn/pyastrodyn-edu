# %% [markdown]
# # Example problem 8.5: Launch azimuth and the rotation of the Earth
#
# **Lecture 8, launch into a given orbital plane.** Inspired by the worked
# examples of Vallado, *Fundamentals of Astrodynamics and Applications*; the
# statement and the numbers were written for this library.
#
# **Problem.** (a) Find the azimuths of the inertial velocity for a launch
# from Cape Canaveral (latitude 28.5 degrees) to an orbit of 51.6 degrees
# inclination, and from Vandenberg (34.7 degrees) to 97.4 degrees. (b) Find
# the eastward speed given by the rotation of the Earth at the equator and at
# Kourou, Cape Canaveral, Vandenberg, Baikonur and Andoya (latitudes 5.2,
# 28.5, 34.7, 45.9 and 69.3 degrees).
#
# This is the example of the slides "Launch: azimuth and inclination" and
# "Launch: the contribution of the rotation of the Earth" of Lecture 8.
#
# This example exists as a notebook and as a script with the same content.
# How to use them: Step 11 of `docs/getting_started.md`.
#
# Units: km and s. Angles are in radians inside the library and are converted
# to degrees to print them. Azimuth: from the north, positive toward the
# east.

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
latitude_1_deg = 28.5      # Cape Canaveral, degrees (original: 28.5)
i_1_deg = 51.6             # inclination to reach from there, degrees (original: 51.6)
latitude_2_deg = 34.7      # Vandenberg, degrees (original: 34.7)
i_2_deg = 97.4             # inclination to reach from there, degrees (original: 97.4)
latitude_table_deg = np.array([5.2, 28.5, 34.7, 45.9, 69.3])   # sites, degrees (original: 5.2, 28.5, 34.7, 45.9, 69.3)
omega = ad.OMEGA_EARTH     # rotation rate of the Earth, rad/s (original: ad.OMEGA_EARTH)
R = ad.R_EARTH             # equatorial radius of the Earth, km (original: ad.R_EARTH)

sites = ["Kourou", "Cape Canaveral", "Vandenberg", "Baikonur", "Andoya"]   # one name per latitude

# %% [markdown]
# ## 2. Solution with the library

# %%
azimuth_north_1, azimuth_south_1 = ad.launch_azimuth(np.radians(i_1_deg), np.radians(latitude_1_deg))
azimuth_north_2, azimuth_south_2 = ad.launch_azimuth(np.radians(i_2_deg), np.radians(latitude_2_deg))

print(f"latitude {latitude_1_deg} deg to i = {i_1_deg} deg: azimuth {np.degrees(azimuth_north_1):.1f} deg "
      f"or {np.degrees(azimuth_south_1):.1f} deg")
print(f"latitude {latitude_2_deg} deg to i = {i_2_deg} deg: azimuth {np.degrees(azimuth_north_2):.1f} deg "
      f"or {np.degrees(azimuth_south_2):.1f} deg")

equator_speed = ad.site_speed(0.0, R, omega)
table_site_speed = ad.site_speed(np.radians(latitude_table_deg), R, omega)
print(f"\neastward speed at the equator: {1000 * equator_speed:.0f} m/s")
for name, latitude, speed in zip(sites, latitude_table_deg, table_site_speed):
    print(f"{name:15s} latitude {latitude:5.1f} deg: {1000 * speed:4.0f} m/s")

# %% [markdown]
# ## 3. The same solution, step by step
#
# cos(i) = cos(latitude) sin(azimuth). The arcsine gives the solution
# toward the north; the other solution is 180 degrees minus the first.
# A negative azimuth is toward the west: the orbit is retrograde.

# %%
sine_1 = np.cos(np.radians(i_1_deg)) / np.cos(np.radians(latitude_1_deg))
sine_2 = np.cos(np.radians(i_2_deg)) / np.cos(np.radians(latitude_2_deg))
print(f"sin(azimuth) = {sine_1:.4f} and {sine_2:.4f}")
if abs(sine_1) <= 1.0 and abs(sine_2) <= 1.0:
    assert np.isclose(np.arcsin(sine_1), azimuth_north_1) and np.isclose(np.pi - np.arcsin(sine_2), azimuth_south_2)
    print("Sections 2 and 3 agree.")
else:
    print("One inclination cannot be reached directly: it is lower than the latitude of the site.")

assert np.allclose(table_site_speed, omega * R * np.cos(np.radians(latitude_table_deg)))

# %% [markdown]
# ## 4. Independent check: the inclination from a state
#
# Build a state above the site, with a horizontal velocity of the computed
# azimuth, and compute its inclination with `rv2coe`. The speed and the
# altitude do not matter for the inclination.

# %%
def inclination_from_state(latitude, azimuth):
    r_N = 6778.0 * np.array([np.cos(latitude), 0.0, np.sin(latitude)])
    north_N = np.array([-np.sin(latitude), 0.0, np.cos(latitude)])
    east_N = np.array([0.0, 1.0, 0.0])
    v_N = 7.7 * (np.cos(azimuth) * north_N + np.sin(azimuth) * east_N)
    return ad.rv2coe(r_N, v_N, ad.MU_EARTH)[2]


for latitude, azimuth, inclination in ((latitude_1_deg, azimuth_north_1, i_1_deg), (latitude_1_deg, azimuth_south_1, i_1_deg),
                                       (latitude_2_deg, azimuth_north_2, i_2_deg), (latitude_2_deg, azimuth_south_2, i_2_deg)):
    if np.isfinite(azimuth):
        assert np.isclose(np.degrees(inclination_from_state(np.radians(latitude), azimuth)), inclination)
print("The states built with these azimuths have the requested inclinations.")

# The azimuth seen from the ground is different: the launcher already moves
# eastward with the site. Subtract that velocity from the inertial one.
v_injection = 7.8                                            # inertial speed at injection, km/s
v_east = v_injection * np.sin(azimuth_north_1) - ad.site_speed(np.radians(latitude_1_deg), R, omega)
v_north = v_injection * np.cos(azimuth_north_1)
print(f"azimuth seen from the ground, first case: about {np.degrees(np.arctan2(v_east, v_north)):.1f} deg")

# %% [markdown]
# ## 5. Figure
#
# Inclination reached against the azimuth, for the five sites. The lowest
# point of each curve is the latitude of the site: launch due east.

# %%
azimuth = np.radians(np.linspace(-90.0, 270.0, 361))
fig, ax = plt.subplots()
for name, latitude in zip(sites, latitude_table_deg):
    ax.plot(np.degrees(azimuth), np.degrees(ad.launch_inclination(np.radians(latitude), azimuth)), label=name)
ax.axhline(90.0, color="k", linestyle="--", linewidth=0.8)
ax.set_xlabel("azimuth of the inertial velocity, degrees")
ax.set_ylabel("inclination, degrees")
ax.grid(True, alpha=0.3)
ax.legend()
plt.show()

# %% [markdown]
# ## 6. Comparison with the stored results
#
# The comparison applies only to the original data of section 1.

# %%
data = {"latitude_1": latitude_1_deg, "i_1": i_1_deg, "latitude_2": latitude_2_deg, "i_2": i_2_deg,
        "latitude_table": latitude_table_deg, "omega": omega, "R": R}
results = {"azimuth_north_1": np.degrees(azimuth_north_1), "azimuth_south_1": np.degrees(azimuth_south_1),
           "azimuth_north_2": np.degrees(azimuth_north_2), "azimuth_south_2": np.degrees(azimuth_south_2),
           "equator_speed": equator_speed, "table_site_speed": table_site_speed}
validation.compare("L8-5", data, results)

# %% [markdown]
# ## Now try
#
# 1. Launch from Kourou to the orbit of the International Space Station:
#    `latitude_1_deg = 5.2`. Which are the two azimuths?
# 2. Ask for an inclination lower than the latitude: `i_1_deg = 20.0` from
#    Cape Canaveral. What does the library return, and why?
# 3. A launch due east from Baikonur (latitude 45.9 degrees): which
#    inclination, and which plane change at the geostationary apoapsis?
#    Compare with Example problem 8.2.
