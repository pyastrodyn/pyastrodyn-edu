# %% [markdown]
# # Example problem 8.2: Apoapsis maneuver to the geostationary orbit, with plane change
#
# **Lecture 8, the combined maneuver.** Inspired by the worked examples of
# Curtis, *Orbital Mechanics for Engineering Students*; the statement and the
# numbers were written for this library.
#
# **Problem.** A satellite arrives at the apoapsis of the transfer orbit from
# 400 km altitude to the geostationary radius. It must circularise and rotate
# its plane by 0, 5.2, 28.5 and 51.6 degrees (coplanar case; launch due east
# from Kourou and from Cape Canaveral; launch from Baikonur to its usual
# inclination of 51.6 degrees, larger than its latitude). Find the cost of one
# combined impulse, the cost of two separate impulses, and the propellant
# fraction of the combined impulse for a specific impulse of 320 s.
#
# This is the example of the slide "Example: apoapsis maneuver to the
# geostationary orbit" of Lecture 8.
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
altitude = 400.0                                    # altitude of the low orbit, km (original: 400.0)
beta_table_deg = np.array([0.0, 5.2, 28.5, 51.6])    # plane changes, degrees (original: 0, 5.2, 28.5, 51.6)
Isp = 320.0                                         # specific impulse, s (original: 320.0)
g0 = ad.G0                                          # standard gravity, km/s^2 (original: ad.G0)
sidereal_day = ad.SIDEREAL_DAY                      # rotation period of the Earth, s (original: ad.SIDEREAL_DAY)
R = ad.R_EARTH                                      # equatorial radius of the Earth, km (original: ad.R_EARTH)
mu = ad.MU_EARTH                                    # gravitational parameter, km^3/s^2 (original: ad.MU_EARTH)

sites = ["(coplanar case)", "Kourou", "Cape Canaveral", "Baikonur"]   # one name per plane change

# %% [markdown]
# ## 2. Solution with the library
#
# At the apoapsis both velocities, before and after, are transverse. The
# angle between them is the angle between the planes, so the combined
# impulse is the third side of the velocity triangle: `single_impulse_dv`.

# %%
beta_table = np.radians(beta_table_deg)
r1 = R + altitude
r2 = ad.synchronous_radius(sidereal_day, mu)
v_apoapsis = ad.visviva_speed(r2, 0.5 * (r1 + r2), mu)       # speed on the transfer orbit, at the apoapsis
v_geo = ad.circular_speed(r2, mu)                            # speed to be reached

dv_combined = ad.single_impulse_dv(v_apoapsis, v_geo, beta_table)
dv_separate = ad.plane_change_dv(v_apoapsis, beta_table) + abs(v_geo - v_apoapsis)

ve = ad.exhaust_velocity(Isp, g0)
propellant_percent = 100.0 * ad.propellant_mass(dv_combined, ve, 1.0)     # m0 = 1: a fraction
saving = dv_separate - dv_combined

print(f"speed at the apoapsis {v_apoapsis:.3f} km/s, geostationary speed {v_geo:.3f} km/s\n")
print("launch site        beta [deg]  combined [km/s]  separate [km/s]  propellant")
for name, b, c, s, m in zip(sites, beta_table_deg, dv_combined, dv_separate, propellant_percent):
    print(f"{name:18s} {b:8.1f} {c:15.3f} {s:16.3f} {m:10.1f} %")

# %% [markdown]
# ## 3. The same solution, step by step
#
# **One impulse.** Law of cosines on the triangle of the two velocities.
#
# **Two impulses at the same point.** First rotate the velocity (cost
# 2 v sin(beta / 2)), then change its length. The path along two sides of a
# triangle is never shorter than the third side.

# %%
combined_steps = np.sqrt(v_apoapsis**2 + v_geo**2 - 2.0 * v_apoapsis * v_geo * np.cos(beta_table))
separate_steps = 2.0 * v_apoapsis * np.sin(0.5 * beta_table) + (v_geo - v_apoapsis)
fraction_steps = 100.0 * (1.0 - np.exp(-combined_steps / ve))            # rocket equation

assert np.allclose(combined_steps, dv_combined) and np.allclose(separate_steps, dv_separate)
assert np.allclose(fraction_steps, propellant_percent)
assert np.all(dv_separate >= dv_combined - 1e-12)
print("Sections 2 and 3 agree; the combined impulse is never the more expensive one.")
print(f"the combined maneuver saves from {saving[1]:.2f} to {saving.max():.2f} km/s")
print(f"plane change from Kourou: +{1000 * (dv_combined[1] - dv_combined[0]):.0f} m/s on the coplanar case; "
      f"from Cape Canaveral: +{1000 * (dv_combined[2] - dv_combined[0]):.0f} m/s")
# Same final mass: ratio of the initial masses, from the rocket equation.
heavier = np.exp((dv_combined[2] - dv_combined[1]) / ve)
print(f"for the same final mass, the satellite from Cape Canaveral starts {100 * (heavier - 1):.0f} % heavier")

# %% [markdown]
# ## 4. Independent check: apply the impulse to the state
#
# Build the state at the apoapsis of a transfer orbit inclined by beta,
# with the apoapsis on the equator. Add the impulse that gives the
# geostationary velocity, and compute the elements of the result.

# %%
a_transfer = 0.5 * (r1 + r2)
e_transfer = (r2 - r1) / (r2 + r1)
for b, dv in zip(beta_table, dv_combined):
    # argp = 180 deg and f = 180 deg: the apoapsis is at the ascending node.
    r_N, v_N = ad.coe2rv(a_transfer, e_transfer, b, 0.0, np.pi, np.pi, mu)
    v_target_N = np.array([0.0, v_geo, 0.0])                 # equatorial, circular, same direction
    dv_N = v_target_N - v_N
    a, e, i, *_ = ad.rv2coe(r_N, v_N + dv_N, mu)
    assert np.isclose(np.linalg.norm(dv_N), dv)
    assert np.isclose(a, r2) and e < 1e-10 and abs(i) < 1e-10
print("After the combined impulse the orbit is circular, equatorial, at the geostationary radius.")

# %% [markdown]
# ## 5. Figure
#
# The two costs against the plane change.

# %%
angle = np.radians(np.linspace(0.0, 60.0, 121))
fig, ax = plt.subplots()
ax.plot(np.degrees(angle), ad.single_impulse_dv(v_apoapsis, v_geo, angle), label="one combined impulse")
ax.plot(np.degrees(angle), ad.plane_change_dv(v_apoapsis, angle) + (v_geo - v_apoapsis), "--", label="two separate impulses")
ax.plot(beta_table_deg, dv_combined, "ko")
ax.set_xlabel("plane change at the apoapsis, degrees")
ax.set_ylabel("velocity change, km/s")
ax.grid(True, alpha=0.3)
ax.legend()
plt.show()

# %% [markdown]
# ## 6. Comparison with the stored results
#
# The comparison applies only to the original data of section 1.

# %%
data = {"altitude": altitude, "beta_table": beta_table_deg, "Isp": Isp, "g0": g0,
        "sidereal_day": sidereal_day, "R": R, "mu": mu}
results = {"v_apoapsis": v_apoapsis, "v_geostationary": v_geo, "table_dv_combined": dv_combined,
           "table_dv_separate": dv_separate, "table_propellant_percent": propellant_percent,
           "table_saving": saving}
validation.compare("L8-2", data, results)

# %% [markdown]
# ## Now try
#
# 1. In the figure the two curves start from the same point. Why?
# 2. Which specific impulse brings the propellant fraction of the launch
#    from Cape Canaveral down to the one of Kourou with 320 s?
# 3. Do the rotation at the periapsis of the transfer orbit instead: replace
#    `v_apoapsis` and `v_geo` by the two speeds at 400 km. How much more
#    does it cost?
