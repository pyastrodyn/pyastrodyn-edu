# %% [markdown]
# # Example problem 8.7: Phasing in low Earth orbit
#
# **Lecture 8, phasing maneuvers.** Inspired by the worked examples of
# Curtis, *Orbital Mechanics for Engineering Students*; the statement and the
# numbers were written for this library.
#
# **Problem.** Chaser and target are on the same circular orbit at 400 km
# altitude; the target is 90 degrees ahead. For phasing orbits of 1, 4, 8,
# 12, 16 and 24 revolutions find the period, the periapsis altitude, the
# total velocity change and the total time. Which is the smallest number of
# revolutions (among these) that keeps the periapsis above 200 km? Compare
# with an outer phasing orbit of 3 revolutions.
#
# This is the example of the slide "Example: phasing in low Earth orbit" of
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
altitude = 400.0                                    # altitude of the circular orbit, km (original: 400.0)
phase_angle_deg = 90.0                              # the target is ahead by this angle, degrees (original: 90.0)
revolutions_table = np.array([1, 4, 8, 12, 16, 24])  # revolutions on the phasing orbit (original: 1, 4, 8, 12, 16, 24)
minimum_altitude = 200.0                            # lowest allowed periapsis altitude, km (original: 200.0)
revolutions_outer = 3                               # revolutions on the outer phasing orbit (original: 3)
R = ad.R_EARTH                                      # equatorial radius of the Earth, km (original: ad.R_EARTH)
mu = ad.MU_EARTH                                    # gravitational parameter, km^3/s^2 (original: ad.MU_EARTH)

# %% [markdown]
# ## 2. Solution with the library
#
# To catch a target that is ahead, the chaser brakes: it goes onto a
# smaller orbit, with a shorter period, and after N revolutions it is back
# at the maneuver point together with the target.

# %%
phase_angle = np.radians(phase_angle_deg)
r = R + altitude
period = ad.period(r, mu)
v_circular = ad.circular_speed(r, mu)
distance_ahead = r * phase_angle

a_ph, period_ph, r_opposite, dv_total = ad.phasing_orbit(r, phase_angle, revolutions_table, mu)
periapsis_altitude = r_opposite - R
time_hours = revolutions_table * period_ph / 3600.0

print(f"period {period / 60:.1f} min, speed {v_circular:.3f} km/s, target {distance_ahead:.0f} km ahead\n")
print("  N   period [min]   periapsis altitude [km]   dv total [m/s]   time [h]")
for N, T, h, dv, t in zip(revolutions_table, period_ph, periapsis_altitude, dv_total, time_hours):
    note = "" if h >= minimum_altitude else "   not allowed"
    print(f"{N:3d} {T / 60:11.1f} {h:19.0f} {1000 * dv:20.0f} {t:12.1f}{note}")

allowed = periapsis_altitude >= minimum_altitude
minimum_revolutions = int(revolutions_table[allowed][0])
dv_approximate = v_circular * phase_angle / (3.0 * np.pi * minimum_revolutions)
print(f"\nsmallest allowed number of revolutions: {minimum_revolutions}; "
      f"the approximate formula gives {1000 * dv_approximate:.0f} m/s")

# Outer phasing orbit: the chaser lets the target gain one turn minus the
# phase angle.
_, period_outer, r_outer, outer_dv_total = ad.phasing_orbit(r, phase_angle - 2.0 * np.pi, revolutions_outer, mu)
outer_time_hours = revolutions_outer * period_outer / 3600.0
print(f"outer orbit, {revolutions_outer} revolutions: apoapsis at {r_outer - R:.0f} km altitude, "
      f"{1000 * outer_dv_total:.0f} m/s, {outer_time_hours:.1f} h")

# %% [markdown]
# ## 3. The same solution, step by step, for one value of N

# %%
N = minimum_revolutions
# Step 1: the target is at the maneuver point for the N-th time after N
#         periods minus the time it needs to cover the phase angle.
total_time = N * period - phase_angle / (2.0 * np.pi) * period
# Step 2: in that time the chaser makes N revolutions.
period_steps = total_time / N
# Step 3: Kepler's third law.
a_steps = r * (period_steps / period) ** (2.0 / 3.0)
# Step 4: speed at the maneuver point from the vis-viva equation.
dv_steps = 2.0 * abs(np.sqrt(mu * (2.0 / r - 1.0 / a_steps)) - v_circular)

k = list(revolutions_table).index(N)
assert np.isclose(period_steps, period_ph[k]) and np.isclose(dv_steps, dv_total[k])
print(f"N = {N}: period {period_steps / 60:.2f} min, a = {a_steps:.1f} km, dv total = {1000 * dv_steps:.1f} m/s")
print("Sections 2 and 3 agree.")

# %% [markdown]
# ## 4. Independent check: fly it
#
# Apply the first impulse to the chaser and propagate chaser and target
# with Kepler's equation for the total time. They must be at the same point.

# %%
r_N, v_N = ad.coe2rv(r, 0.0, 0.0, 0.0, 0.0, 0.0, mu)
v_after_N = ad.apply_impulse(r_N, v_N, np.array([0.0, -0.5 * dv_total[k], 0.0]))     # retrograde
chaser_N, chaser_v_N = ad.propagate_kepler_rv(r_N, v_after_N, total_time, mu)

target0_N, target0_v_N = ad.coe2rv(r, 0.0, 0.0, 0.0, 0.0, phase_angle, mu)
target_N, target_v_N = ad.propagate_kepler_rv(target0_N, target0_v_N, total_time, mu)

print(f"distance between chaser and target at the end: {1000 * np.linalg.norm(chaser_N - target_N):.3f} m")
print(f"second impulse needed: {1000 * np.linalg.norm(target_v_N - chaser_v_N):.1f} m/s")
assert np.allclose(chaser_N, target_N, atol=1e-5)
assert np.isclose(np.linalg.norm(target_v_N - chaser_v_N), 0.5 * dv_total[k])

# %% [markdown]
# ## 5. Figure
#
# Cost against the total time: time is traded against velocity change. The
# points left of the dashed line are not allowed (periapsis too low).

# %%
many = np.arange(1, 41)
_, period_many, r_many, dv_many = ad.phasing_orbit(r, phase_angle, many, mu)
ok = r_many - R >= minimum_altitude

fig, ax = plt.subplots()
ax.plot(many[ok] * period_many[ok] / 3600.0, 1000 * dv_many[ok], "o", label="allowed")
ax.plot(many[~ok] * period_many[~ok] / 3600.0, 1000 * dv_many[~ok], "x", color="gray", label="periapsis too low")
ax.plot(many * period / 3600.0, 1000 * v_circular * phase_angle / (3.0 * np.pi * many), "k--", linewidth=0.8,
        label="approximate formula")
ax.set_ylim(0.0, 400.0)
ax.set_xlabel("total time, hours")
ax.set_ylabel("total velocity change, m/s")
ax.grid(True, alpha=0.3)
ax.legend()
plt.show()

# %% [markdown]
# ## 6. Comparison with the stored results
#
# The comparison applies only to the original data of section 1.

# %%
data = {"altitude": altitude, "phase_angle": phase_angle_deg, "revolutions_table": revolutions_table,
        "minimum_altitude": minimum_altitude, "revolutions_outer": revolutions_outer, "R": R, "mu": mu}
results = {"period_minutes": period / 60.0, "v_circular": v_circular, "distance_ahead": distance_ahead,
           "table_period_minutes": period_ph / 60.0, "table_periapsis_altitude": periapsis_altitude,
           "table_dv_total": dv_total, "table_time_hours": time_hours,
           "minimum_revolutions": minimum_revolutions, "dv_approximate": dv_approximate,
           "outer_apoapsis_altitude": r_outer - R, "outer_dv_total": outer_dv_total,
           "outer_time_hours": outer_time_hours}
validation.compare("L8-7", data, results)

# %% [markdown]
# ## Now try
#
# 1. The target is only 10 degrees ahead: `phase_angle_deg = 10.0`. Which is
#    now the smallest allowed number of revolutions in the table?
# 2. The target is 90 degrees behind: `phase_angle_deg = -90.0`. Which kind
#    of phasing orbit results? Is there still a constraint on the altitude?
# 3. From the figure with the original data: which is the smallest allowed
#    number of revolutions of all, not only among those of the table?
