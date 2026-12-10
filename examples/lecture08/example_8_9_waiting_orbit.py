# %% [markdown]
# # Example problem 8.9: Waiting orbit, synodic period and phase angle
#
# **Lecture 8, waiting orbits and rendezvous.** Inspired by the worked
# examples of Curtis, *Orbital Mechanics for Engineering Students*; the
# statement and the numbers were written for this library.
#
# **Problem.** A chaser is on a circular orbit at 350 km altitude, a target
# on a coplanar circular orbit at 400 km. Find the angle gained by the chaser
# at each revolution, the synodic period, and the phase angle needed at the
# first impulse of a Hohmann transfer that ends in a rendezvous. If the
# target is now 90 degrees ahead, how long must the chaser wait?
#
# This is the example of the slide "Phase angle for a rendezvous with a
# Hohmann transfer" of Lecture 8.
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
altitude_chaser = 350.0      # altitude of the chaser, km (original: 350.0)
altitude_target = 400.0      # altitude of the target, km (original: 400.0)
phase_angle_now_deg = 90.0   # the target is now ahead by this angle, degrees (original: 90.0)
R = ad.R_EARTH               # equatorial radius of the Earth, km (original: ad.R_EARTH)
mu = ad.MU_EARTH             # gravitational parameter, km^3/s^2 (original: ad.MU_EARTH)

# %% [markdown]
# ## 2. Solution with the library
#
# The lower orbit is faster: the chaser catches up without any maneuver.
# It leaves when the phase angle has the value needed by the transfer.

# %%
r1, r2 = R + altitude_chaser, R + altitude_target
n1, n2 = ad.mean_motion(r1, mu), ad.mean_motion(r2, mu)
period_chaser = ad.period(r1, mu)

gain_per_revolution = (n1 - n2) * period_chaser
synodic = ad.synodic_period(n1, n2)
print(f"the chaser gains {np.degrees(gain_per_revolution):.2f} deg per revolution; "
      f"synodic period {synodic / 86400:.2f} days")

dv1, dv2, t_hohmann = ad.hohmann(r1, r2, mu)
psi_needed = ad.hohmann_phase_angle(r1, r2)
distance_ahead = psi_needed * r2
print(f"Hohmann transfer: {t_hohmann / 60:.1f} min, {1000 * (dv1 + dv2):.1f} m/s")
print(f"phase angle needed at the first impulse: {np.degrees(psi_needed):.2f} deg "
      f"(the target is {distance_ahead:.0f} km ahead)")

wait = ad.waiting_time(np.radians(phase_angle_now_deg), psi_needed, n1, n2)
print(f"waiting time: {wait / 3600:.1f} h, about {wait / period_chaser:.0f} revolutions, without propellant")

# %% [markdown]
# ## 3. The same solution, step by step
#
# During the transfer the chaser covers 180 degrees; the target covers
# n2 times the transfer time. They arrive together if the target starts
# ahead by the difference. Before that, the phase angle decreases at the
# constant rate n1 - n2.

# %%
psi_steps = np.pi - n2 * t_hohmann
wait_steps = (np.radians(phase_angle_now_deg) - psi_steps) / (n1 - n2)
if wait_steps < 0.0:
    wait_steps += 2.0 * np.pi / (n1 - n2)                   # the next opportunity
assert np.isclose(psi_steps, psi_needed) and np.isclose(wait_steps, wait)
assert np.isclose(1.0 / synodic, 1.0 / period_chaser - 1.0 / ad.period(r2, mu))
print("Sections 2 and 3 agree.")

# %% [markdown]
# ## 4. Independent check: fly it
#
# Propagate the chaser (waiting, first impulse, transfer) and the target
# (same total time). At the end the positions must coincide, and the second
# impulse must give the chaser the velocity of the target.

# %%
chaser_r_N, chaser_v_N = ad.coe2rv(r1, 0.0, 0.0, 0.0, 0.0, 0.0, mu)
target_r_N, target_v_N = ad.coe2rv(r2, 0.0, 0.0, 0.0, 0.0, np.radians(phase_angle_now_deg), mu)

chaser_r_N, chaser_v_N = ad.propagate_kepler_rv(chaser_r_N, chaser_v_N, wait, mu)
chaser_v_N = ad.apply_impulse(chaser_r_N, chaser_v_N, np.array([0.0, dv1, 0.0]))
chaser_r_N, chaser_v_N = ad.propagate_kepler_rv(chaser_r_N, chaser_v_N, t_hohmann, mu)
chaser_v_N = ad.apply_impulse(chaser_r_N, chaser_v_N, np.array([0.0, dv2, 0.0]))
target_r_N, target_v_N = ad.propagate_kepler_rv(target_r_N, target_v_N, wait + t_hohmann, mu)

print(f"final distance: {1000 * np.linalg.norm(chaser_r_N - target_r_N):.3f} m, "
      f"final relative speed: {1000 * np.linalg.norm(chaser_v_N - target_v_N):.6f} m/s")
assert np.allclose(chaser_r_N, target_r_N, atol=1e-5) and np.allclose(chaser_v_N, target_v_N, atol=1e-9)

# %% [markdown]
# ## 5. Figure
#
# The phase angle in time: a straight line, which starts again after each
# synodic period. The chaser leaves where the line crosses the dashed one.

# %%
t = np.linspace(0.0, 2.0 * synodic, 2000)
phase = np.mod(np.radians(phase_angle_now_deg) - (n1 - n2) * t + np.pi, 2.0 * np.pi) - np.pi   # from -180 to 180
phase[np.abs(np.diff(phase, prepend=phase[0])) > np.pi] = np.nan       # do not draw the jumps

fig, ax = plt.subplots()
ax.plot(t / 3600.0, np.degrees(phase))
ax.axhline(np.degrees(psi_needed), color="k", linestyle="--", linewidth=0.8, label="phase angle needed")
ax.plot(wait / 3600.0, np.degrees(psi_needed), "ko", label="first impulse")
ax.set_xlabel("time, hours")
ax.set_ylabel("phase angle (target ahead: positive), degrees")
ax.grid(True, alpha=0.3)
ax.legend()
plt.show()

# %% [markdown]
# ## 6. Comparison with the stored results
#
# The comparison applies only to the original data of section 1.

# %%
data = {"altitude_chaser": altitude_chaser, "altitude_target": altitude_target,
        "phase_angle_now": phase_angle_now_deg, "R": R, "mu": mu}
results = {"gain_per_revolution": np.degrees(gain_per_revolution), "synodic_period_days": synodic / 86400.0,
           "hohmann_time_minutes": t_hohmann / 60.0, "phase_angle_needed": np.degrees(psi_needed),
           "distance_ahead": distance_ahead, "hohmann_dv": dv1 + dv2,
           "waiting_time_hours": wait / 3600.0, "waiting_revolutions": wait / period_chaser}
validation.compare("L8-9", data, results)

# %% [markdown]
# ## Now try
#
# 1. Put the chaser closer to the target: `altitude_chaser = 390.0`. What
#    happens to the synodic period and to the waiting time?
# 2. The target is behind: `phase_angle_now_deg = -30.0`. How long is the
#    wait now, and why is it so long?
# 3. Earth and Mars, about the Sun: radii 149.6 and 227.9 million km,
#    `mu = 1.327e11`. Find the synodic period in days and the phase angle
#    for the Hohmann transfer. (Set `R = 0.0` and use the radii as altitudes.)
