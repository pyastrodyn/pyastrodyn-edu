# %% [markdown]
# # Example problem 8.11: A rendezvous with a space station, from the launch to the last kilometers
#
# **Lecture 8, a real rendezvous, step by step.** The sequence follows the
# far-rendezvous strategy described in Fehse, *Automated Rendezvous and
# Docking of Spacecraft*; the statement and the numbers were written for
# this library.
#
# **Problem.** A space station is on a circular orbit at 400 km altitude and
# 51.6 degrees. A chaser is launched from Cape Canaveral (latitude 28.5
# degrees) into the orbital plane of the station, and is injected into a
# circular orbit at 200 km, with the station 60 degrees ahead. The chaser
# waits on this orbit, moves with a Hohmann transfer to a circular orbit at
# 350 km, stays there one revolution, and moves with a second Hohmann
# transfer to a circular orbit 5 km below the station, where it must arrive
# 30 km behind the station. Find the launch azimuth, the waiting time on the
# first orbit, the impulses, the total time, and the rate at which the chaser
# then closes on the station. Compare the cost with a single Hohmann transfer.
#
# This is the example of the slide "Example: a rendezvous with a space
# station" of Lecture 8. The model is Keplerian and coplanar: no oblateness,
# no drag, no errors.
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
altitude_target = 400.0          # altitude of the station, km (original: 400.0)
i_deg = 51.6                     # inclination of the station, degrees (original: 51.6)
latitude_deg = 28.5              # latitude of the launch site, degrees (original: 28.5)
altitude_injection = 200.0       # first orbit of the chaser, km (original: 200.0)
phase_angle_injection_deg = 60.0 # the station is ahead by this angle at injection, degrees (original: 60.0)
altitude_intermediate = 350.0    # intermediate orbit, km (original: 350.0)
revolutions_intermediate = 1.0   # revolutions on the intermediate orbit (original: 1.0)
arrival_below = 5.0              # the final orbit is this much below the station, km (original: 5.0)
arrival_behind = 30.0            # the chaser arrives this much behind the station, km (original: 30.0)
R = ad.R_EARTH                   # equatorial radius of the Earth, km (original: ad.R_EARTH)
mu = ad.MU_EARTH                 # gravitational parameter, km^3/s^2 (original: ad.MU_EARTH)

# %% [markdown]
# ## 2. Solution with the library
#
# **The plane** is matched by the launch: azimuth and instant.

# %%
azimuth, azimuth_south = ad.launch_azimuth(np.radians(i_deg), np.radians(latitude_deg))
delta_alpha = ad.launch_window_angle(np.radians(i_deg), np.radians(latitude_deg))
print(f"launch azimuth (inertial velocity): {np.degrees(azimuth):.1f} deg; "
      f"launch when the sidereal angle of the site is RAAN + {np.degrees(delta_alpha):.1f} deg")

# %% [markdown]
# **The position along the orbit** is matched by waiting on lower orbits.
# Each lower orbit gains a fixed angle on the station at each revolution.

# %%
r_t = R + altitude_target
r_1, r_2, r_3 = R + altitude_injection, R + altitude_intermediate, r_t - arrival_below
n_t, n_1, n_2, n_3 = (ad.mean_motion(r, mu) for r in (r_t, r_1, r_2, r_3))
gain_1 = (n_1 - n_t) * ad.period(r_1, mu)
gain_2 = (n_2 - n_t) * ad.period(r_2, mu)
print(f"gain per revolution: {np.degrees(gain_1):.2f} deg at {altitude_injection:.0f} km, "
      f"{np.degrees(gain_2):.2f} deg at {altitude_intermediate:.0f} km")

dv1, dv2, t_h1 = ad.hohmann(r_1, r_2, mu)
dv3, dv4, t_h2 = ad.hohmann(r_2, r_3, mu)
t_2 = revolutions_intermediate * ad.period(r_2, mu)

# %% [markdown]
# Everything is fixed except the waiting time t_1 on the first orbit. From
# the injection to the arrival the chaser covers n_1 t_1 + pi + n_2 t_2 + pi,
# and the station covers n_t times the total time. At the arrival the station
# must be ahead by the angle `behind`.

# %%
behind = arrival_behind / r_t
fixed = t_h1 + t_2 + t_h2
t_1 = (np.radians(phase_angle_injection_deg) - behind + n_t * fixed - 2.0 * np.pi - n_2 * t_2) / (n_1 - n_t)
while t_1 < 0.0:
    t_1 += ad.synodic_period(n_1, n_t)          # the next opportunity
total = t_1 + fixed
dv_total = dv1 + dv2 + dv3 + dv4

print(f"wait on the first orbit: {t_1 / 3600:.2f} h ({t_1 / ad.period(r_1, mu):.2f} revolutions)")
print(f"first transfer:  {1000 * dv1:.1f} + {1000 * dv2:.1f} m/s, {t_h1 / 60:.1f} min")
print(f"intermediate orbit: {t_2 / 3600:.2f} h")
print(f"second transfer: {1000 * dv3:.1f} + {1000 * dv4:.1f} m/s, {t_h2 / 60:.1f} min")
print(f"total: {total / 3600:.2f} h, {1000 * dv_total:.2f} m/s")

dd1, dd2, t_direct = ad.hohmann(r_1, r_3, mu)
print(f"a single Hohmann transfer costs {1000 * (dd1 + dd2):.2f} m/s: "
      f"the steps cost {1e6 * (dv_total - dd1 - dd2):.1f} mm/s more")

# %% [markdown]
# **The last kilometers.** On the final orbit the chaser is below the
# station: it closes at a constant rate (relative motion, end of Lecture 8).

# %%
closing = (n_3 - n_t) * ad.period(r_t, mu) * r_t
print(f"closing rate: {closing:.1f} km per revolution of the station "
      f"(Hill-Clohessy-Wiltshire: 3 pi x_0 = {3 * np.pi * arrival_below:.1f} km)")

# %% [markdown]
# ## 3. Independent check: fly it
#
# Propagate the chaser through the whole sequence, with the four impulses,
# and the station for the same total time. Then express the position of the
# chaser in the Hill vector base of the station.

# %%
inc = np.radians(i_deg)
chaser_r_N, chaser_v_N = ad.coe2rv(r_1, 0.0, inc, 0.0, 0.0, 0.0, mu)
target_r_N, target_v_N = ad.coe2rv(r_t, 0.0, inc, 0.0, 0.0, np.radians(phase_angle_injection_deg), mu)

times, alt_chaser, phase_history = [0.0], [altitude_injection], [phase_angle_injection_deg]
clock = 0.0
for wait, dv_a, dv_b, t_h in ((t_1, dv1, dv2, t_h1), (t_2, dv3, dv4, t_h2)):
    for duration, dv in ((wait, dv_a), (t_h, dv_b)):
        for step in np.linspace(0.0, duration, 60)[1:]:
            r_now, v_now = ad.propagate_kepler_rv(chaser_r_N, chaser_v_N, step, mu)
            rt_now, vt_now = ad.propagate_kepler_rv(target_r_N, target_v_N, clock + step, mu)
            times.append(clock + step)
            alt_chaser.append(np.linalg.norm(r_now) - R)
            cross = np.cross(r_now, rt_now)
            phase_history.append(np.degrees(np.arctan2(np.dot(cross, np.cross(rt_now, vt_now)) /
                                                       np.linalg.norm(np.cross(rt_now, vt_now)),
                                                       np.dot(r_now, rt_now))))
        chaser_r_N, chaser_v_N = ad.propagate_kepler_rv(chaser_r_N, chaser_v_N, duration, mu)
        chaser_v_N = ad.apply_impulse(chaser_r_N, chaser_v_N, np.array([0.0, dv, 0.0]))
        clock += duration
target_r_N, target_v_N = ad.propagate_kepler_rv(target_r_N, target_v_N, clock, mu)

r_hat = target_r_N / np.linalg.norm(target_r_N)
h_hat = np.cross(target_r_N, target_v_N) / np.linalg.norm(np.cross(target_r_N, target_v_N))
theta_hat = np.cross(h_hat, r_hat)
radial = np.linalg.norm(chaser_r_N) - r_t
along = np.arctan2(np.dot(chaser_r_N, theta_hat), np.dot(chaser_r_N, r_hat)) * r_t
print(f"at the arrival the chaser is {-radial:.3f} km below and {-along:.3f} km behind the station (along the orbit)")
assert np.isclose(radial, -arrival_below, atol=1e-6) and np.isclose(along, -arrival_behind, atol=1e-6)
assert np.isclose(clock, total)

# %% [markdown]
# ## 4. Figure
#
# Altitude of the chaser and phase angle against time: the computed version
# of the sketch on the slide "A real rendezvous, step by step".

# %%
times_h = np.array(times) / 3600.0
fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True)
ax1.plot(times_h, alt_chaser)
ax1.axhline(altitude_target, color="r", linewidth=0.8, label="station")
ax1.set_ylabel("altitude of the chaser, km")
ax1.grid(True, alpha=0.3)
ax1.legend()
ax2.plot(times_h, phase_history)
ax2.set_xlabel("time from injection, hours")
ax2.set_ylabel("phase angle, degrees")
ax2.grid(True, alpha=0.3)
plt.show()

# %% [markdown]
# ## 5. Comparison with the stored results
#
# The comparison applies only to the original data of section 1.

# %%
data = {"altitude_target": altitude_target, "i": i_deg, "latitude": latitude_deg,
        "altitude_injection": altitude_injection, "phase_angle_injection": phase_angle_injection_deg,
        "altitude_intermediate": altitude_intermediate, "revolutions_intermediate": revolutions_intermediate,
        "arrival_below": arrival_below, "arrival_behind": arrival_behind, "R": R, "mu": mu}
results = {"azimuth": np.degrees(azimuth), "delta_alpha": np.degrees(delta_alpha),
           "gain_per_revolution_injection": np.degrees(gain_1),
           "gain_per_revolution_intermediate": np.degrees(gain_2),
           "waiting_hours": t_1 / 3600.0, "waiting_revolutions": t_1 / ad.period(r_1, mu),
           "dv_first_transfer": dv1 + dv2, "minutes_first_transfer": t_h1 / 60.0,
           "hours_intermediate": t_2 / 3600.0, "dv_second_transfer": dv3 + dv4,
           "minutes_second_transfer": t_h2 / 60.0, "total_hours": total / 3600.0,
           "dv_total": dv_total, "dv_direct": dd1 + dd2, "closing_per_revolution": closing}
validation.compare("L8-11", data, results)

# %% [markdown]
# ## Now try
#
# 1. The station is 200 degrees ahead at injection:
#    `phase_angle_injection_deg = 200.0`. How long does the rendezvous take
#    now? This is why the launch day is chosen with the phase angle in mind.
# 2. Stay five revolutions on the intermediate orbit. What changes in the
#    total time, and in the total impulse?
# 3. Inject at 250 km instead of 200 km. Slower or faster? Why?
# 4. Arrive 1 km below: `arrival_below = 1.0`. How long does the chaser then
#    need to cover the last 30 km?
