# %% [markdown]
# # Example problem 7.2: From an impulse to the orbital elements, and back
#
# **Lecture 7, effect of an impulse on the orbital elements.** Inspired by
# the treatment of impulsive maneuvers in Schaub and Junkins, *Analytical
# Mechanics of Space Systems*; the statement and the numbers were written
# for this library.
#
# **Problem.** A spacecraft is on an orbit with semi-major axis 7200 km,
# eccentricity 0.05, inclination 51.6 degrees, right ascension of the
# ascending node 30 degrees and argument of perigee 40 degrees. At the true
# anomaly of 60 degrees it applies an impulse with Hill components (radial,
# transverse, normal) of 0.05, 0.10 and 0.08 km/s.
#
# (a) Find the new orbital elements.
# (b) Compare the exact change of the semi-major axis with the first-order
# one.
# (c) Go back: find all the impulses at that point that give the new
# semi-major axis, semi-latus rectum and inclination, and recover the
# impulse that was applied.
#
# This example goes with the slides "Effect of an impulse on the
# eccentricity vector" and "Effect of an impulse on the orbital elements"
# of Lecture 7.
#
# This example exists as a notebook and as a script with the same content.
# How to use them: Step 11 of `docs/getting_started.md`.
#
# Units: km and s. Angles are in radians inside the library and are
# converted to degrees to print them.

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
a = 7200.0                             # semi-major axis, km (original: 7200.0)
e = 0.05                               # eccentricity (original: 0.05)
i_deg = 51.6                           # inclination, deg (original: 51.6)
raan_deg = 30.0                        # right ascension of the ascending node, deg (original: 30.0)
argp_deg = 40.0                        # argument of perigee, deg (original: 40.0)
f_deg = 60.0                           # true anomaly of the maneuver point, deg (original: 60.0)
dv_H = np.array([0.05, 0.10, 0.08])    # impulse: radial, transverse, normal, km/s (original: 0.05, 0.10, 0.08)
mu = ad.MU_EARTH                       # gravitational parameter, km^3/s^2 (original: ad.MU_EARTH)

i, raan, argp, f = np.radians([i_deg, raan_deg, argp_deg, f_deg])    # the library works in radians

# %% [markdown]
# ## 2. Solution with the library: from the impulse to the elements
#
# The impulse changes the velocity and not the position. The new elements
# are the elements of the state (same position, new velocity): this map is
# exact, for an impulse of any size.

# %%
r_N, v_N = ad.coe2rv(a, e, i, raan, argp, f, mu)          # state before the impulse
v_new_N = ad.apply_impulse(r_N, v_N, dv_H)                # velocity after the impulse
a_new, e_new, i_new, raan_new, argp_new, f_new = ad.rv2coe(r_N, v_new_N, mu)
p_new = ad.semilatus_rectum(a_new, e_new)

print("              before      after")
print(f"a, km      {a:9.3f}  {a_new:9.3f}")
print(f"e          {e:9.6f}  {e_new:9.6f}")
print(f"i, deg     {np.degrees(i):9.4f}  {np.degrees(i_new):9.4f}")
print(f"raan, deg  {np.degrees(raan):9.4f}  {np.degrees(raan_new):9.4f}")
print(f"argp, deg  {np.degrees(argp):9.4f}  {np.degrees(argp_new):9.4f}")
print(f"f, deg     {np.degrees(f):9.4f}  {np.degrees(f_new):9.4f}")
print(f"p, km      {ad.semilatus_rectum(a, e):9.3f}  {p_new:9.3f}")

# The argument of latitude u = argp + f of the maneuver point changes only
# because the node moves: an in-plane impulse would leave it unchanged.
print(f"u, deg     {np.degrees(argp + f):9.4f}  {np.degrees(argp_new + f_new):9.4f}")

# %% [markdown]
# ## 3. The same solution, step by step: the three integrals of motion
#
# With r fixed and v -> v + dv, the angular momentum, the energy and the
# eccentricity vector change by
#
# - dh = r x dv   (linear in the impulse),
# - d(energy) = v . dv + |dv|^2 / 2,
# - mu de = (2 v . dv + |dv|^2) r - (r . dv) v - (r . v + r . dv) dv.
#
# All three are exact. The elements follow: p = h^2 / mu, i and the node
# from the direction of h, a = -mu / (2 energy), e and the argument of
# perigee from the eccentricity vector.

# %%
C_NH = ad.invert_dcm(ad.dcm_HN(r_N, v_N))                 # to N, from H
dv_N = ad.change_basis(C_NH, dv_H)                        # the impulse, components in N

h_N = ad.angular_momentum(r_N, v_N)
h_new_N = h_N + np.cross(r_N, dv_N)

energy_new = ad.specific_energy(r_N, v_N, mu) + v_N @ dv_N + 0.5 * dv_N @ dv_N

e_N = ad.eccentricity_vector(r_N, v_N, mu)
e_change_N = ((2.0 * v_N @ dv_N + dv_N @ dv_N) * r_N - (r_N @ dv_N) * v_N
              - (r_N @ v_N + r_N @ dv_N) * dv_N) / mu
e_new_N = e_N + e_change_N

p_steps = h_new_N @ h_new_N / mu
a_steps = -mu / (2.0 * energy_new)
e_steps = np.linalg.norm(e_new_N)
i_steps = np.arccos(h_new_N[2] / np.linalg.norm(h_new_N))

print(f"p = {p_steps:.3f} km, a = {a_steps:.3f} km, e = {e_steps:.6f}, i = {np.degrees(i_steps):.4f} deg")
assert np.isclose(p_steps, p_new) and np.isclose(a_steps, a_new)
assert np.isclose(e_steps, e_new) and np.isclose(i_steps, i_new)
assert np.allclose(e_new_N, ad.eccentricity_vector(r_N, v_new_N, mu))
print("Sections 2 and 3 agree.")

# The eccentricity vector turns: the angle between the old and the new apse line.
turn = np.degrees(np.arccos(e_N @ e_new_N / (e * e_steps)))
print(f"the apse line turns by {turn:.3f} deg")

# %% [markdown]
# ## 4. First order or exact?
#
# For a small impulse the change of the semi-major axis is
# da = (2 a^2 / mu) v . dv. This is the first row of the map that becomes,
# in Lecture 10, the Gauss variational equations. The exact change contains
# also the term |dv|^2.

# %%
a_change_exact = a_new - a
a_change_first_order = 2.0 * a**2 / mu * (v_N @ dv_N)
print(f"change of a: exact {a_change_exact:.3f} km, first order {a_change_first_order:.3f} km "
      f"(error {100.0 * (a_change_first_order / a_change_exact - 1.0):.1f} %)")

# The same impulse made 10 and 100 times smaller: the error goes down with it.
for scale in (0.1, 0.01):
    a_small, *_ = ad.rv2coe(r_N, ad.apply_impulse(r_N, v_N, scale * dv_H), mu)
    error = 100.0 * (scale * a_change_first_order / (a_small - a) - 1.0)
    print(f"impulse times {scale}: exact {a_small - a:.4f} km, first order {scale * a_change_first_order:.4f} km "
          f"(error {error:.2f} %)")

# %% [markdown]
# ## 5. Back: from the elements to the impulse
#
# One impulse has three components, so it can set three elements. Take the
# new a, p and i:
#
# - the speed after the impulse follows from a (vis-viva);
# - the transverse velocity follows from p, since h = r v_transverse;
# - the radial velocity follows from the two, **with either sign** (the
#   point is before or after the new perigee);
# - the direction of the horizontal velocity (its azimuth A, from the north)
#   follows from the inclination and the latitude of the point,
#   cos i = cos(latitude) sin A, **with two solutions**, A and 180 deg - A
#   (the point is on the northbound or on the southbound half of the orbit).
#
# So there are up to four impulses. They all give the same a, p and i, and
# they differ in the node, in the argument of perigee and in the cost.

# %%
candidates = validation.impulses_for_a_p_i(r_N, v_N, a_new, p_new, i_new, mu)    # shape (4, 3), components in H
magnitudes = np.linalg.norm(candidates, axis=1)

print("radial, transverse, normal (km/s)      |dv| (km/s)   new node (deg)   new argp (deg)")
for dv_candidate, magnitude in zip(candidates, magnitudes):
    coe = ad.rv2coe(r_N, ad.apply_impulse(r_N, v_N, dv_candidate), mu)
    assert np.isclose(coe[0], a_new) and np.isclose(ad.semilatus_rectum(coe[0], coe[1]), p_new)
    assert np.isclose(coe[2], i_new)
    print(f"{dv_candidate[0]:8.4f} {dv_candidate[1]:8.4f} {dv_candidate[2]:8.4f}          {magnitude:8.4f}"
          f"      {np.degrees(coe[3]):9.3f}        {np.degrees(coe[4]):9.3f}")

closest = int(np.argmin(np.linalg.norm(candidates - dv_H, axis=1)))
recovered = candidates[closest]
print(f"the impulse that was applied is solution {closest + 1}: {np.round(recovered, 6)}")
assert np.allclose(recovered, dv_H, atol=1e-9)

# %% [markdown]
# ## 6. Figure
#
# The radius along the old and the new orbit, against the true anomaly of
# each. The two orbits share the maneuver point only.

# %%
angle = np.radians(np.linspace(0.0, 360.0, 361))
fig, ax = plt.subplots()
ax.plot(np.degrees(angle), ad.orbit_radius(ad.semilatus_rectum(a, e), e, angle), label="before the impulse")
ax.plot(np.degrees(angle), ad.orbit_radius(p_new, e_new, angle), label="after the impulse")
ax.plot(np.degrees(f), np.linalg.norm(r_N), "ko")
ax.plot(np.degrees(f_new), np.linalg.norm(r_N), "ko", label="maneuver point")
ax.set_xlabel("true anomaly, degrees")
ax.set_ylabel("radius, km")
ax.grid(True, alpha=0.3)
ax.legend()
plt.show()

# %% [markdown]
# ## 7. Comparison with the stored results
#
# The comparison applies only to the original data of section 1.

# %%
data = {"a": a, "e": e, "i": i_deg, "raan": raan_deg, "argp": argp_deg, "f": f_deg, "dv_H": dv_H, "mu": mu}
results = {"a": a_new, "e": e_new, "i": np.degrees(i_new), "raan": np.degrees(raan_new),
           "argp": np.degrees(argp_new), "f": np.degrees(f_new), "p": p_new,
           "a_change_exact": a_change_exact, "a_change_first_order": a_change_first_order,
           "inverse_dv_magnitudes": magnitudes, "inverse_dv_H_recovered": recovered}
validation.compare("L7-2", data, results)

# %% [markdown]
# ## Now try
#
# 1. Set the normal component of the impulse to zero. Which elements stop
#    changing? What happens to u = argp + f?
# 2. Give a purely radial impulse, `dv_H = np.array([0.1, 0.0, 0.0])`. Check
#    that p, i and the node do not change, and see how far the apse line
#    turns.
# 3. In section 5, why are two of the four impulses larger than 3 km/s?
#    Look at the sign of their normal and transverse components.
# 4. Move the maneuver point to the perigee, `f = 0`. Which of the three
#    terms of the change of the eccentricity vector vanish?
