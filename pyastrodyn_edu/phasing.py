"""Maneuvers 2 (third part): phasing, waiting orbits and rendezvous.

Any consistent unit system; angles in radians. Every scalar argument may be
one value or an array of n values.

Phase angle: angle from the chaser to the target, measured along the motion.
It is positive when the target is ahead.
"""

import numpy as np

from .conics import circular_speed, mean_motion, period, visviva_speed


def phasing_orbit(r, phase_angle, revolutions, mu):
    """Phasing orbit to reach a target on the same circular orbit.

    The chaser leaves the circular orbit with a tangential impulse, makes N
    revolutions on the phasing orbit, and comes back to the maneuver point
    together with the target; a second, opposite impulse restores the
    circular orbit.

    Parameters
    ----------
    r : radius of the circular orbit of chaser and target
    phase_angle : angle by which the target is ahead (negative: behind)
    revolutions : number N of revolutions of the chaser on the phasing orbit
    mu : gravitational parameter

    Returns
    -------
    a : semi-major axis of the phasing orbit
    period_phasing : its period
    r_opposite : radius of the apse opposite to the maneuver point
    dv_total : sum of the magnitudes of the two impulses

    References
    ----------
    Curtis, *Orbital Mechanics for Engineering Students*; Vallado,
    *Fundamentals of Astrodynamics and Applications*.
    Lecture 8, the phasing orbit.

    Notes
    -----
    Target ahead: the phasing orbit is smaller, and r_opposite is its
    periapsis: check that it stays above the atmosphere. Target behind: the
    phasing orbit is larger. The total time is revolutions * period_phasing.
    """
    r = np.asarray(r, float)
    period_circular = period(r, mu)
    # Step 1: the target passes the maneuver point for the N-th time after
    #         N periods minus the time it needs to cover the phase angle.
    period_phasing = period_circular * (1.0 - np.asarray(phase_angle, float) / (2.0 * np.pi * revolutions))
    # Step 2: Kepler's third law gives the semi-major axis.
    a = r * (period_phasing / period_circular) ** (2.0 / 3.0)
    # Step 3: the maneuver point is one apse; the other one follows from 2a.
    r_opposite = 2.0 * a - r
    # Step 4: two equal and opposite tangential impulses.
    dv_total = 2.0 * np.abs(visviva_speed(r, a, mu) - circular_speed(r, mu))
    return a, period_phasing, r_opposite, dv_total


def drift_rate(dv, a):
    """Drift along a circular orbit after a small tangential impulse.

    Parameters
    ----------
    dv : tangential impulse, positive along the velocity
    a : radius of the circular orbit

    Returns
    -------
    Change of the mean motion, -3 dv / a, in rad per unit of time. Negative:
    the satellite falls behind (for a geostationary satellite, it drifts
    toward the west).

    References
    ----------
    Soop, *Handbook of Geostationary Orbits*.
    Lecture 8, repositioning a geostationary satellite.

    Notes
    -----
    First order in dv / v. A prograde impulse raises the orbit, and a higher
    orbit is slower.
    """
    return -3.0 * np.asarray(dv, float) / np.asarray(a, float)


def synodic_period(n1, n2):
    """Time after which two bodies on coplanar circular orbits repeat their relative geometry.

    Parameters
    ----------
    n1, n2 : mean motions of the two bodies, rad per unit of time

    Returns
    -------
    2 pi / |n1 - n2|

    References
    ----------
    Curtis, *Orbital Mechanics for Engineering Students*.
    Lecture 8, waiting orbits: the synodic period.
    """
    return 2.0 * np.pi / np.abs(np.asarray(n1, float) - np.asarray(n2, float))


def hohmann_phase_angle(r1, r2):
    """Phase angle at the first impulse of a Hohmann transfer that ends in a rendezvous.

    Parameters
    ----------
    r1 : radius of the circular orbit of the chaser
    r2 : radius of the circular orbit of the target

    Returns
    -------
    Angle by which the target must be ahead of the chaser at the first
    impulse: pi (1 - ((r1 + r2) / (2 r2))^(3/2)). Negative values mean that
    the target must be behind.

    References
    ----------
    Curtis, *Orbital Mechanics for Engineering Students*; Vallado,
    *Fundamentals of Astrodynamics and Applications*.
    Lecture 8, phase angle for a rendezvous with a Hohmann transfer.

    Notes
    -----
    During the transfer the chaser covers pi, the target covers its mean
    motion times the transfer time. The gravitational parameter cancels.
    """
    r1, r2 = np.asarray(r1, float), np.asarray(r2, float)
    return np.pi * (1.0 - ((r1 + r2) / (2.0 * r2)) ** 1.5)


def waiting_time(phase_angle_now, phase_angle_needed, n1, n2):
    """Time to wait until the phase angle has the needed value.

    Parameters
    ----------
    phase_angle_now : present angle from the chaser to the target
    phase_angle_needed : angle needed at the first impulse
    n1 : mean motion of the chaser
    n2 : mean motion of the target

    Returns
    -------
    Waiting time, between zero and one synodic period.

    References
    ----------
    Curtis, *Orbital Mechanics for Engineering Students*.
    Lecture 8, phase angle for a rendezvous with a Hohmann transfer.

    Notes
    -----
    The phase angle changes at the constant rate -(n1 - n2).
    """
    rate = np.asarray(n1, float) - np.asarray(n2, float)          # rate at which the chaser catches up
    wait = (np.asarray(phase_angle_now, float) - phase_angle_needed) / rate
    return np.mod(wait, 2.0 * np.pi / np.abs(rate))               # add synodic periods if negative


def nodal_regression_rate(a, e, i, mu, radius, j2):
    """Mean rate of change of the right ascension of the ascending node due to the oblateness.

    Parameters
    ----------
    a, e, i : semi-major axis, eccentricity and inclination
    mu : gravitational parameter
    radius : equatorial radius of the body
    j2 : second zonal harmonic coefficient of the body

    Returns
    -------
    Rate of the node, rad per unit of time:
    -(3/2) j2 n (radius / p)^2 cos(i),  with p = a (1 - e^2).

    References
    ----------
    Vallado, *Fundamentals of Astrodynamics and Applications*; Curtis,
    *Orbital Mechanics for Engineering Students*.
    Lecture 8, the launch window; Lecture 10, where the formula is obtained
    and the node is changed by waiting.

    Notes
    -----
    Negative for a prograde orbit: the node moves toward the west.
    """
    a, e = np.asarray(a, float), np.asarray(e, float)
    p = a * (1.0 - e**2)
    return -1.5 * j2 * mean_motion(a, mu) * (radius / p) ** 2 * np.cos(i)


__all__ = ["phasing_orbit", "drift_rate", "synodic_period", "hohmann_phase_angle",
           "waiting_time", "nodal_regression_rate"]
