"""Maneuvers 2 (first part): changes of the orbital plane.

Any consistent unit system; angles in radians. Every scalar argument may be
one value or an array of n values.

The cost of rotating a velocity of magnitude v by the angle beta, without
changing its magnitude, is  2 v sin(beta / 2).  When the speed must change
too, one combined impulse costs the third side of the velocity triangle: use
``single_impulse_dv(v1, v2, beta)`` of the module ``maneuvers``, with the
angle between the planes in the place of the difference of the flight-path
angles.
"""

import numpy as np
from scipy.optimize import minimize_scalar

from .conics import circular_speed, visviva_speed
from .maneuvers import single_impulse_dv


def plane_angle(i1, raan1, i2, raan2):
    """Angle between two orbital planes.

    Parameters
    ----------
    i1, raan1 : inclination and right ascension of the ascending node of the first orbit
    i2, raan2 : the same for the second orbit

    Returns
    -------
    beta : angle between the two planes, from 0 to pi

    References
    ----------
    Vallado, *Fundamentals of Astrodynamics and Applications*.
    Lecture 7, angle between two orbital planes.

    Notes
    -----
    beta is the angle between the two unit vectors of the angular momentum:
    cos(beta) = cos(i1) cos(i2) + sin(i1) sin(i2) cos(raan2 - raan1).
    """
    cos_beta = np.cos(i1) * np.cos(i2) + np.sin(i1) * np.sin(i2) * np.cos(np.asarray(raan2) - raan1)
    return np.arccos(np.clip(cos_beta, -1.0, 1.0))      # clip: guards the rounding at 0 and pi


def plane_change_dv(v_transverse, beta):
    """Cost of a pure plane change: the speed does not change.

    Parameters
    ----------
    v_transverse : transverse component of the velocity at the maneuver point
        (the whole speed on a circular orbit or at an apse)
    beta : angle between the old and the new plane

    Returns
    -------
    dv = 2 v_transverse sin(beta / 2)

    References
    ----------
    Curtis, *Orbital Mechanics for Engineering Students*; Vallado,
    *Fundamentals of Astrodynamics and Applications*.
    Lecture 7, pure plane change.

    Notes
    -----
    The maneuver point must be on the line where the two planes intersect.
    The radial component of the velocity lies in both planes and is not
    rotated: only the transverse component counts.
    """
    return 2.0 * np.asarray(v_transverse, float) * np.sin(0.5 * np.asarray(beta, float))


def node_change(i, delta_raan):
    """Plane change that moves the ascending node and keeps the inclination.

    Parameters
    ----------
    i : inclination (the same before and after)
    delta_raan : change of the right ascension of the ascending node

    Returns
    -------
    beta : angle between the old and the new plane
    u : argument of latitude of the maneuver point on the old orbit (the
        other possible point is the opposite one, u + pi)

    References
    ----------
    Vallado, *Fundamentals of Astrodynamics and Applications*.
    Lecture 8, inclination or node: where to burn along the orbit.

    Notes
    -----
    For a small change the maneuver point is at the maximum latitude,
    u = pi / 2. The cost is ``plane_change_dv(v_transverse, beta)``.
    """
    beta = plane_angle(i, 0.0, i, delta_raan)
    u = 0.5 * np.pi + np.arctan(np.cos(i) * np.tan(0.5 * np.asarray(delta_raan, float)))
    return beta, u


def hohmann_plane_change(r1, r2, beta1, beta2, mu):
    """Hohmann transfer between two circular orbits in different planes.

    Each of the two impulses is a combined maneuver: it changes the speed and
    rotates the plane, by beta1 at the first impulse and by beta2 at the second.

    Parameters
    ----------
    r1, r2 : radii of the initial and of the final circular orbit
    beta1 : plane rotation done with the first impulse (at r1)
    beta2 : plane rotation done with the second impulse (at r2)
    mu : gravitational parameter

    Returns
    -------
    dv1, dv2 : magnitudes of the two impulses (positive)

    References
    ----------
    Vallado, *Fundamentals of Astrodynamics and Applications*; Curtis,
    *Orbital Mechanics for Engineering Students*.
    Lecture 8, combined maneuver; splitting the plane change.

    Notes
    -----
    The total plane change is beta1 + beta2. With beta1 = beta2 = 0 the
    magnitudes are those of ``hohmann``.
    """
    r1, r2 = np.asarray(r1, float), np.asarray(r2, float)
    a_transfer = 0.5 * (r1 + r2)
    # First impulse: from the circular speed at r1 to the speed of the
    # transfer orbit there, with the angle beta1 between the two velocities.
    dv1 = single_impulse_dv(circular_speed(r1, mu), visviva_speed(r1, a_transfer, mu), beta1)
    # Second impulse: from the transfer orbit to the circle at r2.
    dv2 = single_impulse_dv(visviva_speed(r2, a_transfer, mu), circular_speed(r2, mu), beta2)
    return dv1, dv2


def optimal_plane_split(r1, r2, beta, mu):
    """Best division of a plane change between the two impulses of a Hohmann transfer.

    Parameters
    ----------
    r1, r2 : radii of the initial and of the final circular orbit (single values)
    beta : total angle between the two planes
    mu : gravitational parameter

    Returns
    -------
    beta1 : rotation to be done with the first impulse; the second impulse
        does the rest, beta - beta1

    References
    ----------
    Vallado, *Fundamentals of Astrodynamics and Applications*.
    Lecture 8, splitting the plane change between the two impulses.

    Notes
    -----
    Found numerically: the total cost of ``hohmann_plane_change`` is
    minimised over beta1 between 0 and beta. One transfer per call.
    """

    def total_cost(beta1):
        dv1, dv2 = hohmann_plane_change(r1, r2, beta1, beta - beta1, mu)
        return dv1 + dv2

    best = minimize_scalar(total_cost, bounds=(0.0, beta), method="bounded", options={"xatol": 1e-12})
    return best.x


def bielliptic_plane_change(rb_ratio, beta):
    """Cost of a plane change of a circular orbit done far away, with three impulses.

    Raise the apoapsis to rb, rotate the plane there, come back and
    circularise at the original radius.

    Parameters
    ----------
    rb_ratio : rb / r, radius of the apoapsis divided by the radius of the orbit (>= 1)
    beta : angle between the old and the new plane

    Returns
    -------
    Total velocity change divided by the circular speed (dimensionless).

    References
    ----------
    Vallado, *Fundamentals of Astrodynamics and Applications*.
    Lecture 8, large plane changes: go far first.

    Notes
    -----
    With rb_ratio = 1 the result is the single impulse, 2 sin(beta / 2). The
    single impulse is the cheapest for beta below 38.94 degrees; above 60
    degrees the cost decreases as rb_ratio grows.
    """
    rho, beta = np.asarray(rb_ratio, float), np.asarray(beta, float)
    # Two equal tangential impulses at r (up and down), each
    # sqrt(2 rho / (1 + rho)) - 1 in units of the circular speed.
    tangential = 2.0 * (np.sqrt(2.0 * rho / (1.0 + rho)) - 1.0)
    # Speed at the apoapsis, in units of the circular speed, rotated by beta.
    v_apoapsis = np.sqrt(2.0 / (rho * (1.0 + rho)))
    return tangential + 2.0 * v_apoapsis * np.sin(0.5 * beta)


__all__ = ["plane_angle", "plane_change_dv", "node_change", "hohmann_plane_change",
           "optimal_plane_split", "bielliptic_plane_change"]
