"""Maneuvers 2 (second part): launch into a given orbital plane.

Any consistent unit system; angles in radians. Every scalar argument may be
one value or an array of n values.

Azimuth: angle of the horizontal velocity from the north, positive toward
the east. Latitude: positive toward the north.
"""

import numpy as np


def launch_inclination(latitude, azimuth):
    """Inclination of the orbit reached with a given azimuth of the inertial velocity.

    Parameters
    ----------
    latitude : latitude of the injection point
    azimuth : azimuth of the horizontal inertial velocity there

    Returns
    -------
    i : inclination, from cos(i) = cos(latitude) sin(azimuth)

    References
    ----------
    Vallado, *Fundamentals of Astrodynamics and Applications*; Curtis,
    *Orbital Mechanics for Engineering Students*.
    Lecture 8, launch: azimuth and inclination.
    """
    return np.arccos(np.cos(latitude) * np.sin(azimuth))


def launch_azimuth(i, latitude):
    """Azimuths of the inertial velocity that give the inclination i.

    Parameters
    ----------
    i : inclination of the orbit
    latitude : latitude of the injection point

    Returns
    -------
    azimuth_north : azimuth of the launch toward the north (from -pi/2 to pi/2)
    azimuth_south : azimuth of the launch toward the south, pi - azimuth_north

    References
    ----------
    Vallado, *Fundamentals of Astrodynamics and Applications*; Curtis,
    *Orbital Mechanics for Engineering Students*.
    Lecture 8, launch: azimuth and inclination.

    Notes
    -----
    The result is nan when the inclination cannot be reached directly from
    that latitude, i.e. when i < |latitude| or i > pi - |latitude|. For a
    retrograde orbit azimuth_north is negative (toward the west).
    """
    sin_azimuth = np.asarray(np.cos(i) / np.cos(latitude), dtype=float)
    with np.errstate(invalid="ignore"):
        azimuth_north = np.arcsin(sin_azimuth)        # nan outside [-1, 1]
    return azimuth_north, np.pi - azimuth_north


def site_speed(latitude, radius, omega):
    """Eastward inertial speed of a point fixed to the surface of a rotating body.

    Parameters
    ----------
    latitude : latitude of the point
    radius : radius of the body
    omega : rotation rate of the body, rad per unit of time

    Returns
    -------
    omega * radius * cos(latitude)

    References
    ----------
    Curtis, *Orbital Mechanics for Engineering Students*.
    Lecture 8, launch: the contribution of the rotation of the Earth.
    """
    return omega * radius * np.cos(latitude)


def launch_window_angle(i, latitude):
    """Angle from the ascending node to the meridian of the site, when the site is in the orbital plane.

    Parameters
    ----------
    i : inclination of the orbit
    latitude : latitude of the launch site

    Returns
    -------
    delta_alpha, with sin(delta_alpha) = tan(latitude) / tan(i)

    References
    ----------
    Vallado, *Fundamentals of Astrodynamics and Applications*.
    Lecture 8, when to launch: the launch window.

    Notes
    -----
    The site crosses the orbital plane when its local sidereal angle is
    raan + delta_alpha (launch toward the north) or raan + pi - delta_alpha
    (launch toward the south). The result is nan if i < |latitude| or
    i > pi - |latitude|.
    """
    sine = np.asarray(np.tan(latitude) / np.tan(i), dtype=float)
    with np.errstate(invalid="ignore"):
        return np.arcsin(sine)


__all__ = ["launch_inclination", "launch_azimuth", "site_speed", "launch_window_angle"]
