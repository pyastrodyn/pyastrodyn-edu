"""Equations of relative motion (Lecture 8): close rendezvous.

A chief (the target) moves on a Keplerian reference orbit; a deputy (the
chaser) moves close to it. The relative position rho = r_d - r_c is described
in the Hill vector base of the chief: x radial, y along the transversal
direction (along-track), z along the angular momentum (cross-track).

Three levels of the same model:

- the exact difference of the two Keplerian accelerations;
- its linearization in rho / r_c (gravity gradient), written in the rotating
  Hill frame of a chief on an elliptic orbit: linear equations with
  time-varying coefficients; with the true anomaly as independent variable
  and scaled coordinates they are the Tschauner-Hempel equations;
- the circular case: the Hill-Clohessy-Wiltshire equations, with constant
  coefficients.

Units: any consistent system (in the examples: km, s, km^3/s^2).
"""

import numpy as np

from ._util import dot, norm

__all__ = ["relative_acceleration_exact", "gravity_gradient_acceleration", "relative_state_hill",
           "lerm_derivatives", "tschauner_hempel_derivatives", "hcw_derivatives", "hcw_propagate",
           "hcw_drift_rate", "hcw_radial_offset"]


def relative_acceleration_exact(rho_N, r_c_N, mu):
    """Exact relative acceleration of the deputy with respect to the chief (inertial derivative).

    Parameters
    ----------
    rho_N : ndarray, shape (3,)
        Position of the deputy relative to the chief, inertial components.
    r_c_N : ndarray, shape (3,)
        Position of the chief relative to the Primary, inertial components.
    mu : float
        Gravitational parameter of the Primary.

    Returns
    -------
    a_N : ndarray, shape (3,)
        Second derivative of rho in the inertial frame:
        -mu (r_c + rho) / |r_c + rho|^3 + mu r_c / r_c^3.

    References
    ----------
    Alfriend, Vadali, Gurfil, How, Breger, *Spacecraft Formation Flying*,
    chapter 4. Lecture 8, close rendezvous: the relative equations of motion.
    """
    rho_N, r_c_N = np.asarray(rho_N, float), np.asarray(r_c_N, float)
    r_d_N = r_c_N + rho_N
    return -mu * r_d_N / norm(r_d_N) ** 3 + mu * r_c_N / norm(r_c_N) ** 3


def gravity_gradient_acceleration(rho_N, r_c_N, mu):
    """Relative acceleration linearized in rho / r_c: the gravity gradient of a point mass.

    Parameters
    ----------
    rho_N, r_c_N : ndarray, shape (3,)
        As in :func:`relative_acceleration_exact`.
    mu : float
        Gravitational parameter of the Primary.

    Returns
    -------
    a_N : ndarray, shape (3,)
        -(mu / r_c^3) [rho - 3 (e_r . rho) e_r], with e_r the radial unit vector
        of the chief.

    References
    ----------
    Lecture 8, close rendezvous (gravity-gradient equation).

    Notes
    -----
    First-order Taylor expansion of r / r^3 about r_c. The error is of the
    order of (rho / r_c)^2 times mu / r_c^2.
    """
    rho_N, r_c_N = np.asarray(rho_N, float), np.asarray(r_c_N, float)
    r_c = norm(r_c_N)
    e_r = r_c_N / r_c
    return -mu / r_c**3 * (rho_N - 3.0 * dot(e_r, rho_N) * e_r)


def relative_state_hill(r_c_N, v_c_N, r_d_N, v_d_N):
    """Relative position and velocity of the deputy in the rotating Hill frame of the chief.

    Parameters
    ----------
    r_c_N, v_c_N : ndarray, shape (3,)
        Inertial position and velocity of the chief.
    r_d_N, v_d_N : ndarray, shape (3,)
        Inertial position and velocity of the deputy.

    Returns
    -------
    state_H : ndarray, shape (6,)
        (x, y, z, x_dot, y_dot, z_dot): components in the Hill vector base of the
        chief, with the time derivatives taken in the rotating Hill frame.

    References
    ----------
    Lecture 8, close rendezvous: in the Hill frame of the chief. Part 1,
    transport theorem.

    Notes
    -----
    The Hill frame rotates with the angular velocity h / r^2 along the
    angular momentum of the chief: the velocity seen in it is the inertial
    relative velocity minus omega x rho.
    """
    r_c_N, v_c_N = np.asarray(r_c_N, float), np.asarray(v_c_N, float)
    rho_N = np.asarray(r_d_N, float) - r_c_N
    drho_N = np.asarray(v_d_N, float) - v_c_N
    h_N = np.cross(r_c_N, v_c_N)
    r = norm(r_c_N)
    e_x = r_c_N / r
    e_z = h_N / norm(h_N)
    e_y = np.cross(e_z, e_x)
    omega_N = h_N / r**2
    vel_N = drho_N - np.cross(omega_N, rho_N)
    C = np.vstack((e_x, e_y, e_z))
    return np.concatenate((C @ rho_N, C @ vel_N))


def lerm_derivatives(state_H, r_c, f_dot, f_ddot, mu):
    """Linearized equations of relative motion in the Hill frame of a chief on any Keplerian orbit.

    Parameters
    ----------
    state_H : ndarray, shape (6,)
        (x, y, z, x_dot, y_dot, z_dot) in the Hill frame of the chief.
    r_c : float
        Radius of the chief at this instant.
    f_dot, f_ddot : float
        First and second time derivative of the true anomaly of the chief:
        f_dot = h / r_c^2, f_ddot = -2 f_dot r_c_dot / r_c.
    mu : float
        Gravitational parameter of the Primary.

    Returns
    -------
    d_state : ndarray, shape (6,)
        Time derivative of the state:
        x_ddot =  2 f_dot y_dot + f_ddot y + f_dot^2 x + 2 mu x / r_c^3,
        y_ddot = -2 f_dot x_dot - f_ddot x + f_dot^2 y - mu y / r_c^3,
        z_ddot = -mu z / r_c^3.

    References
    ----------
    Alfriend et al., *Spacecraft Formation Flying*, chapter 4;
    Schaub and Junkins, *Analytical Mechanics of Space Systems*, chapter 14.
    Lecture 8, close rendezvous: in the Hill frame of the chief.
    """
    x, y, z, xd, yd, zd = np.asarray(state_H, float)
    k = mu / r_c**3
    return np.array([xd, yd, zd,
                     2.0 * f_dot * yd + f_ddot * y + f_dot**2 * x + 2.0 * k * x,
                     -2.0 * f_dot * xd - f_ddot * x + f_dot**2 * y - k * y,
                     -k * z])


def tschauner_hempel_derivatives(f, state_bar, e):
    """Tschauner-Hempel equations: relative motion about an elliptic orbit, in the true anomaly.

    Parameters
    ----------
    f : float
        True anomaly of the chief, rad (the independent variable).
    state_bar : ndarray, shape (6,)
        Scaled coordinates and their derivatives with respect to f:
        (x_bar, y_bar, z_bar, x_bar', y_bar', z_bar'), with
        x_bar = (1 + e cos f) x, and so on.
    e : float
        Eccentricity of the orbit of the chief (0 <= e < 1).

    Returns
    -------
    d_state : ndarray, shape (6,)
        Derivative with respect to f:
        x_bar'' = 2 y_bar' + 3 x_bar / (1 + e cos f),
        y_bar'' = -2 x_bar',
        z_bar'' = -z_bar.

    References
    ----------
    Tschauner and Hempel, Astronautica Acta 11, 1965; Alfriend et al.,
    *Spacecraft Formation Flying*, chapter 5. Lecture 8, the Tschauner-Hempel
    equations.

    Notes
    -----
    To go back to the physical state: x = x_bar / rho, with rho = 1 + e cos f,
    and x_dot = f_dot (x_bar' rho + x_bar e sin f) / rho^2 (the same for y, z).
    """
    xb, yb, zb, xp, yp, zp = np.asarray(state_bar, float)
    rho = 1.0 + e * np.cos(f)
    return np.array([xp, yp, zp, 2.0 * yp + 3.0 * xb / rho, -2.0 * xp, -zb])


def hcw_derivatives(state_H, n):
    """Hill-Clohessy-Wiltshire equations: relative motion about a circular orbit.

    Parameters
    ----------
    state_H : ndarray, shape (6,)
        (x, y, z, x_dot, y_dot, z_dot) in the Hill frame of the chief.
    n : float
        Mean motion of the chief, rad per unit of time.

    Returns
    -------
    d_state : ndarray, shape (6,)
        x_ddot = 2 n y_dot + 3 n^2 x, y_ddot = -2 n x_dot, z_ddot = -n^2 z.

    References
    ----------
    Clohessy and Wiltshire, Journal of the Aerospace Sciences 27, 1960;
    Curtis, chapter 7; Vallado, chapter 6. Lecture 8, the
    Hill-Clohessy-Wiltshire equations.
    """
    x, y, z, xd, yd, zd = np.asarray(state_H, float)
    return np.array([xd, yd, zd, 2.0 * n * yd + 3.0 * n**2 * x, -2.0 * n * xd, -n**2 * z])


def hcw_propagate(state0_H, n, t):
    """Closed-form solution of the Hill-Clohessy-Wiltshire equations.

    Parameters
    ----------
    state0_H : ndarray, shape (6,)
        Initial state (x, y, z, x_dot, y_dot, z_dot) in the Hill frame.
    n : float
        Mean motion of the chief.
    t : float
        Time elapsed.

    Returns
    -------
    state_H : ndarray, shape (6,)
        State at the time t.

    References
    ----------
    Curtis, chapter 7; Vallado, chapter 6. Lecture 8, the general motion
    in the orbital plane.

    Notes
    -----
    The only term that grows with time is in y: -(6 n x0 + 3 y0_dot) t.
    """
    x0, y0, z0, xd0, yd0, zd0 = np.asarray(state0_H, float)
    s, c = np.sin(n * t), np.cos(n * t)
    x = (4.0 - 3.0 * c) * x0 + s / n * xd0 + 2.0 / n * (1.0 - c) * yd0
    y = 6.0 * (s - n * t) * x0 + y0 - 2.0 / n * (1.0 - c) * xd0 + (4.0 * s - 3.0 * n * t) / n * yd0
    z = c * z0 + s / n * zd0
    xd = 3.0 * n * s * x0 + c * xd0 + 2.0 * s * yd0
    yd = -6.0 * n * (1.0 - c) * x0 - 2.0 * s * xd0 + (4.0 * c - 3.0) * yd0
    zd = -n * s * z0 + c * zd0
    return np.array([x, y, z, xd, yd, zd])


def hcw_radial_offset(state0_H, n):
    """Mean radial offset of a Hill-Clohessy-Wiltshire trajectory: the center of the relative ellipse.

    Parameters
    ----------
    state0_H : ndarray, shape (6,)
        State in the Hill frame.
    n : float
        Mean motion of the chief.

    Returns
    -------
    x_c : float
        4 x + 2 y_dot / n: constant along the motion. To first order it is the
        difference of the semimajor axes of deputy and chief.

    References
    ----------
    Lecture 8, what the equations say without solving them.
    """
    s = np.asarray(state0_H, float)
    return 4.0 * s[0] + 2.0 * s[4] / n


def hcw_drift_rate(state0_H, n):
    """Secular along-track drift rate of a Hill-Clohessy-Wiltshire trajectory.

    Parameters
    ----------
    state0_H : ndarray, shape (6,)
        State in the Hill frame.
    n : float
        Mean motion of the chief.

    Returns
    -------
    y_dot_secular : float
        -(6 n x + 3 y_dot) = -(3/2) n x_c, with x_c the mean radial offset. It
        vanishes for y_dot = -2 n x (equal semimajor axes).

    References
    ----------
    Lecture 8, what the equations say without solving them. Over one
    revolution the drift is -3 pi x_c: the phasing rule of the same lecture.
    """
    return -1.5 * n * hcw_radial_offset(state0_H, n)
