"""Tests of the validation problems.

Two kinds of test:

1. Regression: the library still returns the stored expected results.
2. Independent check: each problem is verified by a second route that does not
   repeat the computation of its ``solve`` function (a different method, a
   conservation law, or a reconstruction from states).
"""

import numpy as np
import pytest

import pyastrodyn_edu as ad
from pyastrodyn_edu import validation

DEG = np.pi / 180.0
EXPECTED = validation.expected()
IDS = [p.id for p in validation.PROBLEMS]


def solved(problem_id):
    problem = validation.get(problem_id)
    return problem.values(), problem.results()


@pytest.mark.parametrize("problem_id", IDS)
def test_library_reproduces_the_stored_results(problem_id):
    problem = validation.get(problem_id)
    results = validation.to_plain(problem.results())
    assert results.keys() == EXPECTED[problem_id].keys()
    for name, value in results.items():
        if isinstance(value, (str, bool)):
            assert value == EXPECTED[problem_id][name]
        else:
            # Each problem states how closely its results are reproducible.
            assert np.allclose(value, EXPECTED[problem_id][name], rtol=problem.rtol, atol=1e-9), name


def test_every_problem_has_units_for_every_result_and_an_independent_check():
    checks = {name[len("test_independent_"):].replace("_", "-") for name in globals()
              if name.startswith("test_independent_")}
    for p in validation.PROBLEMS:
        assert set(p.result_units) == set(p.results()), p.id
        assert p.id in checks, f"{p.id} has no independent check"


# --- Independent checks, one per problem -------------------------------------


def test_independent_L1_1():
    g, res = solved("L1-1")
    r_N, v_N = ad.propagate_numerical(g["r_N"], g["v_N"], [3000.0], g["mu"])
    h = np.linalg.norm(np.cross(r_N[0], v_N[0]))
    energy = 0.5 * v_N[0] @ v_N[0] - g["mu"] / np.linalg.norm(r_N[0])
    assert np.isclose(h, res["h"], rtol=1e-10) and np.isclose(energy, res["energy"], rtol=1e-10)
    # Eccentricity from energy and angular momentum, not from the eccentricity vector.
    assert np.isclose(np.sqrt(1 + 2 * energy * h**2 / g["mu"] ** 2), res["e"], rtol=1e-9)
    assert res["a"] > 0 and res["e"] < 1


def test_independent_L1_2():
    g, res = solved("L1-2")
    r_N, v_N = ad.propagate_kepler_rv(g["r_N"], g["v_N"], g["t"], g["mu"])
    assert np.allclose(res["r_N"], r_N, atol=1e-5)  # 1 cm
    assert np.allclose(res["v_N"], v_N, atol=1e-8)


def test_independent_L1_3():
    g, res = solved("L1-3")
    r0_N, v0_N, mu, T = np.array(g["r_N"]), np.array(g["v_N"]), g["mu"], res["period"]
    assert 13.0 < res["ratio"] < 19.0                       # order 4: about 2^4
    # Halving the step once more divides the error by about 16 again.
    n = 2 * g["steps_fine"]
    _, r_N, _ = ad.propagate_rk4(r0_N, v0_N, T / n, n, mu)
    assert 13.0 < res["error_fine"] / np.linalg.norm(r_N[-1] - r0_N) < 19.0
    # Same error when measured against the solution of Kepler's equation.
    r_exact_N, _ = ad.propagate_kepler_rv(r0_N, v0_N, T, mu)
    _, r_N, _ = ad.propagate_rk4(r0_N, v0_N, T / g["steps_fine"], g["steps_fine"], mu)
    assert np.isclose(np.linalg.norm(r_N[-1] - r_exact_N), res["error_fine"], rtol=1e-4)
    # The period itself, from the mean motion.
    a = ad.rv2coe(r0_N, v0_N, mu)[0]
    assert np.isclose(T * ad.mean_motion(a, mu), 2 * np.pi)


def test_independent_L1_4():
    g, res = solved("L1-4")
    r0_N, v0_N, mu = np.array(g["r_N"]), np.array(g["v_N"]), g["mu"]
    a = ad.rv2coe(r0_N, v0_N, mu)[0]
    t_end = g["revolutions"] * ad.period(a, mu)
    assert res["error_loose"] > 100 * res["error_medium"] > 100 * 10 * res["error_tight"] > 0
    # The error is much larger than the tolerance times the size of the orbit:
    # the tolerance bounds each step, and the errors of the steps add up.
    for name in ("loose", "medium", "tight"):
        assert res["error_" + name] > 10 * g["rtol_" + name] * a
    energy0 = ad.specific_energy(r0_N, v0_N, mu)
    drifts = []
    for name in ("loose", "medium", "tight"):
        r_N, v_N = ad.propagate_numerical(r0_N, v0_N, [t_end], mu, rtol=g["rtol_" + name])
        drifts.append(abs(ad.specific_energy(r_N[0], v_N[0], mu) / energy0 - 1))
        r_exact_N, _ = ad.propagate_kepler_rv(r0_N, v0_N, t_end, mu)
        assert np.isclose(np.linalg.norm(r_N[0] - r_exact_N), res["error_" + name], rtol=1e-2)
    assert drifts[0] > drifts[1] > drifts[2]


def test_independent_L1_5():
    g, res = solved("L1-5")
    R, mu = g["r_surface"], g["mu"]
    assert np.isclose(res["ratio_low"], 100 * (R / (R + g["altitude_low"])) ** 2)
    assert np.isclose(res["ratio_geo"], 100 * (R / g["r_geo"]) ** 2)
    direction = np.array([0.36, -0.48, 0.8])                                             # a unit vector
    for name, r in (("g_surface", R), ("g_low", R + g["altitude_low"]), ("g_geo", g["r_geo"])):
        xdot_N = ad.twobody_eom(0.0, np.concatenate((r * direction, [0.0, 0.0, 0.0])), mu)
        assert np.isclose(np.linalg.norm(xdot_N[3:]) * 1e3, res[name])
    assert np.isclose(ad.gravitational_acceleration(res["r_half"], mu) * 1e3, 0.5 * res["g_surface"])
    assert 9.80 < res["g_surface"] < 9.83


def test_independent_L2_1():
    g, res = solved("L2-1")
    r_p, r_a = g["R"] + g["perigee_altitude"], g["R"] + g["apogee_altitude"]
    assert np.isclose(r_p * res["v_perigee"], r_a * res["v_apogee"])
    assert np.isclose(res["v_perigee"] ** 2 / 2 - g["mu"] / r_p, res["v_apogee"] ** 2 / 2 - g["mu"] / r_a)
    assert np.isclose(res["a"] * (1 - res["e"]), r_p)
    # Period by numerical integration of half an orbit from perigee to apogee.
    r_N, _ = ad.propagate_numerical([r_p, 0, 0], [0, res["v_perigee"], 0], [res["period"] / 2], g["mu"])
    assert np.allclose(r_N[0], [-r_a, 0, 0], atol=1e-4)


def test_independent_L2_2():
    g, res = solved("L2-2")
    gamma = g["flight_path_angle"] * DEG
    r_N = np.array([g["r"], 0.0, 0.0])
    v_N = g["v"] * np.array([np.sin(gamma), np.cos(gamma), 0.0])
    a, e, *_ = ad.rv2coe(r_N, v_N, g["mu"])
    assert np.isclose(e, res["e"]) and a < 0 and res["orbit_type"] == "hyperbolic"
    assert np.isclose(res["v_infinity"], np.sqrt(-g["mu"] / a))
    assert g["v"] > res["v_escape"] and res["energy"] > 0


def test_independent_L2_3():
    g, res = solved("L2-3")
    p, mu, r = g["p"], g["mu"], g["r_sample"]
    h = np.sqrt(mu * p)
    assert np.isclose(res["V_min"], -mu / (2 * p)) and np.isclose(res["energy_circular"], res["V_min"])
    grid = np.linspace(0.5 * p, 2.0 * p, 300001)
    assert np.isclose(grid[np.argmin(ad.effective_potential(grid, h, mu))], p, rtol=1e-5)   # the minimum is at r = p
    for name, e in (("circular", 0.0), ("elliptic", g["e_elliptic"]), ("parabolic", 1.0), ("hyperbolic", g["e_hyperbolic"])):
        assert np.isclose(res["periapsis_" + name], p / (1 + e))
        if name == "circular":
            continue
        # The state at the sample distance, from the orbit equation; its radial speed and its energy.
        f = np.arccos((p / r - 1) / e)
        radial_speed = mu / h * e * np.sin(f)
        assert np.isclose(res["radial_speed_" + name], radial_speed)
        speed2 = radial_speed**2 + (h / r) ** 2
        assert np.isclose(0.5 * speed2 - mu / r, res["energy_" + name], atol=1e-9)
    assert np.isclose(res["apoapsis_elliptic"], p / (1 - g["e_elliptic"]))
    assert np.isclose(res["v_infinity_hyperbolic"], mu / h * np.sqrt(g["e_hyperbolic"] ** 2 - 1))
    assert res["periapsis_hyperbolic"] > ad.R_EARTH                                      # every orbit clears the Earth


def test_independent_L3_1():
    g, res = solved("L3-1")
    assert np.isclose(res["v"], 2 * np.pi * res["r"] / g["sidereal_day"])
    assert np.isclose(ad.period(res["r"], g["mu"]), g["sidereal_day"])
    # Gravity supplies the centripetal acceleration.
    assert np.isclose(g["mu"] / res["r"] ** 2, res["v"] ** 2 / res["r"])
    assert 35700.0 < res["altitude"] < 35900.0


def test_independent_L3_2():
    _, res = solved("L3-2")
    assert np.isclose(res["period_canonical"], 2 * np.pi)
    assert np.isclose(res["speed_canonical"], 1.0) and np.isclose(res["mu_canonical"], 1.0)
    assert np.isclose(res["period"], 2 * np.pi * res["time_unit"])


def test_independent_L4_1():
    g, res = solved("L4-1")
    a, e, mu = g["a"], g["e"], g["mu"]
    r_p = a * (1 - e)
    v_p = np.sqrt(mu * (2 / r_p - 1 / a))
    r_N, _ = ad.propagate_numerical([r_p, 0, 0], [0, v_p, 0], [g["t"]], mu)
    assert np.isclose(np.linalg.norm(r_N[0]), res["r"], rtol=1e-9)
    assert np.isclose(np.arctan2(r_N[0, 1], r_N[0, 0]) / DEG, res["f"], rtol=1e-9)
    E = res["E"] * DEG
    assert np.isclose(E - e * np.sin(E), res["M"] * DEG)  # Kepler's equation
    assert np.isclose(a * (1 - e * np.cos(E)), res["r"])    # distance from E


def test_independent_L4_2():
    g, res = solved("L4-2")
    a, e, mu = g["a"], g["e"], g["mu"]
    assert np.isclose(res["t2"], res["period"] / 2)
    f_end = ad.propagate_kepler(a, e, g["f1"] * DEG, res["time_of_flight"], mu)
    assert np.isclose(f_end / DEG, g["f2"])
    # Numerical integration between the two points.
    r1_N, v1_N = ad.coe2rv(a, e, 0, 0, 0, g["f1"] * DEG, mu)
    r_N, _ = ad.propagate_numerical(r1_N, v1_N, [res["time_of_flight"]], mu)
    assert np.allclose(r_N[0], [-a * (1 + e), 0, 0], atol=1e-3)


def test_independent_L4_3():
    g, res = solved("L4-3")
    a, e = g["a"], g["e"]
    M, E, f = res["M"] * DEG, res["E"] * DEG, res["f"] * DEG
    assert np.isclose(res["M"], 360.0 * g["fraction"])
    assert np.isclose(E - e * np.sin(E), M)                                              # Kepler's equation
    assert np.isclose(np.tan(f / 2), np.sqrt((1 + e) / (1 - e)) * np.tan(E / 2))         # half-angle relation
    assert M < E < f                                                                     # first half of the orbit
    # Search of the largest difference on a fine grid, with a numerical integration for the true anomaly.
    grid = np.linspace(0.0, np.pi, 200001)
    difference = ad.M2f(grid, e) - grid
    k = np.argmax(difference)
    assert np.isclose(difference[k] / DEG, res["largest_difference"], rtol=1e-8)
    assert np.isclose(grid[k] / DEG, res["M_at_largest"], atol=2e-3)
    r = a * (1 - e**2) / (1 + e * np.cos(res["f_at_largest"] * DEG))
    assert np.isclose(r, a * (1 - e**2) ** 0.25)
    r_p = a * (1 - e)
    r_N, _ = ad.propagate_numerical([r_p, 0, 0], [0, np.sqrt(g["mu"] * (2 / r_p - 1 / a)), 0], [res["time_at_largest"]], g["mu"])
    assert np.isclose(np.arctan2(r_N[0, 1], r_N[0, 0]) / DEG, res["f_at_largest"], rtol=1e-8)


def test_independent_L5_1():
    g, res = solved("L5-1")
    r_N, v_N, mu = np.array(res["r_N"]), np.array(res["v_N"]), g["mu"]
    p = g["a"] * (1 - g["e"] ** 2)
    assert np.isclose(np.linalg.norm(r_N), p / (1 + g["e"] * np.cos(g["f"] * DEG)))
    assert np.isclose(v_N @ v_N / 2 - mu / np.linalg.norm(r_N), -mu / (2 * g["a"]))
    h_N = np.cross(r_N, v_N)
    assert np.isclose(np.linalg.norm(h_N), np.sqrt(mu * p))
    assert np.isclose(np.arccos(h_N[2] / np.linalg.norm(h_N)) / DEG, g["i"])
    node_N = np.cross([0, 0, 1], h_N)
    assert np.isclose(np.arctan2(node_N[1], node_N[0]) / DEG, g["raan"])
    # Height above the equatorial plane from the argument of latitude.
    arglat = (g["argp"] + g["f"]) * DEG
    assert np.isclose(r_N[2], np.linalg.norm(r_N) * np.sin(arglat) * np.sin(g["i"] * DEG))


def test_independent_L5_2():
    g, res = solved("L5-2")
    r_N, v_N = ad.coe2rv(res["a"], res["e"], res["i"] * DEG, res["raan"] * DEG,
                         res["argp"] * DEG, res["f"] * DEG, g["mu"])
    assert np.allclose(r_N, g["r_N"], atol=1e-8) and np.allclose(v_N, g["v_N"], atol=1e-11)


def test_independent_L5_3():
    g, res = solved("L5-3")
    r_N, v_N = ad.coe2rv(g["a"], g["e"], g["i"] * DEG, g["raan"] * DEG, g["argp"] * DEG,
                         (g["f"] + g["df"]) * DEG, g["mu"])
    assert np.allclose(res["r_N"], r_N, atol=1e-8) and np.allclose(res["v_N"], v_N, atol=1e-11)
    assert np.isclose(res["F"] * res["Gdot"] - res["G"] * res["Fdot"], 1.0)


# --- Lecture 6 ---------------------------------------------------------------


def test_independent_L6_1():
    g, res = solved("L6-1")
    mu = g["mu"]
    # Numerical propagation arc by arc: stop at each burn, add the impulse, restart.
    r_N, v_N = ad.coe2rv(g["r0"], 0.0, 0.0, 0.0, 0.0, g["theta_start"] * DEG, mu)
    r_N, v_N = (x[0] for x in ad.propagate_numerical(r_N, v_N, [res["t1"]], mu))
    assert np.allclose(r_N, [g["r0"], 0.0, 0.0], atol=1e-5)
    v_N = ad.apply_impulse(r_N, v_N, res["dv1_H"])
    r_N, v_N = (x[0] for x in ad.propagate_numerical(r_N, v_N, [res["t2"] - res["t1"]], mu))
    assert np.isclose(np.linalg.norm(r_N), res["r_burn2"])
    assert np.isclose(np.degrees(np.arctan2(r_N[1], r_N[0])), g["theta_2"])
    v_N = ad.apply_impulse(r_N, v_N, res["dv2_H"])
    a, e, _, _, argp, _ = ad.rv2coe(r_N, v_N, mu)
    assert np.isclose(e, g["e2"]) and np.isclose(a, res["a2"])
    r_N, v_N = (x[0] for x in ad.propagate_numerical(r_N, v_N, [res["t_end"] - res["t2"]], mu))
    assert np.allclose(r_N, res["r_end_N"], atol=1e-4)
    assert np.allclose(v_N, res["v_end_N"], atol=1e-8)


def test_independent_L6_2():
    g, res = solved("L6-2")
    ve = g["isp"] * g["g0"]
    one_burn = g["m0"] * (1.0 - np.exp(-(g["dv1"] + g["dv2"]) / ve))
    assert np.isclose(res["propellant_total"], one_burn)
    # The other order: second impulse first.
    m1 = g["m0"] - res["propellant_2_if_first"]
    other_order = res["propellant_2_if_first"] + m1 * (1.0 - np.exp(-g["dv1"] / ve))
    assert np.isclose(res["propellant_total"], other_order)
    assert res["propellant_2"] < res["propellant_2_if_first"]


def test_independent_L6_3():
    g, res = solved("L6-3")
    assert np.isclose(res["exhaust_velocity"] * np.log(g["m0"] / res["final_mass"]), g["dv"])
    assert np.isclose(res["propellant_mass"] + res["final_mass"], g["m0"])
    assert np.isclose(res["mass_ratio"], g["m0"] / res["final_mass"])


def test_independent_L6_4():
    g, res = solved("L6-4")
    f2 = res["f2"] * DEG
    r2_N, v2_N = ad.coe2rv(g["a2"], g["e2"], 0, 0, 0, f2, g["mu"])
    _, v1_N = ad.coe2rv(g["r1"], 0, 0, 0, 0, f2, g["mu"])
    assert res["intersect"] is True
    assert np.isclose(np.linalg.norm(r2_N), g["r1"])
    assert np.isclose(np.linalg.norm(v2_N - v1_N), res["dv"])
    assert np.isclose(np.linalg.norm(v2_N), res["v2"]) and np.isclose(np.linalg.norm(v1_N), res["v1"])


def test_independent_L6_5():
    g, res = solved("L6-5")
    r0_N, v0_N = ad.coe2rv(g["a"], g["e"], g["i"] * DEG, g["raan"] * DEG, g["argp"] * DEG,
                           g["f"] * DEG, g["mu"])
    r_N, v_N = ad.coe2rv(res["a"], res["e"], res["i"] * DEG, res["raan"] * DEG, res["argp"] * DEG,
                         res["f"] * DEG, g["mu"])
    assert np.allclose(r_N, r0_N, atol=1e-7)  # the position does not change
    dv_N = v_N - v0_N
    assert np.isclose(np.linalg.norm(dv_N), np.linalg.norm(g["dv_H"]))
    radial_N = r0_N / np.linalg.norm(r0_N)
    normal_N = np.cross(r0_N, v0_N) / np.linalg.norm(np.cross(r0_N, v0_N))
    assert np.isclose(dv_N @ radial_N, g["dv_H"][0]) and np.isclose(dv_N @ normal_N, g["dv_H"][2])


# --- Checks on all the problems ----------------------------------------------


def test_every_orbit_of_the_problems_stays_above_the_atmosphere():
    """A validation problem must describe an orbit that can exist."""
    mu, R = ad.MU_EARTH, ad.R_EARTH
    perigee_altitudes = {}
    for problem_id in ("L1-1", "L5-2"):
        g = validation.get(problem_id).values()
        a, e, *_ = ad.rv2coe(g["r_N"], g["v_N"], mu)
        perigee_altitudes[problem_id] = a * (1 - e) - R
    for problem_id, (a_name, e_name) in {"L4-1": ("a", "e"), "L4-2": ("a", "e"), "L4-3": ("a", "e"),
                                         "L5-1": ("a", "e"), "L6-4": ("a2", "e2")}.items():
        if problem_id not in IDS:                            # a problem of a lecture that is not in this release
            continue
        g = validation.get(problem_id).values()
        perigee_altitudes[problem_id] = g[a_name] * (1 - g[e_name]) - R
    g = validation.get("L2-2").values()
    gamma = np.radians(g["flight_path_angle"])
    a, e, *_ = ad.rv2coe([g["r"], 0, 0], g["v"] * np.array([np.sin(gamma), np.cos(gamma), 0]), mu)
    perigee_altitudes["L2-2"] = a * (1 - e) - R
    for problem_id, altitude in perigee_altitudes.items():
        assert altitude > 150.0, (problem_id, altitude)


# --- Lecture 7 ---------------------------------------------------------------


def rotate(vector, axis, angle):
    """Rotate a vector about a unit axis (Rodrigues' formula)."""
    return (vector * np.cos(angle) + np.cross(axis, vector) * np.sin(angle)
            + axis * np.dot(axis, vector) * (1.0 - np.cos(angle)))


def test_independent_L7_1():
    g, res = solved("L7-1")
    r = g["R"] + g["altitude"]
    v = np.sqrt(g["mu"] / r)
    assert np.isclose(res["p"], r)                       # the angular momentum did not change
    assert np.isclose(res["e"], g["dv_radial"] / v)
    assert np.isclose(res["f"], 90.0)
    p, e = r, g["dv_radial"] / v
    assert np.isclose(res["perigee_altitude"], p / (1 + e) - g["R"])
    assert np.isclose(res["apogee_altitude"], p / (1 - e) - g["R"])
    assert np.isclose(res["a_change"], p / (1 - e**2) - r)


def test_independent_L7_2():
    g, res = solved("L7-2")
    mu = g["mu"]
    r_N, v_N = ad.coe2rv(g["a"], g["e"], g["i"] * DEG, g["raan"] * DEG, g["argp"] * DEG, g["f"] * DEG, mu)
    r = np.linalg.norm(r_N)
    radial_N = r_N / r
    normal_N = np.cross(r_N, v_N) / np.linalg.norm(np.cross(r_N, v_N))
    transverse_N = np.cross(normal_N, radial_N)
    dv_N = g["dv_H"][0] * radial_N + g["dv_H"][1] * transverse_N + g["dv_H"][2] * normal_N

    # Closed-form changes of the three integrals of motion, written out here.
    h_new_N = np.cross(r_N, v_N) + np.cross(r_N, dv_N)
    energy_new = ad.specific_energy(r_N, v_N, mu) + v_N @ dv_N + 0.5 * dv_N @ dv_N
    e_change_N = ((2.0 * v_N @ dv_N + dv_N @ dv_N) * r_N - (r_N @ dv_N) * v_N
                  - (r_N @ v_N + r_N @ dv_N) * dv_N) / mu
    e_new_N = ad.eccentricity_vector(r_N, v_N, mu) + e_change_N

    # The same quantities from the new elements of the library.
    r2_N, v2_N = ad.coe2rv(res["a"], res["e"], res["i"] * DEG, res["raan"] * DEG, res["argp"] * DEG,
                           res["f"] * DEG, mu)
    assert np.allclose(r2_N, r_N, atol=1e-7)                         # the position does not change
    assert np.allclose(np.cross(r2_N, v2_N), h_new_N)
    assert np.isclose(-mu / (2.0 * res["a"]), energy_new)
    assert np.allclose(ad.eccentricity_vector(r2_N, v2_N, mu), e_new_N, atol=1e-12)
    assert np.isclose(np.linalg.norm(e_new_N), res["e"])
    assert np.isclose(res["p"], h_new_N @ h_new_N / mu)

    # The inverse problem: four impulses, each gives the same a, p and i.
    candidates = validation.impulses_for_a_p_i(r_N, v_N, res["a"], res["p"], res["i"] * DEG, mu)
    assert candidates.shape == (4, 3)
    for dv_H in candidates:
        a, e, i, *_ = ad.rv2coe(r_N, ad.apply_impulse(r_N, v_N, dv_H), mu)
        assert np.isclose(a, res["a"]) and np.isclose(a * (1.0 - e**2), res["p"]) and np.isclose(i, res["i"] * DEG)
    assert np.allclose(res["inverse_dv_H_recovered"], g["dv_H"], atol=1e-10)
    assert np.allclose(np.sort(res["inverse_dv_magnitudes"]), np.sort(np.linalg.norm(candidates, axis=1)))


def test_independent_L7_3():
    g, res = solved("L7-3")
    r_p = g["R"] + g["perigee_altitude"]
    assert np.isclose(res["perigee_altitude_new"], g["perigee_altitude"])
    dv = ad.apse_change_dv(r_p, g["R"] + g["apogee_altitude"], g["R"] + res["apogee_altitude_new"], g["mu"])
    assert np.isclose(dv, g["dv_H"][1])
    assert res["apogee_altitude_new"] > g["apogee_altitude"]


def test_independent_L7_4():
    g, res = solved("L7-4")
    mu, r = g["mu"], g["R"] + g["altitude"]
    r_N, v_N = ad.coe2rv(r, 0.0, 0.0, 0.0, 0.0, 0.0, mu)
    # (a) one impulse, from the state
    a, e, *_ = ad.rv2coe(r_N, ad.apply_impulse(r_N, v_N, [0.0, g["dv"], 0.0]), mu)
    assert np.isclose(res["a_change_exact"], a - r, rtol=1e-7) and np.isclose(res["e_new"], e, rtol=1e-6)
    assert np.isclose(res["apogee_rise"], a * (1 + e) - r, rtol=1e-6)
    assert abs(res["a_change_first_order"] / res["a_change_exact"] - 1) < 1e-3
    # (b) two impulses half a revolution apart
    v_N = ad.apply_impulse(r_N, v_N, [0.0, res["raise_dv1"], 0.0])
    a1, *_ = ad.rv2coe(r_N, v_N, mu)
    r_N, v_N = ad.propagate_kepler_rv(r_N, v_N, 0.5 * ad.period(a1, mu), mu)
    v_N = ad.apply_impulse(r_N, v_N, [0.0, res["raise_dv2"], 0.0])
    a2, e2, *_ = ad.rv2coe(r_N, v_N, mu)
    assert np.isclose(a2, r + g["raise"]) and e2 < 1e-9
    assert np.isclose(res["raise_dv_total"], res["mean_motion"] * g["raise"] / 2, rtol=1e-3)
    # (c) the first-order formula always underestimates, and more for larger impulses
    assert np.all(res["table_error_percent"] < 0) and np.all(np.diff(res["table_error_percent"]) < 0)


def test_independent_L7_5():
    g, res = solved("L7-5")
    mu, dv, R = g["mu"], g["dv"], g["R"]
    r_p, r_a = R + g["perigee_altitude"], R + g["apogee_altitude"]
    a = 0.5 * (r_p + r_a)
    e = (r_a - r_p) / (r_a + r_p)
    # From states: apply the burn at each apse and look at the new orbit.
    for where, f, rise in (("perigee", 0.0, "apogee_rise"), ("apogee", np.pi, "perigee_rise")):
        r_N, v_N = ad.coe2rv(a, e, 0.0, 0.0, 0.0, f, mu)
        v_new_N = ad.apply_impulse(r_N, v_N, [0.0, dv, 0.0])
        gain = ad.specific_energy(r_N, v_new_N, mu) + mu / (2 * a)
        assert np.isclose(res[f"energy_gain_{where}"], gain)
        a_new, e_new, *_ = ad.rv2coe(r_N, v_new_N, mu)
        opposite_old = r_a if where == "perigee" else r_p
        opposite_new = a_new * (1 + e_new) if where == "perigee" else a_new * (1 - e_new)
        if where == "apogee":  # after raising the perigee, the burn point is still the apogee
            assert np.isclose(a_new * (1 + e_new), r_a)
        assert np.isclose(res[rise], opposite_new - opposite_old, rtol=1e-7)
    assert res["ratio"] > 1.0


def test_independent_L7_6():
    g, res = solved("L7-6")
    mu, r1 = g["mu"], g["R"] + g["altitude"]

    def derivative(x, acceleration):
        r, v = x[:3], x[3:]
        return np.concatenate([v, -mu * r / np.linalg.norm(r) ** 3 + acceleration * v / np.linalg.norm(v)])

    # The 5-minute burn with a Runge-Kutta 4 written here, 3000 steps.
    burn_time = 300.0
    acceleration = res["dv"] / burn_time
    r_mid_N, v_mid_N = np.array([r1, 0.0, 0.0]), np.array([0.0, np.sqrt(mu / r1), 0.0])
    r_N, v_N = ad.propagate_kepler_rv(r_mid_N, v_mid_N, -0.5 * burn_time, mu)
    x, h = np.concatenate([r_N, v_N]), burn_time / 3000
    for _ in range(3000):
        k1 = derivative(x, acceleration)
        k2 = derivative(x + 0.5 * h * k1, acceleration)
        k3 = derivative(x + 0.5 * h * k2, acceleration)
        k4 = derivative(x + h * k3, acceleration)
        x = x + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
    a, e, *_ = ad.rv2coe(x[:3], x[3:], mu)
    assert np.isclose(a * (1 + e), res["apoapsis"][1], rtol=1e-8)
    # A very short burn is an impulse.
    r_N, v_N = ad.finite_burn(r_mid_N, v_mid_N, res["dv"], 1e-3, mu)
    a, e, *_ = ad.rv2coe(r_N, v_N, mu)
    assert np.isclose(a * (1 + e), res["r_target"], rtol=1e-6)
    # Longer burns reach lower and lose more.
    assert np.all(np.diff(res["apoapsis"]) < 0) and np.all(np.diff(res["dv_loss_percent"]) > 0)


def test_independent_L7_7():
    g, res = solved("L7-7")
    mu = g["mu"]
    r_N, v_N = ad.coe2rv(g["a_1"], g["e_1"], g["i_1"] * DEG, g["raan_1"] * DEG, g["argp_1"] * DEG, g["f_1"] * DEG, mu)
    # The second focus is at the distance 2a - r from each of the two points.
    target_N, _ = ad.coe2rv(g["a_2"], g["e_2"], g["i_2"] * DEG, g["raan_2"] * DEG, g["argp_2"] * DEG, g["f_2"] * DEG, mu)
    assert np.isclose(np.linalg.norm(res["focus_N"] - r_N), 2.0 * res["a"] - res["r1"])
    assert np.isclose(np.linalg.norm(res["focus_N"] - target_N), 2.0 * res["a"] - res["r2"])
    # First impulse, numerical integration over the time of flight, second impulse.
    v_N = v_N + res["dv1_N"]
    assert np.isclose(-0.5 * mu / (0.5 * v_N @ v_N - mu / res["r1"]), res["a"])  # vis-viva
    r_N, v_N = ad.propagate_numerical(r_N, v_N, [res["tof_minutes"] * 60.0], mu)
    r_N, v_N = r_N[0], v_N[0]
    assert np.allclose(r_N, target_N, atol=1e-3)
    a, e, i, raan, argp, f = ad.rv2coe(r_N, v_N + res["dv2_N"], mu)
    assert np.allclose([a, e], [g["a_2"], g["e_2"]], rtol=1e-6)
    assert np.allclose(np.array([i, raan, argp, f]) / DEG, [g["i_2"], g["raan_2"], g["argp_2"], g["f_2"]], atol=1e-5)
    assert res["best_dv_total"] <= res["dv_total"] + 1e-12


def test_independent_L7_8():
    g, res = solved("L7-8")
    mu = g["mu"]
    r_N, v_N = np.array([g["r1"], 0, 0]), np.array([0, np.sqrt(mu / g["r1"]), 0])
    elapsed = 0.0
    for dv, coast in ((res["bielliptic_dv1"], True), (res["bielliptic_dv2"], True),
                      (res["bielliptic_dv3"], False)):
        v_N = v_N + dv * v_N / np.linalg.norm(v_N)  # tangential burn
        if coast:
            a = 1.0 / (2.0 / np.linalg.norm(r_N) - v_N @ v_N / mu)
            half_period = np.pi * np.sqrt(a**3 / mu)
            r_N, v_N = ad.propagate_numerical(r_N, v_N, [half_period], mu)
            r_N, v_N = r_N[0], v_N[0]
            elapsed += half_period
    assert np.isclose(np.linalg.norm(r_N), g["r2"], rtol=1e-9)
    assert np.isclose(np.linalg.norm(v_N), np.sqrt(mu / g["r2"]), rtol=1e-9)
    assert np.isclose(elapsed / 3600, res["bielliptic_tof_hours"])
    assert res["hohmann_tof_hours"] < res["bielliptic_tof_hours"]


def test_independent_L7_9():
    g, res = solved("L7-9")
    mu, r1 = g["mu"], g["R"] + g["altitude_1"]
    r_N, v_N = np.array([r1, 0, 0]), np.array([0, np.sqrt(mu / r1), 0])
    v_N = v_N + [0, res["dv1"], 0]
    r_N, v_N = ad.propagate_numerical(r_N, v_N, [res["tof_hours"] * 3600], mu)
    r_N, v_N = r_N[0], v_N[0]
    assert np.allclose(r_N, [-res["r2"], 0, 0], atol=1e-3)
    v_N = v_N + [0, -res["dv2"], 0]  # at apogee the velocity points along -y
    assert np.isclose(np.linalg.norm(v_N), np.sqrt(mu / res["r2"]))
    assert np.isclose(r_N @ v_N, 0.0, atol=1e-5)


def test_independent_L7_10():
    g, res = solved("L7-10")
    mu, r = g["mu"], g["R"] + g["altitude"]
    r_N, v_N = ad.coe2rv(r, 0.0, 0.3, 0.0, 0.0, 0.0, mu)
    radial = r_N / r
    for beta, dv, percent in zip(g["beta_table"], res["table_dv"], res["table_dv_fraction_percent"]):
        dv_vector = rotate(v_N, radial, beta * DEG) - v_N
        assert np.isclose(np.linalg.norm(dv_vector), dv)
        assert np.isclose(percent, 100.0 * dv / np.linalg.norm(v_N))
    assert np.isclose(res["raise_dv"], 2.0 * np.linalg.norm(v_N) * np.sin(0.5 * res["equivalent_beta"] * DEG))
    assert res["one_degree_transfer_apoapsis"] < res["one_degree_geostationary"] < res["one_degree_low_orbit"]


# --- Lecture 8 ---------------------------------------------------------------


def test_independent_L8_1():
    g, res = solved("L8-1")
    mu, r, i = g["mu"], g["R"] + g["altitude"], g["i"] * DEG
    # State at the maneuver point of the old orbit (node at 0).
    r_N, v_N = ad.coe2rv(r, 0.0, i, 0.0, 0.0, res["u"] * DEG, mu)
    # The new velocity has the same length and lies in the new plane.
    h_new_N = ad.angular_momentum(*ad.coe2rv(r, 0.0, i, g["delta_raan"] * DEG, 0.0, 0.0, mu))
    v_new_N = np.cross(h_new_N, r_N)
    v_new_N *= np.linalg.norm(v_N) / np.linalg.norm(v_new_N)
    assert abs(np.dot(h_new_N, r_N)) < 1e-6 * np.linalg.norm(h_new_N) * r      # the point is on both planes
    assert np.isclose(np.linalg.norm(v_new_N - v_N), res["dv"])
    a, e, i_new, raan_new, *_ = ad.rv2coe(r_N, v_new_N, mu)
    assert np.isclose(i_new, i) and np.isclose(raan_new, g["delta_raan"] * DEG) and e < 1e-12


def test_independent_L8_2():
    g, res = solved("L8-2")
    mu, r1 = g["mu"], g["R"] + g["altitude"]
    r2 = ad.synchronous_radius(g["sidereal_day"], mu)
    a_t = 0.5 * (r1 + r2)
    e_t = (r2 - r1) / (r2 + r1)
    ve = g["Isp"] * g["g0"]
    for beta, combined, separate, percent in zip(g["beta_table"], res["table_dv_combined"],
                                                 res["table_dv_separate"], res["table_propellant_percent"]):
        # Apoapsis of the transfer orbit, on the line of nodes of an orbit inclined by beta.
        r_N, v_N = ad.coe2rv(a_t, e_t, beta * DEG, 0.0, np.pi, np.pi, mu)
        v_final_N = np.array([0.0, np.sqrt(mu / r2), 0.0]) * np.sign(v_N[1])     # equatorial, circular
        assert np.isclose(np.linalg.norm(v_final_N - v_N), combined)
        a, e, i, *_ = ad.rv2coe(r_N, v_final_N, mu)
        assert np.isclose(a, r2) and e < 1e-12 and abs(i) < 1e-12
        assert separate >= combined - 1e-12
        assert np.isclose(percent, 100.0 * (1.0 - np.exp(-combined / ve)))


def test_independent_L8_3():
    g, res = solved("L8-3")
    mu, r1 = g["mu"], g["R"] + g["altitude"]
    r2 = ad.synchronous_radius(g["sidereal_day"], mu)
    a_t = 0.5 * (r1 + r2)
    vc1, vp = np.sqrt(mu / r1), np.sqrt(mu * (2 / r1 - 1 / a_t))
    va, vc2 = np.sqrt(mu * (2 / r2 - 1 / a_t)), np.sqrt(mu / r2)
    beta = g["beta"] * DEG
    beta1 = np.linspace(0.0, beta, 200001)
    total = (np.sqrt(vc1**2 + vp**2 - 2 * vc1 * vp * np.cos(beta1))
             + np.sqrt(va**2 + vc2**2 - 2 * va * vc2 * np.cos(beta - beta1)))
    k = np.argmin(total)
    assert np.isclose(beta1[k] / DEG, res["beta1_optimal"], atol=1e-3)
    assert np.isclose(total[k], res["dv_optimal"], rtol=1e-9)
    assert np.isclose(total[0], res["dv_all_at_apoapsis"]) and np.isclose(total[-1], res["dv_all_at_periapsis"])


def test_independent_L8_4():
    g, res = solved("L8-4")
    mu, r = g["mu"], g["R"] + g["altitude"]
    rb = ad.synchronous_radius(g["sidereal_day"], mu)
    beta = g["beta"] * DEG
    up = ad.apse_change_dv(r, r, rb, mu)                         # raise the opposite apse to rb
    v_far = ad.visviva_speed(rb, 0.5 * (r + rb), mu)
    assert np.isclose(2.0 * up + 2.0 * v_far * np.sin(0.5 * beta), res["dv_three"])
    assert res["dv_limit"] < res["dv_three"] < res["dv_single"]
    # Thresholds: slope of the cost at rb = r, and its limit far away.
    slope = lambda b: (ad.bielliptic_plane_change(1.0 + 1e-6, b) - ad.bielliptic_plane_change(1.0, b)) / 1e-6  # noqa: E731
    low = res["threshold_low"] * DEG
    assert slope(low - 0.01) > 0.0 > slope(low + 0.01)
    high = res["threshold_high"] * DEG
    limit = 2.0 * (np.sqrt(2.0) - 1.0)
    # Far away the cost approaches its limit from above only beyond the second threshold.
    assert ad.bielliptic_plane_change(1e6, high + 0.01) > limit > ad.bielliptic_plane_change(1e6, high - 0.01)


def test_independent_L8_5():
    g, res = solved("L8-5")
    for latitude, azimuth, inclination in ((g["latitude_1"], res["azimuth_north_1"], g["i_1"]),
                                           (g["latitude_1"], res["azimuth_south_1"], g["i_1"]),
                                           (g["latitude_2"], res["azimuth_north_2"], g["i_2"]),
                                           (g["latitude_2"], res["azimuth_south_2"], g["i_2"])):
        lat, az = latitude * DEG, azimuth * DEG
        r_N = 6778.0 * np.array([np.cos(lat), 0.0, np.sin(lat)])
        north_N = np.array([-np.sin(lat), 0.0, np.cos(lat)])
        east_N = np.array([0.0, 1.0, 0.0])
        v_N = 7.7 * (np.cos(az) * north_N + np.sin(az) * east_N)
        assert np.isclose(ad.rv2coe(r_N, v_N, ad.MU_EARTH)[2], inclination * DEG)
    # Speed of a point of the surface: omega x r.
    for latitude, speed in zip(g["latitude_table"], res["table_site_speed"]):
        lat = latitude * DEG
        r_N = g["R"] * np.array([np.cos(lat), 0.0, np.sin(lat)])
        assert np.isclose(np.linalg.norm(np.cross([0.0, 0.0, g["omega"]], r_N)), speed)


def test_independent_L8_6():
    g, res = solved("L8-6")
    lat, i = g["latitude"] * DEG, g["i"] * DEG
    raan = 0.7
    h_N = ad.angular_momentum(*ad.coe2rv(7000.0, 0.0, i, raan, 0.0, 0.0, g["mu"]))
    for name in ("sidereal_angle_minus_raan_north", "sidereal_angle_minus_raan_south"):
        theta = raan + res[name] * DEG
        site_N = np.array([np.cos(lat) * np.cos(theta), np.cos(lat) * np.sin(theta), np.sin(lat)])
        assert abs(np.dot(site_N, h_N)) < 1e-9 * np.linalg.norm(h_N)
    assert np.isclose(res["repeat_hours"] * 3600.0 * (g["omega"] - res["node_rate"] * DEG / 86400.0), 2.0 * np.pi)


def test_independent_L8_7():
    g, res = solved("L8-7")
    mu, r, psi = g["mu"], g["R"] + g["altitude"], g["phase_angle"] * DEG
    v = np.sqrt(mu / r)
    for N, dv, hours in zip(g["revolutions_table"], res["table_dv_total"], res["table_time_hours"]):
        t = hours * 3600.0
        # Chaser: retrograde impulse of half the total, then Kepler.
        r_N, v_N = ad.coe2rv(r, 0.0, 0.0, 0.0, 0.0, 0.0, mu)
        v_N = ad.apply_impulse(r_N, v_N, np.array([0.0, -0.5 * dv, 0.0]))
        chaser_N, v_end_N = ad.propagate_kepler_rv(r_N, v_N, t, mu)
        target_N, v_target_N = ad.coe2rv(r, 0.0, 0.0, 0.0, 0.0, psi + np.sqrt(mu / r**3) * t, mu)
        assert np.allclose(chaser_N, target_N, atol=1e-5)
        assert np.isclose(np.linalg.norm(v_target_N - v_end_N), 0.5 * dv)       # second impulse
    assert g["minimum_altitude"] <= res["table_periapsis_altitude"][g["revolutions_table"].index(res["minimum_revolutions"])]
    assert np.isclose(res["dv_approximate"], v * psi / (3 * np.pi * res["minimum_revolutions"]))
    # Outer orbit: the chaser falls behind by one turn minus the phase angle.
    t = res["outer_time_hours"] * 3600.0
    r_N, v_N = ad.coe2rv(r, 0.0, 0.0, 0.0, 0.0, 0.0, mu)
    chaser_N, _ = ad.propagate_kepler_rv(r_N, ad.apply_impulse(r_N, v_N, np.array([0.0, 0.5 * res["outer_dv_total"], 0.0])), t, mu)
    target_N, _ = ad.coe2rv(r, 0.0, 0.0, 0.0, 0.0, psi + np.sqrt(mu / r**3) * t, mu)
    assert np.allclose(chaser_N, target_N, atol=1e-5)


def test_independent_L8_8():
    g, res = solved("L8-8")
    mu = g["mu"]
    a = ad.synchronous_radius(g["sidereal_day"], mu)
    n = np.sqrt(mu / a**3)
    r_N, v_N = ad.coe2rv(a, 0.0, 0.0, 0.0, 0.0, 0.0, mu)

    def exact(dv):
        a_new = ad.rv2coe(r_N, ad.apply_impulse(r_N, v_N, np.array([0.0, dv, 0.0])), mu)[0]
        return a_new - a, (np.sqrt(mu / a_new**3) - n) / DEG * 86400.0           # km, deg per day

    da, drift = exact(g["dv_test"])
    assert np.isclose(da, res["a_change_test"], rtol=2e-3)
    assert np.isclose(drift, res["drift_test_deg_per_day"], rtol=2e-3)
    da, drift = exact(-res["dv_each"])
    assert np.isclose(da, res["a_change"], rtol=5e-3)
    assert np.isclose(drift * g["days"], g["shift"], rtol=5e-3)                   # eastward, as requested
    assert np.isclose(res["dv_total_fast"], res["dv_total"] * g["days"] / g["days_fast"])


def test_independent_L8_9():
    g, res = solved("L8-9")
    mu, R = g["mu"], g["R"]
    r1, r2 = R + g["altitude_chaser"], R + g["altitude_target"]
    wait = res["waiting_time_hours"] * 3600.0
    t_h = res["hohmann_time_minutes"] * 60.0
    dv1, dv2, _ = ad.hohmann(r1, r2, mu)
    # Chaser: wait on the lower orbit, first impulse, half transfer ellipse.
    chaser_N, v_N = ad.propagate_kepler_rv(*ad.coe2rv(r1, 0.0, 0.0, 0.0, 0.0, 0.0, mu), wait, mu)
    chaser_N, v_N = ad.propagate_kepler_rv(chaser_N, ad.apply_impulse(chaser_N, v_N, np.array([0.0, dv1, 0.0])), t_h, mu)
    target_N, v_target_N = ad.propagate_kepler_rv(
        *ad.coe2rv(r2, 0.0, 0.0, 0.0, 0.0, g["phase_angle_now"] * DEG, mu), wait + t_h, mu)
    assert np.allclose(chaser_N, target_N, atol=1e-5)
    assert np.allclose(ad.apply_impulse(chaser_N, v_N, np.array([0.0, dv2, 0.0])), v_target_N, atol=1e-9)
    assert np.isclose(1.0 / res["synodic_period_days"], 86400.0 / ad.period(r1, mu) - 86400.0 / ad.period(r2, mu))
    assert np.isclose(res["gain_per_revolution"] * res["synodic_period_days"] * 86400.0 / ad.period(r1, mu), 360.0)


# --- Lecture 8: relative motion and the rendezvous sequence -------------------

def test_independent_L8_10():
    # The drift from the difference of the periods of the two orbits, and the
    # closed-form solution against a numerical integration.
    from scipy.integrate import solve_ivp
    g, res = validation.get("L8-10").values(), validation.get("L8-10").results()
    n = np.sqrt(g["mu"] / g["a"] ** 3)
    assert np.isclose(res["mean_motion"], n)
    da = g["radial_offset"]                                          # the deputy has a semimajor axis larger by x0
    dn = -1.5 * n * da / g["a"]
    assert np.isclose(res["drift_per_revolution"], g["a"] * dn * 2.0 * np.pi / n, rtol=1e-9)
    assert np.isclose(res["drift_exact"], res["drift_per_revolution"], rtol=1e-3)
    s0 = [da, 0.0, 0.0, 0.0, -1.5 * n * da, 0.0]
    num = solve_ivp(lambda t, y: ad.hcw_derivatives(y, n), (0.0, 2.0 * np.pi / n), s0, rtol=1e-11, atol=1e-13).y[:, -1]
    assert np.isclose(num[1], res["drift_per_revolution"], rtol=1e-8)
    assert res["closed_orbit_return"] < 1e-9 and abs(res["closed_orbit_exact_drift"]) < 0.01
    assert res["elliptic_error"] < 100.0
    assert np.allclose(res["elliptic_position_linear"], res["elliptic_position_exact"], atol=0.05)


def test_independent_L8_11():
    # Fly the whole sequence: both spacecraft propagated, four impulses.
    g, res = validation.get("L8-11").values(), validation.get("L8-11").results()
    mu, R = g["mu"], g["R"]
    r_t, r_1, r_2 = R + g["altitude_target"], R + g["altitude_injection"], R + g["altitude_intermediate"]
    r_3 = r_t - g["arrival_below"]
    inc = np.radians(g["i"])

    def hohmann_impulses(ra, rb):
        a = 0.5 * (ra + rb)
        va, vb = np.sqrt(mu * (2.0 / ra - 1.0 / a)), np.sqrt(mu * (2.0 / rb - 1.0 / a))
        return va - np.sqrt(mu / ra), np.sqrt(mu / rb) - vb, np.pi * np.sqrt(a**3 / mu)

    c_r, c_v = ad.coe2rv(r_1, 0.0, inc, 0.3, 0.0, 0.0, mu)
    t_r, t_v = ad.coe2rv(r_t, 0.0, inc, 0.3, 0.0, np.radians(g["phase_angle_injection"]), mu)
    total = 0.0
    legs = [(res["waiting_hours"] * 3600.0, r_1, r_2), (res["hours_intermediate"] * 3600.0, r_2, r_3)]
    dv_sum = 0.0
    for wait, ra, rb in legs:
        da, db, th = hohmann_impulses(ra, rb)
        c_r, c_v = ad.propagate_kepler_rv(c_r, c_v, wait, mu)
        c_v = ad.apply_impulse(c_r, c_v, np.array([0.0, da, 0.0]))
        c_r, c_v = ad.propagate_kepler_rv(c_r, c_v, th, mu)
        c_v = ad.apply_impulse(c_r, c_v, np.array([0.0, db, 0.0]))
        total += wait + th
        dv_sum += da + db
    t_r, t_v = ad.propagate_kepler_rv(t_r, t_v, total, mu)
    assert np.isclose(total / 3600.0, res["total_hours"]) and np.isclose(dv_sum, res["dv_total"])
    r_hat = t_r / np.linalg.norm(t_r)
    h_hat = np.cross(t_r, t_v) / np.linalg.norm(np.cross(t_r, t_v))
    theta_hat = np.cross(h_hat, r_hat)
    rho = c_r - t_r
    angle_behind = np.arctan2(np.dot(c_r, theta_hat), np.dot(c_r, r_hat))
    assert np.isclose(np.linalg.norm(c_r) - r_t, -g["arrival_below"], atol=1e-6)
    assert np.isclose(angle_behind * r_t, -g["arrival_behind"], atol=1e-6)
    assert abs(np.dot(rho, h_hat)) < 1e-6
    assert np.isclose(res["closing_per_revolution"], 3.0 * np.pi * g["arrival_below"], rtol=2e-3)   # Hill-Clohessy-Wiltshire
    assert res["dv_total"] > res["dv_direct"] and res["dv_total"] - res["dv_direct"] < 1e-4
    assert np.isclose(np.cos(inc), np.cos(np.radians(g["latitude"])) * np.sin(np.radians(res["azimuth"])))
