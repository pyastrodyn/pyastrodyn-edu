"""Tests of the library functions.

The checks are of four kinds: round trips (a conversion followed by its
inverse), agreement between independent methods, identities that the physics
imposes, and "many states in one call equal many single calls".
"""

import inspect

import numpy as np
import pytest

import pyastrodyn_edu as ad

MU = ad.MU_EARTH
RNG = np.random.default_rng(20261122)
MODULES = ("twobody", "conics", "anomalies", "kepler", "rotations", "elements",
           "lagrange", "units", "plotting", "single_state")


def random_elliptic_elements(n):
    return (
        RNG.uniform(7000.0, 40000.0, n), RNG.uniform(0.01, 0.8, n),
        RNG.uniform(0.05, np.pi - 0.05, n), RNG.uniform(0.0, 2 * np.pi, n),
        RNG.uniform(0.0, 2 * np.pi, n), RNG.uniform(0.0, 2 * np.pi, n),
    )


def angle_difference(x, y):
    return np.abs(np.angle(np.exp(1j * (np.asarray(x) - np.asarray(y)))))


# --- Documentation rule ------------------------------------------------------


def test_every_public_function_cites_a_book_and_a_lecture():
    for module_name in MODULES:
        module = getattr(ad, module_name)
        for name in module.__all__:
            doc = inspect.getdoc(getattr(module, name)) or ""
            assert "References\n----------" in doc, f"{module_name}.{name}: no References block"
            block = doc.split("References\n----------\n", 1)[1].split("\n\n", 1)[0]
            assert "Lecture " in block, f"{module_name}.{name}: no lecture cited"
            assert "*" in block, f"{module_name}.{name}: no book cited"


# --- Rotations ---------------------------------------------------------------


def test_elementary_rotations_are_proper_and_passive():
    angles = RNG.uniform(-7.0, 7.0, 20)
    for rot in (ad.rot1, ad.rot2, ad.rot3):
        C = rot(angles)
        assert C.shape == (20, 3, 3)
        assert np.allclose(C @ ad.invert_dcm(C), np.eye(3), atol=1e-14)
        assert np.allclose(np.linalg.det(C), 1.0)
        assert np.allclose(rot(angles[3]), C[3])
    # Passive: turning the basis by +theta about axis 3 makes a vector fixed
    # along the old axis 1 appear at the angle -theta.
    theta = 0.3
    assert np.allclose(ad.rot3(theta) @ [1.0, 0.0, 0.0], [np.cos(theta), -np.sin(theta), 0.0])
    assert np.allclose(ad.rot1(theta) @ [0.0, 1.0, 0.0], [0.0, np.cos(theta), -np.sin(theta)])
    assert np.allclose(ad.rot2(theta) @ [0.0, 0.0, 1.0], [-np.sin(theta), 0.0, np.cos(theta)])


def test_dcm_NP_columns_are_the_perifocal_axes():
    i, raan, argp = 0.7, 1.9, 4.1
    r_N, v_N = ad.coe2rv(9000.0, 0.3, i, raan, argp, 0.0, MU)  # at periapsis
    C_NP = ad.dcm_NP(i, raan, argp)
    assert np.allclose(C_NP[:, 0], r_N / np.linalg.norm(r_N))
    h_N = np.cross(r_N, v_N)
    assert np.allclose(C_NP[:, 2], h_N / np.linalg.norm(h_N))


def test_dcm_HN_resolves_position_and_angular_momentum():
    r_N, v_N = ad.coe2rv(*random_elliptic_elements(30), MU)
    C_HN = ad.dcm_HN(r_N, v_N)
    assert C_HN.shape == (30, 3, 3)
    r_H = ad.change_basis(C_HN, r_N)
    assert np.allclose(r_H[:, 0], np.linalg.norm(r_N, axis=1))
    assert np.allclose(r_H[:, 1:], 0.0, atol=1e-9)
    h_H = ad.change_basis(C_HN, np.cross(r_N, v_N))
    assert np.allclose(h_H[:, :2], 0.0, atol=1e-6)
    assert np.all(ad.change_basis(C_HN, v_N)[:, 1] > 0.0)  # transverse velocity is positive
    assert np.allclose(ad.dcm_HN(r_N[5], v_N[5]), C_HN[5])
    assert np.allclose(ad.dcm_EN(0.4), ad.rot3(0.4))


# --- Conics ------------------------------------------------------------------


def test_conic_relations():
    a, e = 12000.0, 0.4
    r_p, r_a = ad.periapsis_radius(a, e), ad.apoapsis_radius(a, e)
    p = ad.semilatus_rectum(a, e)
    assert np.isclose(ad.orbit_radius(p, e, 0.0), r_p)
    assert np.isclose(ad.orbit_radius(p, e, np.pi), r_a)
    # Angular momentum at the two apses.
    assert np.isclose(r_p * ad.visviva_speed(r_p, a, MU), r_a * ad.visviva_speed(r_a, a, MU))
    assert np.isclose(ad.visviva_speed(a, a, MU), ad.circular_speed(a, MU))
    assert np.isclose(ad.escape_speed(a, MU), np.sqrt(2.0) * ad.circular_speed(a, MU))
    assert np.isclose(ad.period(a, MU) * ad.mean_motion(a, MU), 2 * np.pi)
    assert np.isclose(ad.period(ad.synchronous_radius(86164.0, MU), MU), 86164.0)
    assert ad.apoapsis_radius(-20000.0, 1.5) == np.inf
    with pytest.raises(ValueError):
        ad.period(-1.0, MU)
    # The minimum of the effective potential is at the circular radius h^2/mu.
    h = np.sqrt(MU * p)
    r = np.linspace(0.5 * p, 2.0 * p, 20001)
    assert np.isclose(r[np.argmin(ad.effective_potential(r, h, MU))], p, rtol=1e-4)


def test_orbit_type():
    assert list(ad.orbit_type([0.0, 0.5, 1.0, 1.3])) == ["circular", "elliptical", "parabolic", "hyperbolic"]
    assert ad.orbit_type(0.2) == "elliptical"


def test_flight_path_angle_two_ways():
    a, e, i, raan, argp, f = random_elliptic_elements(40)
    r_N, v_N = ad.coe2rv(a, e, i, raan, argp, f, MU)
    assert np.allclose(ad.flight_path_angle(e, f), ad.flight_path_angle_rv(r_N, v_N))
    assert np.isclose(ad.flight_path_angle(0.3, 0.0), 0.0)


# --- Anomalies and Kepler's equation -----------------------------------------


@pytest.mark.parametrize("e", [0.0, 0.1, 0.5, 0.9, 0.99, 0.999])
def test_anomaly_round_trips_over_several_revolutions(e):
    f = np.linspace(-4 * np.pi, 4 * np.pi, 801)
    E = ad.f2E(f, e)
    assert np.allclose(ad.E2f(E, e), f, atol=1e-10)
    M = ad.E2M(E, e)
    assert np.allclose(ad.M2E(M, e), E, atol=1e-9)
    assert np.allclose(ad.M2f(ad.f2M(f, e), e), f, atol=1e-8)
    assert np.all(np.diff(E) > 0) and np.all(np.diff(M) > 0)  # continuous, increasing
    # Residual of Kepler's equation.
    E_solved = ad.M2E(M, e)
    assert np.allclose(E_solved - e * np.sin(E_solved), M, atol=1e-11)


def test_f2E_agrees_with_the_half_angle_formula():
    e = 0.6
    f = np.linspace(-3.0, 3.0, 61)
    E_half_angle = 2 * np.arctan(np.sqrt((1 - e) / (1 + e)) * np.tan(f / 2))
    assert np.allclose(ad.f2E(f, e), E_half_angle)


def test_anomalies_reject_non_elliptic_eccentricity():
    with pytest.raises(ValueError):
        ad.f2E(1.0, 1.2)


def test_time_since_periapsis_and_propagate_kepler():
    a, e = 15000.0, 0.45
    T = ad.period(a, MU)
    assert np.isclose(ad.time_since_periapsis(np.pi, a, e, MU), T / 2)
    assert np.isclose(ad.time_since_periapsis(0.0, a, e, MU), 0.0)
    f0 = 1.1
    assert np.isclose(ad.propagate_kepler(a, e, f0, T, MU), f0 + 2 * np.pi)
    assert np.isclose(ad.propagate_kepler(a, e, ad.propagate_kepler(a, e, f0, 1234.0, MU), -1234.0, MU), f0)


# --- Elements ----------------------------------------------------------------


def test_coe_rv_round_trip_many_states_at_once():
    coe = random_elliptic_elements(300)
    r_N, v_N = ad.coe2rv(*coe, MU)
    assert r_N.shape == (300, 3)
    back = ad.rv2coe(r_N, v_N, MU)
    assert np.allclose(back[0], coe[0], rtol=1e-10)
    assert np.allclose(back[1], coe[1], atol=1e-11)
    for k in (2, 3, 4, 5):
        assert np.all(angle_difference(back[k], coe[k]) < 1e-8)


def test_many_states_equal_single_calls():
    coe = random_elliptic_elements(8)
    r_N, v_N = ad.coe2rv(*coe, MU)
    many = ad.rv2coe(r_N, v_N, MU)
    for k in range(8):
        r_k, v_k = ad.coe2rv(*(c[k] for c in coe), MU)
        assert np.array_equal(r_k, r_N[k]) and np.array_equal(v_k, v_N[k])
        single = ad.rv2coe(r_N[k], v_N[k], MU)
        assert np.allclose(single, [m[k] for m in many], rtol=1e-13, atol=1e-13)


def test_one_orbit_with_many_true_anomalies():
    f = np.linspace(0.0, 6.0, 25)
    r_N, v_N = ad.coe2rv(9000.0, 0.2, 0.8, 1.0, 2.0, f, MU)
    assert r_N.shape == (25, 3)
    assert np.allclose(ad.specific_energy(r_N, v_N, MU), -MU / 18000.0)


def test_hyperbolic_round_trip():
    coe = (-25000.0, 1.4, 0.6, 2.0, 1.0, 0.9)
    assert np.allclose(ad.rv2coe(*ad.coe2rv(*coe, MU), MU), coe)
    with pytest.raises(ValueError):
        ad.coe2rv(8000.0, 1.2, 0.0, 0.0, 0.0, 0.0, MU)


SINGULAR_CASES = {
    "circular inclined": (7000.0, 0.0, 0.9, 1.3, 0.0, 2.2),
    "elliptical equatorial": (9000.0, 0.3, 0.0, 0.0, 1.7, 0.6),
    "circular equatorial": (7000.0, 0.0, 0.0, 0.0, 0.0, 4.0),
    "elliptical retrograde equatorial": (9000.0, 0.3, np.pi, 0.0, 1.7, 0.6),
    "circular retrograde equatorial": (7000.0, 0.0, np.pi, 0.0, 0.0, 4.0),
    "circular polar": (7000.0, 0.0, np.pi / 2, 0.4, 0.0, 5.0),
}


@pytest.mark.parametrize("name", SINGULAR_CASES)
def test_singular_cases_are_exact_inverses(name):
    coe = SINGULAR_CASES[name]
    back = ad.rv2coe(*ad.coe2rv(*coe, MU), MU)
    assert np.isclose(back[0], coe[0]) and np.isclose(back[1], coe[1], atol=1e-12)
    for k in (2, 3, 4, 5):
        assert angle_difference(back[k], coe[k]) < 1e-7, (name, k)


def test_mixed_regular_and_singular_states_in_one_call():
    cases = list(SINGULAR_CASES.values()) + [(8000.0, 0.2, 0.9, 1.1, 2.0, 0.7)]
    coe = tuple(np.array(column) for column in zip(*cases))
    r_N, v_N = ad.coe2rv(*coe, MU)
    back = ad.rv2coe(r_N, v_N, MU)
    r_back, v_back = ad.coe2rv(*back, MU)
    assert np.allclose(r_back, r_N, atol=1e-6) and np.allclose(v_back, v_N, atol=1e-9)
    for k, case in enumerate(cases):
        single = ad.rv2coe(r_N[k], v_N[k], MU)
        assert np.allclose(single, [b[k] for b in back], atol=1e-12)


def test_equinoctial_round_trip_gives_the_same_state():
    cases = list(SINGULAR_CASES.values())[:3] + [(8000.0, 0.2, 0.9, 1.1, 2.0, 0.7)]
    coe = tuple(np.array(column) for column in zip(*cases))
    equinoctial = ad.coe2equinoctial(*coe)
    r_N, v_N = ad.coe2rv(*coe, MU)
    r_back, v_back = ad.coe2rv(*ad.equinoctial2coe(*equinoctial), MU)
    assert np.allclose(r_back, r_N, atol=1e-6) and np.allclose(v_back, v_N, atol=1e-9)
    regular = (8000.0, 0.2, 0.9, 1.1, 2.0, 0.7)
    assert np.allclose(ad.equinoctial2coe(*ad.coe2equinoctial(*regular)), regular)


# --- Two-body problem and propagation ----------------------------------------


def test_integrals_of_motion():
    a, e, i, raan, argp, f = random_elliptic_elements(50)
    r_N, v_N = ad.coe2rv(a, e, i, raan, argp, f, MU)
    assert np.allclose(ad.specific_energy(r_N, v_N, MU), -MU / (2 * a))
    assert np.allclose(np.linalg.norm(ad.eccentricity_vector(r_N, v_N, MU), axis=1), e)
    h_N = ad.angular_momentum(r_N, v_N)
    assert np.allclose(np.linalg.norm(h_N, axis=1), np.sqrt(MU * a * (1 - e**2)))
    assert np.allclose(h_N[:, 2] / np.linalg.norm(h_N, axis=1), np.cos(i))


def test_equation_of_motion_shapes_and_value():
    x_N = np.array([7000.0, 0.0, 0.0, 0.0, 7.5, 0.0])
    xdot_N = ad.twobody_eom(0.0, x_N, MU)
    assert np.allclose(xdot_N, [0.0, 7.5, 0.0, -MU / 7000.0**2, 0.0, 0.0])
    assert ad.twobody_eom(0.0, np.tile(x_N, (4, 1)), MU).shape == (4, 6)


def test_three_propagators_agree():
    coe = (11000.0, 0.35, 0.9, 0.5, 1.2, 0.4)
    r0_N, v0_N = ad.coe2rv(*coe, MU)
    T = ad.period(coe[0], MU)
    times = np.linspace(0.0, 1.5 * T, 13)
    r_num, v_num = ad.propagate_numerical(r0_N, v0_N, times, MU)
    r_kep, v_kep = ad.propagate_kepler_rv(r0_N, v0_N, times, MU)
    assert np.allclose(r_num, r_kep, atol=1e-4)  # 0.1 m after 1.5 revolutions
    assert np.allclose(v_num, v_kep, atol=1e-7)
    # Lagrange coefficients, driven by the true anomaly reached at each time.
    df = ad.propagate_kepler(coe[0], coe[1], coe[5], times, MU) - coe[5]
    r_lag, v_lag = ad.propagate_lagrange(r0_N, v0_N, df, MU)
    assert np.allclose(r_lag, r_kep, atol=1e-7) and np.allclose(v_lag, v_kep, atol=1e-10)
    F, G, Fdot, Gdot = ad.lagrange_coefficients(r0_N, v0_N, df, MU)
    assert np.allclose(F * Gdot - G * Fdot, 1.0)


def test_numerical_propagation_returns_after_one_period():
    r0_N, v0_N = ad.coe2rv(8000.0, 0.1, 1.0, 2.0, 3.0, 4.0, MU)
    r_N, v_N = ad.propagate_numerical(r0_N, v0_N, [ad.period(8000.0, MU)], MU)
    assert np.allclose(r_N[0], r0_N, atol=1e-5) and np.allclose(v_N[0], v0_N, atol=1e-8)


def test_lagrange_is_valid_on_a_hyperbola_and_at_half_a_turn():
    r0_N, v0_N = ad.coe2rv(-25000.0, 1.4, 0.6, 2.0, 1.0, -0.5, MU)
    r_N, v_N = ad.propagate_lagrange(r0_N, v0_N, 1.2, MU)
    assert np.allclose((r_N, v_N), ad.coe2rv(-25000.0, 1.4, 0.6, 2.0, 1.0, 0.7, MU))
    r0_N, v0_N = ad.coe2rv(9000.0, 0.2, 0.3, 0.0, 0.0, 0.3, MU)
    r_N, v_N = ad.propagate_lagrange(r0_N, v0_N, np.pi, MU)
    assert np.allclose((r_N, v_N), ad.coe2rv(9000.0, 0.2, 0.3, 0.0, 0.0, 0.3 + np.pi, MU))


# --- Lecture 6: maneuvers ------------------------------------------------------


def test_lecture_6_functions_cite_a_book_and_a_lecture():
    for name in ad.maneuvers.__all__:
        doc = inspect.getdoc(getattr(ad.maneuvers, name)) or ""
        assert "References\n----------" in doc, f"maneuvers.{name}: no References block"
        block = doc.split("References\n----------\n", 1)[1].split("\n\n", 1)[0]
        assert "Lecture " in block and "*" in block, f"maneuvers.{name}: no lecture or no book cited"


def test_impulse_does_not_modify_its_inputs_and_hohmann_does_not_depend_on_the_units():
    r_N, v_N, dv_H = np.array([7000.0, 100.0, -50.0]), np.array([0.1, 7.4, 1.0]), np.array([0.01, 0.02, 0.03])
    copies = r_N.copy(), v_N.copy(), dv_H.copy()
    ad.apply_impulse(r_N, v_N, dv_H)
    assert np.array_equal(r_N, copies[0]) and np.array_equal(v_N, copies[1]) and np.array_equal(dv_H, copies[2])
    canonical = ad.UnitSystem.canonical(MU, 6678.0)
    dv1, dv2, tof = ad.hohmann(6678.0, 42164.0, MU)
    dv1_c, dv2_c, tof_c = ad.hohmann(1.0, canonical.nondim(42164.0, "length"), 1.0)
    assert np.allclose(canonical.dim([dv1_c, dv2_c], "speed"), [dv1, dv2])
    assert np.isclose(canonical.dim(tof_c, "time"), tof)


def test_rocket_equation_round_trip():
    ve = ad.exhaust_velocity(300.0, ad.G0)
    assert np.isclose(ve, 2.941995)
    dv = ad.rocket_dv(ve, 1000.0, 600.0)
    assert np.isclose(ad.mass_ratio(dv, ve), 1000.0 / 600.0)
    assert np.isclose(ad.propellant_mass(dv, ve, 1000.0), 400.0)
    assert np.allclose(ad.propellant_mass(np.array([0.0, dv]), ve, 1000.0), [0.0, 400.0])


def test_apply_impulse_in_hill_components():
    r_N, v_N = ad.coe2rv(9000.0, 0.2, 0.8, 1.0, 2.0, 0.9, MU)
    C_HN = ad.dcm_HN(r_N, v_N)
    dv_H = np.array([0.03, -0.05, 0.11])
    v_new_N = ad.apply_impulse(r_N, v_N, dv_H)
    assert np.allclose(C_HN @ (v_new_N - v_N), dv_H)
    dv_N = v_new_N - v_N
    energy_gain = ad.specific_energy(r_N, v_new_N, MU) - ad.specific_energy(r_N, v_N, MU)
    assert np.isclose(ad.energy_change(v_N, dv_N), energy_gain)
    # A purely normal impulse leaves the radial and transverse velocity unchanged.
    v_normal_N = ad.apply_impulse(r_N, v_N, [0.0, 0.0, 0.2])
    assert np.allclose((C_HN @ v_normal_N)[:2], (C_HN @ v_N)[:2])
    # Many states at once.
    R, V = ad.coe2rv(*random_elliptic_elements(6), MU)
    many = ad.apply_impulse(R, V, np.tile(dv_H, (6, 1)))
    assert np.allclose(many[2], ad.apply_impulse(R[2], V[2], dv_H))


def test_apse_change_matches_the_states():
    r_p, r_a, r_a_new = 6700.0, 7200.0, 9000.0
    dv = ad.apse_change_dv(r_p, r_a, r_a_new, MU)
    a, e = 0.5 * (r_p + r_a), (r_a - r_p) / (r_a + r_p)
    r_N, v_N = ad.coe2rv(a, e, 0.4, 0.0, 0.0, 0.0, MU)
    a_new, e_new, *_ = ad.rv2coe(r_N, ad.apply_impulse(r_N, v_N, [0.0, dv, 0.0]), MU)
    assert np.isclose(ad.apoapsis_radius(a_new, e_new), r_a_new)
    assert np.isclose(ad.periapsis_radius(a_new, e_new), r_p)
    assert ad.apse_change_dv(r_p, r_a, 7000.0, MU) < 0.0


def test_hohmann_built_from_states():
    r1, r2 = 6678.0, 42164.0
    dv1, dv2, tof = ad.hohmann(r1, r2, MU)
    r_N, v_N = ad.coe2rv(r1, 0.0, 0.0, 0.0, 0.0, 0.0, MU)
    v_N = ad.apply_impulse(r_N, v_N, [0.0, dv1, 0.0])
    a_t, e_t, *_ = ad.rv2coe(r_N, v_N, MU)
    assert np.isclose(ad.apoapsis_radius(a_t, e_t), r2)
    assert np.isclose(tof, ad.period(a_t, MU) / 2)
    r_N, v_N = ad.propagate_kepler_rv(r_N, v_N, tof, MU)
    v_N = ad.apply_impulse(r_N, v_N, [0.0, dv2, 0.0])
    a_f, e_f, *_ = ad.rv2coe(r_N, v_N, MU)
    assert np.isclose(a_f, r2) and e_f < 1e-9
    # Inward transfer: same magnitudes, opposite signs, reversed order.
    dv1_in, dv2_in, tof_in = ad.hohmann(r2, r1, MU)
    assert np.allclose((dv1_in, dv2_in, tof_in), (-dv2, -dv1, tof))


def test_bielliptic_reduces_to_hohmann_and_closes_on_the_target():
    r1, r2, rb = 6800.0, 122400.0, 250000.0
    # With rb = r2 the velocity changes are those of the Hohmann transfer. The
    # time is longer by half a revolution of the final orbit, which the
    # formula still counts as the second "ellipse".
    dv_h1, dv_h2, tof_h = ad.hohmann(r1, r2, MU)
    assert np.allclose(ad.bielliptic(r1, r2, r2, MU)[:3], (dv_h1, dv_h2, 0.0))
    assert np.isclose(ad.bielliptic(r1, r2, r2, MU)[3], tof_h + ad.period(r2, MU) / 2)
    dv1, dv2, dv3, tof = ad.bielliptic(r1, r2, rb, MU)
    r_N, v_N = ad.coe2rv(r1, 0.0, 0.0, 0.0, 0.0, 0.0, MU)
    for dv, half_turn in ((dv1, True), (dv2, True), (dv3, False)):
        v_N = ad.apply_impulse(r_N, v_N, [0.0, dv, 0.0])
        if half_turn:
            r_N, v_N = ad.propagate_lagrange(r_N, v_N, np.pi, MU)
    a_f, e_f, *_ = ad.rv2coe(r_N, v_N, MU)
    assert np.isclose(a_f, r2) and e_f < 1e-9
    assert dv3 < 0.0


def test_hohmann_versus_bielliptic_thresholds():
    far = 1e7  # intermediate apoapsis very far away
    h, b = ad.hohmann_vs_bielliptic(11.5, far)
    assert h < b  # below 11.94 Hohmann always wins
    h, b = ad.hohmann_vs_bielliptic(12.3, far)
    assert b < h  # above 11.94 a far enough bi-elliptic wins
    h, b = ad.hohmann_vs_bielliptic(15.0, 15.5)
    assert h < b  # below 15.58 a short bi-elliptic still loses
    h, b = ad.hohmann_vs_bielliptic(16.0, 16.5)
    assert b < h  # above 15.58 any bi-elliptic wins
    ratios = np.array([2.0, 12.3, 20.0])
    h, b = ad.hohmann_vs_bielliptic(ratios, far)
    assert list(b < h) == [False, True, True]


def test_orbits_intersect():
    assert ad.orbits_intersect(7000.0, 0.0, 0.0, 8000.0, 0.2, 0.0)        # crosses the circle
    assert not ad.orbits_intersect(7000.0, 0.0, 0.0, 12000.0, 0.2, 0.0)   # entirely outside
    assert ad.orbits_intersect(7000.0, 0.0, 0.0, 8000.0, 0.125, 1.0)      # tangent at periapsis
    assert ad.orbits_intersect(9000.0, 0.3, 0.2, 9000.0, 0.3, 0.2)        # the same orbit
    assert ad.orbits_intersect(9000.0, 0.3, 0.0, 9000.0, 0.3, 2.0)        # same shape, turned
    flags = ad.orbits_intersect(7000.0, 0.0, 0.0, np.array([8000.0, 12000.0]), 0.2, 0.0)
    assert list(flags) == [True, False]


def test_single_impulse_matches_the_vector_difference():
    r1, a2, e2 = 7000.0, 8000.0, 0.2
    f2 = np.arccos((ad.semilatus_rectum(a2, e2) / r1 - 1.0) / e2)
    r2_N, v2_N = ad.coe2rv(a2, e2, 0.0, 0.0, 0.0, f2, MU)
    _, v1_N = ad.coe2rv(r1, 0.0, 0.0, 0.0, 0.0, f2, MU)
    assert np.isclose(np.linalg.norm(r2_N), r1)
    dv = ad.single_impulse_dv(ad.circular_speed(r1, MU), ad.visviva_speed(r1, a2, MU),
                              ad.flight_path_angle(e2, f2))
    assert np.isclose(dv, np.linalg.norm(v2_N - v1_N))


# --- Units and scaling -------------------------------------------------------


def test_canonical_units():
    canonical = ad.UnitSystem.canonical(MU, 7000.0)
    assert np.isclose(canonical.nondim(MU, "mu"), 1.0)
    assert np.isclose(canonical.nondim(ad.circular_speed(7000.0, MU), "speed"), 1.0)
    assert np.isclose(canonical.nondim(ad.period(7000.0, MU), "time"), 2 * np.pi)
    assert np.isclose(canonical.dim(canonical.nondim(123.4, "acceleration"), "acceleration"), 123.4)
    with pytest.raises(ValueError):
        canonical.unit("mass")


def test_results_do_not_depend_on_the_unit_system():
    canonical = ad.UnitSystem.canonical(MU, 6678.0)
    # A full state conversion and a numerical propagation in canonical units.
    r_N, v_N = ad.coe2rv(9000.0, 0.2, 0.8, 1.0, 2.0, 0.9, MU)
    r_c, v_c = canonical.nondim(r_N, "length"), canonical.nondim(v_N, "speed")
    assert np.allclose(ad.rv2coe(r_c, v_c, 1.0)[1:], ad.rv2coe(r_N, v_N, MU)[1:])
    t = 2000.0
    r_end, _ = ad.propagate_numerical(r_N, v_N, [t], MU)
    r_end_c, _ = ad.propagate_numerical(r_c, v_c, [canonical.nondim(t, "time")], 1.0)
    assert np.allclose(canonical.dim(r_end_c, "length"), r_end, atol=1e-5)


# --- Purity ------------------------------------------------------------------


def test_inputs_are_not_modified():
    r_N = np.array([7000.0, 100.0, -50.0])
    v_N = np.array([0.1, 7.4, 1.0])
    copies = r_N.copy(), v_N.copy()
    ad.rv2coe(r_N, v_N, MU)
    ad.propagate_lagrange(r_N, v_N, 1.0, MU)
    ad.propagate_kepler_rv(r_N, v_N, 100.0, MU)
    ad.dcm_HN(r_N, v_N)
    assert np.array_equal(r_N, copies[0]) and np.array_equal(v_N, copies[1])


# --- change_basis and invert_dcm (passive convention) ------------------------


def test_change_basis_is_the_matrix_product_and_does_not_move_the_vector():
    C_BA = ad.rot3(0.4) @ ad.rot1(1.1)
    v_A = np.array([1.0, -2.0, 0.5])
    v_B = ad.change_basis(C_BA, v_A)
    assert np.allclose(v_B, C_BA @ v_A)
    assert np.isclose(np.linalg.norm(v_B), np.linalg.norm(v_A))       # same vector, same length
    assert np.allclose(ad.change_basis(ad.invert_dcm(C_BA), v_B), v_A)  # and back
    # One DCM with many vectors; many DCMs with many vectors.
    V_A = RNG.normal(size=(5, 3))
    assert np.allclose(ad.change_basis(C_BA, V_A), V_A @ C_BA.T)
    C = ad.rot2(RNG.uniform(0, 6, 5))
    many = ad.change_basis(C, V_A)
    assert all(np.allclose(many[k], C[k] @ V_A[k]) for k in range(5))


# --- Single-state twins ------------------------------------------------------


def test_single_state_twins_agree_on_regular_states():
    coe = random_elliptic_elements(60)
    r_N, v_N = ad.coe2rv(*coe, MU)
    many = ad.rv2coe(r_N, v_N, MU)
    for k in range(60):
        r_k, v_k = ad.coe2rv_single(*(c[k] for c in coe), MU)
        assert np.allclose(r_k, r_N[k], rtol=1e-12, atol=1e-9)
        assert np.allclose(v_k, v_N[k], rtol=1e-12, atol=1e-12)
        single = ad.rv2coe_single(r_N[k], v_N[k], MU)
        assert np.allclose(single, [m[k] for m in many], rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("name", SINGULAR_CASES)
def test_single_state_twins_agree_on_singular_states(name):
    coe = SINGULAR_CASES[name]
    r_N, v_N = ad.coe2rv(*coe, MU)
    r_s, v_s = ad.coe2rv_single(*coe, MU)
    assert np.allclose(r_s, r_N, atol=1e-9) and np.allclose(v_s, v_N, atol=1e-12)
    assert np.allclose(ad.rv2coe_single(r_N, v_N, MU), ad.rv2coe(r_N, v_N, MU), atol=1e-12)


def test_single_state_twin_handles_the_hyperbola():
    coe = (-25000.0, 1.4, 0.6, 2.0, 1.0, 0.9)
    assert np.allclose(ad.rv2coe_single(*ad.coe2rv_single(*coe, MU), MU), coe)


@pytest.mark.parametrize("e", [0.0, 0.3, 0.79, 0.8, 0.95, 0.999])
def test_kepler_solver_twin_agrees(e):
    M = np.linspace(-9.0, 9.0, 73)
    E_many = ad.M2E(M, e)
    E_single = np.array([ad.M2E_single(float(m), e) for m in M])
    assert np.allclose(E_single, E_many, rtol=0, atol=1e-11)
    with pytest.raises(ValueError):
        ad.M2E_single(1.0, 1.0)


# --- Integrators -------------------------------------------------------------


def _reference_case():
    coe = (9000.0, 0.2, 0.9, 0.5, 1.2, 0.4)
    r0_N, v0_N = ad.coe2rv(*coe, MU)
    return r0_N, v0_N, ad.period(coe[0], MU)


def test_rk4_error_falls_by_about_sixteen_when_the_step_is_halved():
    r0_N, v0_N, T = _reference_case()
    r_exact, _ = ad.propagate_kepler_rv(r0_N, v0_N, T, MU)
    errors = []
    for n_steps in (200, 400, 800):
        t, r_N, v_N = ad.propagate_rk4(r0_N, v0_N, T / n_steps, n_steps, MU)
        assert t.shape == (n_steps + 1,) and r_N.shape == (n_steps + 1, 3)
        assert np.isclose(t[-1], T) and np.array_equal(r_N[0], r0_N)
        errors.append(np.linalg.norm(r_N[-1] - r_exact))
    assert 13.0 < errors[0] / errors[1] < 19.0     # order 4: a factor 2^4 = 16
    assert 13.0 < errors[1] / errors[2] < 19.0


def test_rk4_step_many_states_equal_single_steps():
    r_N, v_N = ad.coe2rv(*random_elliptic_elements(5), MU)
    x_N = np.hstack((r_N, v_N))
    many = ad.rk4_step(x_N, 30.0, MU)
    assert all(np.allclose(many[k], ad.rk4_step(x_N[k], 30.0, MU)) for k in range(5))


def test_integrator_options_and_the_effect_of_the_tolerance():
    r0_N, v0_N, T = _reference_case()
    r_exact, _ = ad.propagate_kepler_rv(r0_N, v0_N, T, MU)

    def error(**options):
        r_N, _ = ad.propagate_numerical(r0_N, v0_N, [T], MU, **options)
        return np.linalg.norm(r_N[0] - r_exact)

    assert error() < 1e-4                                   # defaults: below 0.1 m
    assert error(method="RK45", rtol=1e-10) < 1e-2          # another method works
    assert error(atol=1e-9) < 1e-3                          # explicit absolute tolerance
    # SciPy's own default tolerances are far too loose for an orbit.
    assert error(rtol=1e-3, atol=1e-6) > 1000 * error()


# --- Lecture 7 -----------------------------------------------------------------


def test_plane_angle_special_cases():
    assert np.isclose(ad.plane_angle(0.3, 1.0, 0.8, 1.0), 0.5)          # same node: difference of the inclinations
    assert np.isclose(ad.plane_angle(0.5 * np.pi, 0.2, 0.5 * np.pi, 0.9), 0.7)   # polar orbits: difference of the nodes
    assert np.isclose(ad.plane_angle(0.4, 2.0, 0.4, 2.0), 0.0)
    assert np.isclose(ad.plane_change_dv(7.5, np.pi / 3), 7.5)          # equilateral velocity triangle


def test_hohmann_plane_change_reduces_to_hohmann():
    dv1, dv2, _ = ad.hohmann(7000.0, 42164.0, ad.MU_EARTH)
    c1, c2 = ad.hohmann_plane_change(7000.0, 42164.0, 0.0, 0.0, ad.MU_EARTH)
    assert np.isclose(c1, dv1) and np.isclose(c2, dv2)
    assert np.isclose(ad.bielliptic_plane_change(1.0, 0.7), 2.0 * np.sin(0.35))


# --- Lecture 8 -----------------------------------------------------------------


def test_launch_azimuth_and_inclination_are_inverse():
    latitude = np.radians(28.5)
    north, south = ad.launch_azimuth(np.radians(51.6), latitude)
    assert np.isclose(ad.launch_inclination(latitude, north), np.radians(51.6))
    assert np.isclose(ad.launch_inclination(latitude, south), np.radians(51.6))
    assert np.isnan(ad.launch_azimuth(np.radians(10.0), latitude)[0])   # inclination below the latitude
    assert np.isclose(ad.launch_inclination(latitude, 0.5 * np.pi), latitude)    # due east


def test_phasing_orbit_with_zero_phase_is_the_circle():
    a, period_ph, r_opposite, dv = ad.phasing_orbit(7000.0, 0.0, 3, ad.MU_EARTH)
    assert np.isclose(a, 7000.0) and np.isclose(r_opposite, 7000.0) and np.isclose(dv, 0.0)
    assert np.isclose(ad.synodic_period(2.0, 1.5), 4.0 * np.pi)
    assert np.isclose(ad.waiting_time(0.1, 0.3, 2.0, 1.5), (0.1 - 0.3) / 0.5 + 4.0 * np.pi)


def test_sun_synchronous_node_rate():
    # A well-known case: about 97.6 degrees at 550 km gives one turn of the node per year, eastward.
    rate = ad.nodal_regression_rate(ad.R_EARTH + 550.0, 0.0, np.radians(97.59), ad.MU_EARTH, ad.R_EARTH, ad.J2_EARTH)
    assert np.isclose(np.degrees(rate) * 86400.0, 360.0 / 365.2422, rtol=5e-3)


# --- Lecture 8: relative motion ------------------------------------------------

def _chief_and_deputy():
    mu = ad.MU_EARTH
    r_c, v_c = ad.coe2rv(8000.0, 0.2, np.radians(40.0), 0.3, 0.5, 0.4, mu)
    d0 = np.array([0.3, -0.5, 0.2, 1e-4, -2e-4, 1.5e-4])
    h = np.cross(r_c, v_c)
    e_x = r_c / np.linalg.norm(r_c)
    e_z = h / np.linalg.norm(h)
    C = np.vstack((e_x, np.cross(e_z, e_x), e_z))
    omega = h / np.linalg.norm(r_c) ** 2
    r_d = r_c + C.T @ d0[:3]
    v_d = v_c + C.T @ d0[3:] + np.cross(omega, C.T @ d0[:3])
    return mu, r_c, v_c, r_d, v_d, d0


def test_relative_state_and_gravity_gradient():
    mu, r_c, v_c, r_d, v_d, d0 = _chief_and_deputy()
    assert np.allclose(ad.relative_state_hill(r_c, v_c, r_d, v_d), d0, atol=1e-12)
    rho = r_d - r_c
    exact = ad.relative_acceleration_exact(rho, r_c, mu)
    linear = ad.gravity_gradient_acceleration(rho, r_c, mu)
    assert np.linalg.norm(exact - linear) < 3.0 * (np.linalg.norm(rho) / np.linalg.norm(r_c)) ** 2 * mu / np.linalg.norm(r_c) ** 2


def test_linearized_relative_motion_against_two_keplerian_orbits():
    from scipy.integrate import solve_ivp
    mu, r_c, v_c, r_d, v_d, d0 = _chief_and_deputy()
    t_end = 2374.0

    def rhs(t, y):
        r, v = ad.propagate_kepler_rv(r_c, v_c, t, mu)
        rr = np.linalg.norm(r)
        f_dot = np.linalg.norm(np.cross(r, v)) / rr**2
        return ad.lerm_derivatives(y, rr, f_dot, -2.0 * f_dot * np.dot(r, v) / rr**2, mu)
    lin = solve_ivp(rhs, (0.0, t_end), d0, rtol=1e-11, atol=1e-13).y[:, -1]
    r1, v1 = ad.propagate_kepler_rv(r_c, v_c, t_end, mu)
    r2, v2 = ad.propagate_kepler_rv(r_d, v_d, t_end, mu)
    exact = ad.relative_state_hill(r1, v1, r2, v2)
    assert np.linalg.norm(lin[:3] - exact[:3]) < 1e-3 * np.linalg.norm(exact[:3])      # second-order error


def test_tschauner_hempel_agrees_with_the_time_domain_equations():
    from scipy.integrate import solve_ivp
    mu, r_c, v_c, r_d, v_d, d0 = _chief_and_deputy()
    a, e, f0 = 8000.0, 0.2, 0.4
    period = 2.0 * np.pi * np.sqrt(a**3 / mu)

    def rhs(t, y):
        r, v = ad.propagate_kepler_rv(r_c, v_c, t, mu)
        rr = np.linalg.norm(r)
        f_dot = np.linalg.norm(np.cross(r, v)) / rr**2
        return ad.lerm_derivatives(y, rr, f_dot, -2.0 * f_dot * np.dot(r, v) / rr**2, mu)
    lin = solve_ivp(rhs, (0.0, period), d0, rtol=1e-11, atol=1e-13).y[:, -1]
    rho0 = 1.0 + e * np.cos(f0)
    f_dot0 = np.sqrt(mu * a * (1.0 - e * e)) / np.linalg.norm(r_c) ** 2
    bar0 = np.concatenate((rho0 * d0[:3], d0[3:] / f_dot0 * rho0 - e * np.sin(f0) * d0[:3]))
    th = solve_ivp(lambda f, y: ad.tschauner_hempel_derivatives(f, y, e), (f0, f0 + 2.0 * np.pi), bar0,
                   rtol=1e-11, atol=1e-13).y[:, -1]
    assert np.allclose(th[:3] / rho0, lin[:3], atol=1e-7)


def test_hill_clohessy_wiltshire_solution_and_drift():
    from scipy.integrate import solve_ivp
    n = np.sqrt(ad.MU_EARTH / 7000.0**3)
    s0 = np.array([1.0, -2.0, 0.5, 1e-4, -1.5 * n, 2e-4])
    num = solve_ivp(lambda t, y: ad.hcw_derivatives(y, n), (0.0, 5000.0), s0, rtol=1e-11, atol=1e-13).y[:, -1]
    assert np.allclose(num, ad.hcw_propagate(s0, n, 5000.0), atol=1e-9)
    x_c = ad.hcw_radial_offset(s0, n)
    assert np.isclose(ad.hcw_drift_rate(s0, n), -1.5 * n * x_c)
    one_rev = ad.hcw_propagate(s0, n, 2.0 * np.pi / n)
    assert np.isclose(one_rev[1] - s0[1], -3.0 * np.pi * x_c)                    # the phasing rule
    assert np.isclose(ad.hcw_radial_offset(one_rev, n), x_c)
    still = np.array([1.0, 0.0, 0.0, 0.0, -2.0 * n, 0.0])                          # equal semimajor axes
    assert np.isclose(ad.hcw_drift_rate(still, n), 0.0)
    assert np.allclose(ad.hcw_propagate(still, n, 2.0 * np.pi / n), still, atol=1e-9)
