# Changes

All notable changes of PyAstroDyn-edu are listed here, the most recent first.
Function names may still change before version 0.1.0.

## 0.0.16 (December 2026)

- Lecture 8 added: combined maneuvers, launch, phasing, far and close
  rendezvous.
- New module `launch`: `launch_inclination`, `launch_azimuth`, `site_speed`,
  `launch_window_angle`.
- New module `phasing`: `phasing_orbit`, `drift_rate`, `synodic_period`,
  `hohmann_phase_angle`, `waiting_time`, `nodal_regression_rate`.
- New module `relative_motion`: `relative_acceleration_exact`,
  `gravity_gradient_acceleration`, `relative_state_hill`, `lerm_derivatives`,
  `tschauner_hempel_derivatives`, `hcw_derivatives`, `hcw_propagate`,
  `hcw_radial_offset`, `hcw_drift_rate`.
- New example problems 8.1 to 8.11, from "Moving the node: where to burn,
  and the cost" to "A rendezvous with a space station, from the launch to
  the last kilometers".
- Example problems 6.1, 7.2 and 7.7: the numbers of the later lectures
  quoted in their text follow the current plan of the course.
- No change of the other functions and of the other example problems.

## 0.0.15 (December 2026)

- New functions `vacant_foci` and `two_impulse_transfer` (module
  `maneuvers`): the two impulses that take a spacecraft from a point of one
  orbit to a point of any other orbit, on an ellipse of chosen semi-major
  axis through the two points.
- New example problem 7.7, "Two impulses between two arbitrary orbits".
- Two example problems of Lecture 7 are renumbered, to follow the order of
  the slides. Old to new: 7.7 (Hohmann transfer to the geostationary orbit)
  to 7.9; 7.9 (why changing the plane is expensive) to 7.10. Their data and
  results did not change.
- Example problem 7.8, "Hohmann or bi-elliptic?", now names the same book in
  the example and in the problems document (Curtis).
- README: Battin, and Prussing and Conway, added to the books cited; the
  text on the maneuvers, on the number of problems per lecture and on the
  module `plane_change` brought up to date.
- Example problem 7.4 gives the address of the game *Reboost*.
- Example problem 7.10, "Why changing the plane is expensive": new last
  section, from the desired inclination and node to the angle of the plane
  change (`plane_angle`) and its cost.
- No change of the other functions and of the other example problems.

## 0.0.14 (November 2026)

- The example problems of Lectures 6 to 8 are renumbered, to follow the order
  of the slides after the lectures were divided anew. The problems and their
  data did not change, only their numbers and folders. Old to new:
  6.1 to 6.3, 6.2 to 7.3, 6.3 to 7.5, 6.4 to 6.5, 6.5 to 6.4, 6.6 to 6.1,
  6.7 to 6.2, 6.8 to 7.6, 6.9 to 7.1, 6.10 to 7.4.
- New example problem 7.2, "From an impulse to the orbital elements, and
  back". The Hohmann and bi-elliptic examples are 7.7 and 7.8, the cost of a
  plane change is 7.9.
- The modules `launch` and `phasing` now belong to Lecture 8, with the
  examples on the node, the combined maneuvers, the launch, the phasing and
  the waiting orbits (8.1 to 8.10); the Lambert examples are 8.11 to 8.14.
- No change of the functions.

## 0.0.13 (November 2026)

- README, section 9: the use of AI is now disclosed with the line "AI use:
  code-by-intent" and the DOI of the note that describes it
  (https://doi.org/10.5281/zenodo.24626373).
- No change of the functions and of the example problems.

## 0.0.12 (November 2026)

- README corrected: the table "What is covered" and the first example no
  longer present the two-impulse coplanar transfers (Hohmann, bi-elliptic) as
  part of Lecture 6. They are taught in Lecture 7.
- No change of the functions and of the example problems.

## 0.0.11 (November 2026)

- Lecture 6 added, module `maneuvers`: rocket equation, impulsive burns,
  single-impulse maneuvers, tangential impulses at the apses, burn of finite
  duration, and the functions of the two-impulse coplanar transfers
  (Hohmann, bi-elliptic), which are taught at the start of Lecture 7: their
  example problems come with Lecture 7.
- Ten example problems of Lecture 6 (`examples/lecture06`), each as a
  script and as a notebook, and the notebook
  `notebooks/Lecture06_maneuvers_1.ipynb`.
- No change of the functions of Lectures 1 to 5.

## 0.0.10 (November 2026)

- DOI of the library (all versions) added to the README and the citation file.
- README: where to find the library (GitHub, PyPI, Zenodo) and how to cite it.
- `.zenodo.json` added, so that Zenodo takes the author with ORCID, the license
  and the keywords from it.
- "Licence" spelled "license" throughout, as in the MIT License.
- README: a picture of typical Earth orbits computed with the library
  (`docs/thumbnail.png`, made by `tools/make_thumbnail.py`).
- No change of the functions.

## 0.0.9 (November 2026)

First version distributed outside the author's group.

- Part 1 of the course, Lectures 1 to 5: the two-body equation of motion and
  its integrals, numerical integration, conic sections, elliptical orbits,
  anomalies and Kepler's equation, rotation matrices, orbital elements and
  Lagrange coefficients; units and scaling.
- Lecture 7: coplanar transfers and the pure plane change.
- Lecture 8: combined maneuvers, launch, phasing and waiting orbits; the Lambert problem and targeting.
- Example problems for every lecture, each as a script and as a notebook,
  with stored results and an independent check.
- Documents generated from the code: function guide, problems, cross-reference
  with other tools; a getting-started guide.
