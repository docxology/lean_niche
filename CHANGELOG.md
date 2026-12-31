# Changelog

All notable changes to `lean_niche` are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and
[Calendar Versioning](https://calver.org/) for new development.

## [Unreleased]

### Changed

- Move Sphinx and its extensions into a Python 3.13+ documentation group with
  Docutils 0.23.2. Keep Python 3.11 package support and the existing Python 3.12
  manuscript validation job.

## [2026.12.30] (planned)

### Changed

- Align the Python distribution, Python and LaTeX utilities, citation metadata
  and methods note on a development calendar version. The Lean library retains
  its independent version. The 0.2.0 release record remains unchanged.

### Fixed

- Corrected the potential energy signs in the Python nonlinear oscillator so the undamped energy trace reflects only numerical integration error (#62).
- Keep unsubmitted Lean sources and printed declaration names out of proof results and return a failing exit status when per-file verification fails.
- Correct the PID plant and sampling, continuous-time LQR gain, Student t intervals and trajectory divergence estimate.
- Distinguish unsettled responses from final-sample entry, omit undefined correlations for constant data and validate the time grid for chaos detection.
- Use the same timestamps for vehicle updates and reports, reject nonfinite samples and remove unsupported dashboard verdicts.
- Render measured values in reports, preserve numeric sample arrays in JSON and count the observations used for each interval.
- Enable pytest configuration and discovery in both test trees. Repair the production build, profiling and notebook targets.

### Removed

- Remove the Docker targets, which had no build recipe in this repository.

## [0.2.0] - 2026-12-26

### Added

- Adopted the docxology public-repository standard documentation surfaces: guides, API reference index, verification record, compliance profile, and manuscript metadata.
- Added repository-standard sanity tests under `tests/`.
- Aligned package, citation, changelog, and manuscript metadata at version `0.2.0`.
