# Publishing qubo-wisard

Operational notes for releasing the package. Not part of the installed package or the
research README; this file documents a process, it does not run one. Nothing in this
repository currently publishes anything automatically.

## Local build and check (already exercised during packaging review)

```bash
python3 -m pip install build twine
rm -rf dist build src/*.egg-info
python3 -m build
python3 -m twine check dist/*
```

This produces `dist/qubo_wisard-0.1.0-py3-none-any.whl` and
`dist/qubo_wisard-0.1.0.tar.gz`. Inspect their contents before ever uploading:

```bash
python3 -m zipfile -l dist/qubo_wisard-0.1.0-py3-none-any.whl
tar -tzf dist/qubo_wisard-0.1.0.tar.gz
```

Both should contain only `qubo_wisard/`, `qubo_wizard/` (the compatibility alias),
packaging metadata, and (sdist only) `tests/`. Neither should ever contain
`paper_neurocomputing/`, `experiments/`, `analysis/`, `data/`, the course-project flat
modules, or any result artifact.

## TestPyPI workflow (manual, for you to run)

TestPyPI is a separate index from PyPI with its own account and its own Trusted Publisher
registration; publishing there does not affect the real PyPI package name.

1. **Build**, as above.
2. **Metadata validation**: `twine check dist/*` (already passing as of this review).
3. **Publish to TestPyPI.** Two ways, pick one:
   - Manually, once you have a TestPyPI API token (Account Settings -> API tokens on
     test.pypi.org): `python3 -m twine upload --repository testpypi dist/*`. Store the
     token in your local `~/.pypirc` or an environment variable, never in a repository
     file.
   - Via the `.github/workflows/publish.yml` `workflow_dispatch` trigger (target:
     `testpypi`), once Trusted Publishing is configured (see below): no token needed.
4. **Install from TestPyPI** in a scratch virtual environment, pulling runtime
   dependencies from the real PyPI (TestPyPI does not mirror it):
   ```bash
   python3 -m venv /tmp/testpypi-check
   /tmp/testpypi-check/bin/pip install \
       --index-url https://test.pypi.org/simple/ \
       --extra-index-url https://pypi.org/simple/ \
       qubo-wisard
   ```
5. **Basic import test**:
   ```bash
   /tmp/testpypi-check/bin/python -c "import qubo_wisard; print(qubo_wisard.__version__)"
   ```
6. Do not run the paper's experiments against a TestPyPI install; it exists to validate
   packaging, not to reproduce results.

## PyPI release (once you decide to publish for real)

1. Resolve the remaining human decisions first: final author list, whether `qubo_wizard`
   should say anything different, and whatever the citation should say at that point. The
   license is settled (MIT; see `LICENSE`).
2. Bump `version` in `pyproject.toml` (the one authoritative source; nothing else declares
   it).
3. Create a GitHub Release (tag + release notes) through the GitHub UI or `gh release
   create`. This is the trigger the `publish.yml` workflow listens for.
4. The workflow runs the test suite, builds, checks the distribution, and publishes to
   PyPI through Trusted Publishing. You watch it run in the Actions tab; nothing in this
   repository auto-approves or auto-merges that step.

## Trusted Publishing setup (manual, one-time, on PyPI and GitHub; not done here)

Trusted Publishing lets GitHub Actions publish to PyPI via short-lived OIDC tokens instead
of a long-lived API token stored as a secret. Nothing below has been registered by this
review; you do this yourself, once, on each service:

**On PyPI** (and separately on TestPyPI, if you want the manual `workflow_dispatch` path):
1. Create the `qubo-wisard` project on PyPI. The very first publish under Trusted
   Publishing can be a "pending" publisher, registered before the project exists; see
   PyPI's own "publishing" docs for the current exact flow, since this changes
   occasionally.
2. Under the project's Settings -> Publishing, add a GitHub Trusted Publisher with:
   - Owner: `AstroNatasha`
   - Repository: `QUBO-WiSARD`
   - Workflow filename: `publish.yml`
   - Environment name: `pypi` (for the PyPI publisher) or `testpypi` (for the TestPyPI
     one), and must match the `environment:` key used in the respective job in
     `.github/workflows/publish.yml`.

**On GitHub:**
1. Repository Settings -> Environments -> create `pypi` and, if you plan to use the manual
   TestPyPI path, `testpypi`. Environment protection rules (e.g. required reviewers) are
   optional but recommended for `pypi`, since that step is irreversible.
2. No secrets to add for either environment: Trusted Publishing needs none. If you later
   add a fallback token-based path, store it as an environment secret, never as a
   repository-level secret and never in a file in this repository.

## What was checked, and what was not

This review built the package, ran `twine check`, installed the wheel into a clean
throwaway virtual environment, and ran a representative import/fit/predict example against
that install (not just an editable install). It did not upload anything anywhere, did not
register a Trusted Publisher, and did not create a PyPI or TestPyPI account or project.
