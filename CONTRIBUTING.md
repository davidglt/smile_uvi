<!-- Updated: 2026-12-24 -->
# Contributing

English only: code, comments, commit messages, issues, pull requests and
documentation.

## Setup

Python 3.9 or newer (the project is developed and tested with 3.14).

```bash
git clone https://github.com/davidglt/smile_uvi.git
cd smile_uvi
python -m venv .venv
.venv\Scripts\activate        # Windows
source .venv/bin/activate     # Linux / macOS
pip install -r requirements.txt
pip install pytest            # test runner, not a runtime dependency
```

`requirements.txt` holds runtime dependencies only. Every module the
application imports must be listed there.

## Running the tests

The suite is offline: it uses fake sessions, stub widgets and generated
images. There is no continuous integration in this repository; the gate is the
local run on both development systems (Windows and WSL).

```bash
python -m pytest -q                                  # whole suite
python -m pytest -q tests/test_smile_orbit.py        # one file
```

During development run focused checks after the last relevant change. Run the
whole suite on both systems only immediately before merging into `main`, on the
final committed head, with a clean tree and the commit hash read before and
after each run. GUI code is exercised through stub panels: no Tk main loop and
no real display are involved.

## Branches

One branch per change, never work directly on `main`. Prefixes:

| Prefix | Use |
|---|---|
| `fix/` | behaviour fixes |
| `feature/` | new behaviour |
| `test/` | tests only |
| `docs/` | documentation only |

## Commits

Signed with the SSH key already configured (`commit.gpgsign=true`,
`gpg.format=ssh`). Never `--no-gpg-sign`; if signing fails, stop and report it.

Header: `<type>: <imperative summary>`, lower case, no trailing period.

| Type | Use |
|---|---|
| `fix:` | behaviour fix |
| `feat:` | new capability |
| `test:` | tests, including regression tests for a fixed bug |
| `docs:` | documentation |
| `chore:` | tooling, ignore rules, packaging |

The body says what was run (platform, interpreter, exact command, counts) and
what was not. Each commit carries its tests and its documentation.

## Pull request checklist

- [ ] The change is on its own branch and cites its issue with `Refs #N`
      (`Closes #N` only once every box in the issue is checked and the author
      asked for the closure).
- [ ] Focused checks ran on Windows and in WSL after the last relevant change.
- [ ] The full suite ran on both systems on the final committed head; the
      description names the commit, the platform, the Python version, the exact
      command and the counts.
- [ ] New parameters (paths, executables, limits, timeouts) are configurable
      and documented, never hardcoded.
- [ ] Every new module is in `requirements.txt`; every new document is reachable
      from `README.md`.
- [ ] The `Updated:` comment of every touched file changed.
- [ ] Negative control: the new test fails when the fix is reverted.

## Releases

The version lives in four places and they must match in the resulting `main`
commit: `__version__` in `smile_uvi.py`, `**Version:**` in `README.md`,
`CHANGELOG.md` and the assertion in `tests/test_worker_args.py`.

- Patch release: increment patch when major and minor are unchanged.
- Minor release: increment minor, reset patch to 0. Major release: increment
  major, reset minor and patch to 0.
- Add the changelog entry (`## [x.y.z] - YYYY-MM-DD`) and its comparison link
  `[x.y.z]: https://github.com/davidglt/smile_uvi/compare/vX.Y.Z...vX.Y.Z`.
- A commit that changes only ignore rules does not change the version, the
  changelog or the README.

After the merge into `main`, tag the final commit with a signed annotated tag
and verify it:

```bash
git tag -s vX.Y.Z <commit> -F <message-file>
git tag -v vX.Y.Z
git push origin refs/tags/vX.Y.Z
```

Report the tag object hash, the commit it points to and the output of
`git tag -v`.
