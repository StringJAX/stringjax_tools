# Changelog

Notable changes to StringJAX Tools, newest first. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

## [0.2.1] - 2026-10-29

### Fixed
- `run_in_subprocess`: processes started by the target outlived the call when the child exited
  abnormally (a crash, out of memory, `os._exit`, a failed write of the result), since only the
  child itself killed its process group. The parent now kills what is left in the group after the
  child's exit. Where `os.waitid` exists (Linux; macOS from Python 3.13) it waits without reaping
  the child (`WNOWAIT`), so the group id cannot be reused in between; otherwise (macOS with Python
  3.12) it reaps first, which is safe while the group has members (POSIX does not reuse the id of
  an existing process group). A child already reaped elsewhere (`SIGCHLD` ignored) is handled;
  its exit code is then unknown and reported as 0.
  The child's own kill is in a `finally`, after printing why a write of the result failed.
- A fork of the parent while another thread held the module's lock left the forked process with
  a held lock (its first `run_in_subprocess` call deadlocked), and a fork between the creation of
  a lifeline pipe and its registration copied the pipe. The fork hooks now hold the lock across
  the fork, and the forked process gets a new lock. The lock is reentrant, so a fork from the
  thread that holds it does not deadlock.
- A target using a `multiprocessing` Manager failed on macOS with Python 3.12 (`OSError: AF_UNIX
  path too long`): the child's private `TMPDIR` plus the Manager's socket name exceeded the
  104-byte limit (108 on Linux). The directory is now named `sjt-…`, and it is created under
  `/tmp` when the default base is too long and the Python version does not shorten such paths
  itself (`multiprocessing` does from about 3.13.6/3.13.7, not in 3.12 nor 3.13.0-3.13.5).
- A classmethod inherited by a subclass ran on the base class (`Sub.method` was sent as
  `"Base.method"`); it is now sent by the class it is bound to.
- `git_state` honoured `GIT_DIR`, `GIT_WORK_TREE` and the other variables that point git at
  another repository, so it could describe the wrong one, and treated `[`, `*` and `?` in a file
  name as glob patterns. It now runs git without those variables (configuration variables such
  as `GIT_CONFIG_*` are kept) and with `--literal-pathspecs`.

## [0.2.0] - 2026-10-28

### Added
- `run_in_subprocess` and `ChildProcessFailed` (`stringjax_tools.process`): run a module-level
  function in a fresh Python process with an enforced timeout. On expiry the child and every
  process in its process group are killed (`TimeoutError`); when the function returns or raises,
  the group is killed too, so nothing it started outlives the call. An exception in the child
  raises `ChildProcessFailed` (a `RuntimeError`, picklable) with its type and traceback; warnings
  are re-emitted in the parent with the nearest built-in category; if the parent dies, the child
  removes its temporary files and stops, also when the parent has forked; the function may itself
  start `multiprocessing` workers (also under `spawn`). Unlike a timer that
  interrupts the main thread, it works when a library has installed its own SIGINT handler and
  when the call runs compiled code or worker processes. POSIX only.
- `provenance`, `package_info` and `git_state` (`stringjax_tools.reproducibility`): a JSON-safe
  record of the code a result came from (distribution and module versions, a flag when they
  disagree, whether the install is editable, source directory, full git commit and dirty state,
  JAX's version and 64-bit setting), without importing the packages described.
- A release workflow (`.github/workflows/release.yml`): pushing a tag `vX.Y.Z` builds the sdist
  and wheel, runs `twine check --strict`, refuses a tag that differs from the built version, and
  publishes to PyPI through Trusted Publishing; a manual run only builds and checks.
- A feature-tour notebook (`documentation/source/notebooks/00_crucial_features.ipynb`) and its
  documentation pages (added after 0.1.0, first released here).
- This changelog and `CITATION.cff`.

### Changed
- Requires Python 3.12 or later (was 3.10), as the other StringJAX packages do; CI tests 3.12 and 3.13.
  Current JAX releases need Python 3.11 (JAX 0.7) or 3.12 (JAX 0.12); on Python 3.10 or 3.11, pip keeps
  stringjax-tools 0.1.0.
- Read the Docs builds with `fail_on_warning: true`, as CI already did (`-W`).

### Fixed
- The project URLs pointed at `github.com/StringJAX/stringjax-tools`, which does not exist; they
  now point at `github.com/StringJAX/stringjax_tools` (also in the documentation theme).

## [0.1.0] - 2026-06-30

First release: `auto_vmap` and its defaults, `vmapping_func` and `vmapping_func_cached`,
`jit_with_static_args`, `is_static`, `jit_with_dynamic_static_args`,
`configure_compilation_cache`, `PytreePolicy` and the pytree flattening helpers.
