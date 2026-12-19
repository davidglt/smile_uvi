# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.11.1] - 2026-12-19

### Fixed

- **Thread-safety in worker threads**: `start_download` and
  `start_video` now read all tkinter variables (`var_date`, `var_samples`,
  `var_prefix`, `var_fps`, `var_source`) on the main thread and pass plain
  values to the background workers via `threading.Thread(args=...)`.
  The worker functions (`_worker_download`, `_worker_video`) no longer call
  `.get()` on any `tk.Variable`, eliminating the race condition described in
  tkinter's threading rules. The local variable previously named `source`
  in the render loop of `_worker_download` was renamed to `source_img` to
  avoid shadowing the new `source` parameter.

[Unreleased]: https://github.com/dragonit-es/smile_uvi/compare/v1.11.1...HEAD
[1.11.1]: https://github.com/dragonit-es/smile_uvi/compare/v1.11...v1.11.1
