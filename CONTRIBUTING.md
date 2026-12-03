# Contributing

Keep changes focused on one behavior. Reproduce a bug with a small input, a unit test or a guest self-test before changing the implementation. For a runtime regression, compare the same input, cache state, settings and host against a known build. Include the observed result and the command that reproduced it.

Open pull requests against `main`, with one change per pull request. Coordinate work on the relevant issue or the [tracking issue](https://github.com/brcly/TuxBox/issues/533). Agree on changes of more than a few hundred lines, or changes that recompile many cached shaders, before opening the pull request. Report which guest you ran, the host and what you observed.

## Test what your change touches

Run the code checks from the repository root.

```sh
python tuxbox.py check --no-gpu
```

The runner builds the shader compiler and checks Python, Rust, Windows types, linting and formatting. CI also builds Rust documentation and runs Miri on selected crates. Use Python 3.10 or newer, Rust 1.95 or newer, the Windows x64 MSVC target and a Linux DXC for the compiler checks. [Check runner](project_tuxbox/check.py) · [CI workflow](.github/workflows/ci.yml)

For runtime or shader changes, run `python tuxbox.py check --changed` to select GPU suites from the changed paths. Use `python tuxbox.py check` for the full check. Shared GPU paths need runs on both AMD and NVIDIA hardware. Record the adapter, backend, command, pass and failure counts, and any skipped checks. A shader validator checks the output format. Use a GPU readback to check the values the program produces.

## Repository conventions

- Keep Rust files under 1,200 lines and put crate tests under `src/tests/`. Match the surrounding code and run `cargo fmt --all --check`.
- Select graphics behavior from driver capabilities. Gate a patch to external code on an exact match of the input bytes.
- Keep retail binaries, shaders from titles, captures, logs, credentials and Wine prefixes outside Git. Use synthetic inputs for regression tests.
- Record measurements in `evidence/` only for checks that ran. Use `python tuxbox.py status` to read the recorded results, or `python tuxbox.py status --svg build/progress.svg` to render the map locally.
- Retain attribution and third-party licenses with contributions. [Project license](LICENSE) · [Third-party notices](docs/REFERENCES.md)
