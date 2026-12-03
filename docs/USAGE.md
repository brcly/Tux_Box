# Build and run

Run the commands below from the repository root. The inspection CLI requires Python 3.10 or newer and the packages in `requirements.txt`. Building the providers also requires Rust 1.95 or newer and the Windows x64 MSVC target.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
rustup target add x86_64-pc-windows-msvc
```

The activation command above is for a POSIX shell. In a Windows command prompt use `.venv\Scripts\activate.bat`. Use an x64 Visual Studio developer prompt with the Windows SDK on Windows. On x86-64 Linux, the build uses `clang-cl`, `lld-link` and the Windows CRT and SDK staged by xwin. Set `XWIN_SDK_ROOT` if they are outside the cargo-xwin cache. The Linux dev container specifies the compiler tools and has a post-create script for staging the SDK. Graphics fixtures also need a working DXC executable. [Build script](../build.py) · [Container configuration](../.devcontainer/devcontainer.json) · [SDK setup](../.devcontainer/post-create.sh)

## Build a guest

```sh
python build.py --help
python build.py lanes
python tuxbox.py inspect build/lanes/lanes.exe
```

The `lanes` target builds the verification guest and stages its DLLs in `build/lanes/`. Pass `--dxc /path/to/dxc` to the builder to select a shader compiler. The guest exercises the same app-local provider interfaces that the launcher uses. [Verification guest](../examples/lanes/README.md)

## Launch a prepared executable

```sh
python tuxbox.py run --backend proton --offline --log-file build/guest.log build/lanes/lanes.exe
```

On Linux, select `proton` or `wine`. Use `--proton` to supply a Proton installation and `--prefix` to select a Wine prefix. The `--offline` option uses util-linux `unshare` and requires permission to create a network namespace. The launcher enforces offline operation for executables that require it. On Windows, use `--backend native` for a guest that can run there.

The target can also be a package directory with a manifest. Use `--app-id` to select an application when a manifest has multiple entries. Put launcher options before the target. Arguments after the target go to the guest. [Argument parser](../tuxbox.py) · [Backend selection](../project_tuxbox/host.py)

## Inspect a launch

Use `--require-current-provider` to check that the staged D3D12 provider matches the local build. Use `--log-file` to retain launcher and guest diagnostics. For shader preparation on supported packages, `--prepare-only` returns before starting the guest. [Provider staging](../project_tuxbox/provider_staging.py) · [Shader preparation](../project_tuxbox/shader_prep.py)

`TUXBOX_CHECK_JOBS` sets the parallelism of checks that run guests. For implementation-specific environment controls, search the code for the exact name. This command lists switches with their source locations.

```sh
git grep --untracked -n -E 'TUXBOX_[A-Z0-9_]+' -- runtime project_tuxbox build.py tuxbox.py
```
