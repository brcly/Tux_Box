# Runtime verification guest

This x64 executable exercises the app-local graphics, memory and input providers. The build creates the shader fixtures from source and stages the guest with its DLLs in `build/lanes/`. [Build requirements](../../docs/USAGE.md) · [Guest entry point](game.cpp)

## Self-test

```sh
python build.py lanes
python tuxbox.py verify --only lanes-selftest --output build/lanes-check.json
```

The verifier launches the built guest and records the scenario results. Use `--windows-dxc` to point it at the directory containing `dxcompiler.dll` and `dxil.dll` for scenarios that compile shaders at runtime. Use `python tuxbox.py verify --help` to select a narrower suite or specify an adapter. For example, `--only lanes-compute-root` exercises compute resource bindings. [Suite definitions](../../project_tuxbox/verify.py)
