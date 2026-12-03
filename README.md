<p align="center">
  <img src="docs/assets/tuxbox-banner.svg" alt="TuxBox — Xbox Series compatibility for Linux and Windows" width="100%">
</p>

TuxBox is a compatibility layer for Xbox Series X|S software on x86-64 PCs. The guest runs as a Windows executable. App-local DLLs provide console interfaces for graphics, memory, audio, storage and input. On Linux the launcher starts the guest through Proton or Wine. On Windows it starts the executable directly.

An executable's imports tell you which providers it needs. Graphics adds another translation step: the D3D12 provider receives console pipeline descriptions and shader containers, and the shader tools translate supported programs for desktop Direct3D. Support depends on the calls a program makes and the instruction forms and resource bindings its shaders use.

## Inspect a package

From the repository root, install the Python dependency and point the inspector at a local package directory or executable.

```sh
python -m pip install -r requirements.txt
python tuxbox.py inspect /path/to/package
```

Inspection reads the package manifest or PE headers without launching the executable. Use `--json` for machine-readable output. To exercise the runtime itself, build the included verification guest and run a self-test. [Build and run](docs/USAGE.md) · [Guest self-test](examples/lanes/README.md#self-test)

## Find the implementation

| Area | Entry point |
| --- | --- |
| CLI, launch backends and shader preparation | [tuxbox.py](tuxbox.py) and [project_tuxbox](project_tuxbox/) |
| Guest DLLs and console data formats | [runtime](runtime/) |
| Graphics device, resources and command lists | [D3D12 provider](runtime/d3d12/src/) |
| Shader extraction, instruction decoding and translation | [DXBC reader](runtime/dxbc/src/), [compiler](tools/shader-compiler/src/) and [DXIL writer](tools/dxil/src/) |
| Build targets and executable checks | [build.py](build.py), [verification suites](project_tuxbox/verify.py) and [tests](tests/) |

[Shader translation](docs/SHADERS.md) · [Contributing](CONTRIBUTING.md) · [Apache 2.0 license](LICENSE) · [Third-party notices](docs/REFERENCES.md)
