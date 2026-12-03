# Shader translation

An Xbox shader container can carry both desktop-style metadata and console instructions. TuxBox reads the stage, signatures and root signature, decodes the instruction stream, and uses the binding information to translate the program. For example, an indexed load needs a buffer stride to turn the guest's element index into a byte address. An unsupported operation or unresolved binding can stop translation. [Container and instruction decoder](../runtime/dxbc/src/) · [Translator](../tools/shader-compiler/src/)

## Direct compute DXIL

Build the host compiler on x86-64 Linux and translate a local compute shader. The explicit Rust target selects a Linux executable in this workspace, whose default target builds Windows providers.

```sh
cargo build --locked --release --target x86_64-unknown-linux-gnu -p tuxbox-xshader --bin xshader
build/cargo/x86_64-unknown-linux-gnu/release/xshader input.dxbc --dxil-out output.dxil
dxv output.dxil -o validated.cso
```

With only `--dxil-out`, the compute backend writes a DXIL container directly. Supply `--root` when the pipeline provides an external root signature. Request `--hlsl-out` for translated source, or both outputs to compare translation paths. The validator checks the container. To check the program's behavior, dispatch it with matching bindings and compare GPU readback against a reference. [Compiler CLI](../tools/shader-compiler/src/main.rs) · [GPU checks](../tools/check_translator_gpu.py)

## Runtime compilation

The launcher and runtime shader worker also support a source-based path. The worker reads a pipeline request, invokes the translator and compiles the emitted HLSL for the host. The runtime cache code decides when the resulting shader can be reused. [Shader worker](../project_tuxbox/runtime_shaders.py) · [DXIL store](../project_tuxbox/dxil_store.py)

For compiler development, `python tools/shader_harness.py --help` lists checks for translation, validation and execution. Commands that need local requests or toolchains take a JSON configuration via `--config`. The configuration reader accepts paths for `requests`, `dxc`, `windows_dxc` and `proton`. Run `python tools/shader_harness.py inventory` to write the instruction report to `build/INSTRUCTIONS.md`. [Harness](../tools/shader_harness.py)
