# AcpHal provider

`AcpHal.dll` exports the ten names in `AcpHal.def`. The Rust provider backs the APU heaps with host virtual memory, assigns 32-bit heap-relative APU addresses, and allocates every SHAPE context array in the `apu_context_set` record that `abi.h` declares. One `ApuCreateHeap` call splits the region into a cached and a non-cached heap that share one APU address space. The behaviour we measured: a non-cached size of 0 asks for a ~1MB default, a cached size of 0 is `E_INVALIDARG`, and a later call returns `APU_E_HEAP_ALREADY_ALLOCATED`. An APU heap call that runs before `ApuCreateHeap` allocates the defaults first — a 64MB cached heap and a ~1MB non-cached one — which is what the title sees when its audio path runs first. `ApuAlloc` takes the heap its flags name and returns `E_INVALIDARG` for an alignment of 0, below four or not a power of two. Blocks are kept in a first-fit free list: `ApuFree` returns a block to its heap and merges it with free neighbours, and `ApuHeapGetState` fills the 20-byte state (free, allocated and lost bytes, largest free block, allocation count) of the heap its flag names, or reports `APU_E_HEAP_NOT_ALLOCATED` when the default heaps cannot be allocated.

`AcpHalAllocateShapeContexts` allocates the SRC, EQ/Comp, Filt/Vol, DMA, XMA and PCM arrays from the APU heap, zeroes each one, and writes both its virtual pointer and APU address. The record is `0x60` bytes; the XMA array pointer sits at offset `0x38` and its 32-bit APU address at `0x58`, so the title's `0x200` contexts span `0x8000` bytes at 64 bytes each. It rejects counts above the `MAX_*_CONTEXTS` limits, a SRC count that is not `xma_count + pcm_count`, and a second allocation without a release with `ACP_ALREADY_ALLOCATED`. `AcpHalReleaseShapeContexts` returns all six arrays and reports `ACP_NOT_ALLOCATED` when there is nothing to release. The title has three release call sites, so confirm in a Frosty trace that its teardown tolerates the second-release failure rather than assuming it.

`AcpHalCreate` returns the six-slot `acp_channel`. `connect`, `submit` and `disconnect` report `S_OK`, as earlier builds did, because the title's audio path treats a failure as fatal; each writes one warning, naming the call and its arguments, that the ACP command queue is not implemented. `pop` returns false and `count` returns zero, as before, and `release` frees the object.

`abi.h` is this repository's own declaration of the contract the provider implements: the `apu_context_set` record, the six context sizes, the context maxima, `acp_message`, the six-slot `acp_channel` and the APU heap entry points the control calls. Every size, offset and result value in it is stated as a fact about what the title and provider exchange, not taken from a vendor header. `abi.cpp` static-asserts every size and offset in it, and `src/lib.rs` asserts the same values for the Rust layout, so the declaration, the provider and the control cannot drift apart without a failed build. `guest.cpp` is the control: it exercises the XMA-only, all-six, invalid and maximum-XMA shapes and the six channel slots, and compares the heap's allocated bytes with the declared `sizeof` values.

Build with `python build.py acphal`; no environment variables are needed:

```sh
python build.py acphal
```

Create the Proton GE prefix once as described in the repository `AGENTS.md`, then run the control:

```sh
GE=~/.local/share/Steam/compatibilitytools.d/GE-Proton11-15-x86_64
cd build/acphal
WINEPREFIX=/tmp/opencode/ge-compat/pfx \
WINEDLLOVERRIDES="d3d12=n;d3d12core=n;dxgi=n;d3d11=n;d3d10core=n;d3d9=n" \
"$GE/files/bin/wine" ./acphal-control.exe
```

It must print `acphal PASS shapes=xma,all-six,invalid,max-xma channel=honest`. Source compilation alone does not count as behavioral coverage; the control is the behavioral check.
