# XG layout oracle

Compares `tuxbox-xg-layout` with the console's own `XGComputeTexture2DLayout`, which is
supplied separately as `xg_xs.dll`. Nothing from that library is included in this repository.

`Plane::compute` is the calculator the D3D12 provider uses for these layouts. The oracle runs
the same descriptor through both implementations and compares the first plane and the resource
totals byte for byte.

## Running it

```sh
cargo xwin build -p tuxbox-xg-layout-oracle --target x86_64-pc-windows-msvc --release
TUXBOX_XG_DLL_DIR=/path/to/dlls wine build/cargo/x86_64-pc-windows-msvc/release/tuxbox-xg-layout-oracle.exe
```

`wine` can be the one inside a Proton distribution, for example
`<proton>/files/bin/wine`, with a `WINEPREFIX` of its own. The library is a plain Win32 DLL
that needs no GPU.

Without `TUXBOX_XG_DLL_DIR`, or when the library cannot be loaded, the program reports a skip
and exits 0, so a checkout without the file still builds and passes.

A mismatch names the first differing byte and exits 1.

## Results on 29 November 2026

One hundred and thirty-two cases: 40 two-dimensional resources (twenty tiled `0x105`, the same
twenty linear `0x100`), 24 microtiled (`0x101`, `0x102`), 24 volumes (linear and 4 KiB),
24 sparse 64 KiB planes (`0x109`, `0x10a`, `0x111`, `0x112`), 12 depth-stencil surfaces
(`D32`, `D24S8`, `D16`, `D32S8X24`) and 8 row-major block-compressed resources declared as
staging, where they are legal.

| Outcome | Cases | Detail |
| --- | --- | --- |
| Identical | 120 | Sizes, offsets, pitches, alignments, swizzle modes and tail element offsets agree byte for byte |
| One field apart | 0 | |
| Console rejects, we place | 12 | Row-major block-compressed resources with default usage |
| Unsupported by us | 0 | |

Every volume, every staging readback, every microtiled RGBA8/RGBA16F plane, every sparse
64 KiB plane and every depth-stencil surface matched without a change. The 4 KiB and sparse
64 KiB families now also report the console's `MipTailOffsetElements` for every mip in the tail.

Three differences were fixed:

- **Tail mip swizzle.** `XG_RESOURCE_LAYOUT` reported our internal marker `1` for mips in the
  mip tail, where the console reports `5`. `Plane::into_abi` now translates every level and the
  XG provider writes that form. (`abi_layout_reports_the_mode_for_tail_mips`)
- **Block-compressed microtiles.** `compute_microtile` declined every BC format, so a title
  asking for a 256-byte swizzled BC texture got `E_NOTIMPL` where the console places one. The
  extents are now measured in storage elements (4x4 blocks) rather than texels; all twelve BC
  microtile cases then matched. (`block_compressed_microtiles_place`)
- **Tail element offsets.** The console fills `MipTailOffsetElements` with the element position
  of each image inside the shared tail; the calculator left it zero. `tail_offset_4k` and
  `tail_offset_64k` now pack the same X/Y/Z bitfield. The byte offsets were already correct, so
  no address moves. (`tail_offset_elements_name_the_image_in_the_tail`)

One difference cannot be settled in the calculator. A row-major block-compressed resource is
rejected by the console when the resource is a default one and placed when it is a staging
one — the same descriptor, a different `Usage`. `Desc` carries no usage, so `Plane::compute`
places both and rejecting there would break the staging readback path. The distinction lives in
the XG entry point, which now returns the console's `E_INVALIDARG` for the default-usage form
(`runtime/xg/src/textures.rs`). The table therefore still lists those twelve descriptors as
"console rejects, we place": that is the calculator's view, not the provider's.

`MipTailOffsetElements` is the last `u32` of a mip record. `OffsetBytes` gives the image's byte
offset in the resource; `MipTailOffsetElements` gives its element position inside the shared
tail. The console fills both, and so do we now.

## Which library

TuxBox targets the console's `xg_xs.dll`, file version `10.0.19041.7032`, with its 21 exports
(`evidence/library-status.json`). The GDK's `26100` build exposes the same 21 shared exports and
produces the same table for these cases; its extra exports and fourteenth vtable slot are not
part of the console ABI. The tail packing was measured on the `26100` build, which fills the
same field the `19041` build does.

## Known gaps in coverage

- **Multisampled colour.** Not comparable through this entry point. Asking for a sample count
  on `XGComputeTexture2DLayout` returns a layout that ignores it: 256x256 of RGBA8 comes back
  as 262144 bytes whether the request says 2, 4 or 8 samples, at a 256-byte alignment, while
  `Plane::multisampled_color` scales the size by the sample count and aligns to 64 KiB. Either
  this call does not describe multisampled surfaces, or their request shape is one this harness
  has not found. `msaa_color.rs` stays unverified rather than assumed wrong.
- **Depth request shape.** The console refused the depth descriptors the harness first sent and
  accepted them once `MiscFlags` was zero, so the harness sends that shape. What the field means
  for a depth surface is not established here.

## How this relates to the existing differentials

`tools/check_xg_texture2d.py` and its siblings already run one guest against both DLLs and
compare 7,020 layouts plus sampled element addresses. Their subset is one sample, one or three
mips, staging linear or 4 KiB default, which never reaches a mip tail and never asks for a
microtiled BC plane. This harness does not replace them: it widens the subset to full mip
chains, microtiles and volumes, and compares the whole `XG_RESOURCE_LAYOUT` rather than a
bounded set of fields. Run both.
