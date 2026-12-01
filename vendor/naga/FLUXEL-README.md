# `fluxel-naga`

`fluxel-naga` is a Fluxel-maintained build of Naga 27.0.3. DX12 and Vulkan use its WGSL front end. The package preserves the upstream Rust library name `naga`.

This package exists only to preserve a correct native shader-lowering route for
Fluxel RHI's RenderGraph- and rendering-pipeline-oriented execution model. It
does not define a convenience graphics API or a second RHI abstraction.

Repository: https://github.com/fluxel-project/fluxel-rhi

## Why this fork exists

The upstream 27.0.3 HLSL writer does not correctly select fixed storage-buffer array descriptors independently from byte offsets and cannot emit the fixed uniform-struct descriptor-array form required by Fluxel's DX12 backend. This fork corrects those routes. Unsupported dynamic or nested buffer arrays still return a writer error.

DX12 and Vulkan share validation for standard WGSL immediate types and their accessible words. DX12 lowers them through its HLSL writer. Vulkan uses SPIR-V push constants and emits half-precision storage declarations for the selected shader's interfaces. Retire the fork when upstream covers these routes and the corresponding backend regressions pass.

## Compatibility and license

The package is named `fluxel-naga`, while its Rust library crate remains `naga`. It is based on upstream Naga 27.0.3 and retains the upstream `MIT OR Apache-2.0` license. See [`FLUXEL-PATCH.md`](FLUXEL-PATCH.md) for the patch scope and provenance; upstream source licenses are included in this package.

Repository: https://github.com/fluxel-project/fluxel-rhi
