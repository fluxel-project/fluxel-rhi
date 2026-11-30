//! Native typeless depth allocation and exact typed plane descriptor admission.
#![cfg(all(windows, feature = "hardware-tests"))]

use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::{Dx12, Dx12Instance};
use windows::{
    Win32::Graphics::{Direct3D12::*, Dxgi::Common::*},
    core::Interface,
};

#[path = "depth_srv_admission_gpu/cube.rs"]
mod cube;
#[path = "depth_srv_admission_gpu/roles.rs"]
mod roles;
#[path = "support/mod.rs"]
mod support;
use support::block;

struct Format {
    core: TextureFormat,
    allocation: DXGI_FORMAT,
    attachment: DXGI_FORMAT,
    depth: DXGI_FORMAT,
    stencil: Option<DXGI_FORMAT>,
}

const FORMATS: &[Format] = &[
    Format {
        core: TextureFormat::Depth16Unorm,
        allocation: DXGI_FORMAT_R16_TYPELESS,
        attachment: DXGI_FORMAT_D16_UNORM,
        depth: DXGI_FORMAT_R16_UNORM,
        stencil: None,
    },
    Format {
        core: TextureFormat::Depth24PlusStencil8,
        allocation: DXGI_FORMAT_R24G8_TYPELESS,
        attachment: DXGI_FORMAT_D24_UNORM_S8_UINT,
        depth: DXGI_FORMAT_R24_UNORM_X8_TYPELESS,
        stencil: Some(DXGI_FORMAT_X24_TYPELESS_G8_UINT),
    },
    Format {
        core: TextureFormat::Depth32Float,
        allocation: DXGI_FORMAT_R32_TYPELESS,
        attachment: DXGI_FORMAT_D32_FLOAT,
        depth: DXGI_FORMAT_R32_FLOAT,
        stencil: None,
    },
    Format {
        core: TextureFormat::Depth32FloatStencil8,
        allocation: DXGI_FORMAT_R32G8X24_TYPELESS,
        attachment: DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
        depth: DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS,
        stencil: Some(DXGI_FORMAT_X32_TYPELESS_G8X24_UINT),
    },
];

#[test]
fn allocations_and_sampled_planes_match_native_depth_formats() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let native = native_device(&device);
    for format in FORMATS {
        for (dimension, view_dimension, dimension_bit, samples, layers) in [
            (
                TextureDimension::D1,
                TextureViewDimension::D1,
                D3D12_FORMAT_SUPPORT1_TEXTURE1D,
                1,
                1,
            ),
            (
                TextureDimension::D2,
                TextureViewDimension::D2,
                D3D12_FORMAT_SUPPORT1_TEXTURE2D,
                1,
                1,
            ),
            (
                TextureDimension::D2,
                TextureViewDimension::D2,
                D3D12_FORMAT_SUPPORT1_TEXTURE2D,
                4,
                1,
            ),
            (
                TextureDimension::D2,
                TextureViewDimension::D2Array,
                D3D12_FORMAT_SUPPORT1_TEXTURE2D,
                4,
                2,
            ),
        ] {
            let desc = TextureDesc {
                label: None,
                dimension,
                extent: [
                    4,
                    if dimension == TextureDimension::D1 {
                        1
                    } else {
                        4
                    },
                    1,
                ],
                array_layers: layers,
                format: format.core,
                mip_levels: 1,
                samples,
                usage: TextureUsage::TEXTURE_BINDING | TextureUsage::RENDER_ATTACHMENT,
                view_formats: vec![],
            };
            let load_bit = sample_load_bit(samples);
            let allocation_support = supports(&native, format.allocation, dimension_bit);
            let depth_support = supports(&native, format.depth, load_bit);
            let stencil_support = format
                .stencil
                .map(|stencil| supports(&native, stencil, load_bit));
            let expected = allocation_support
                && depth_support
                && stencil_support.unwrap_or(true)
                && supports(
                    &native,
                    format.attachment,
                    dimension_bit | D3D12_FORMAT_SUPPORT1_DEPTH_STENCIL,
                )
                && multisample_quality(&native, format.attachment, samples);
            println!(
                "{:?} {view_dimension:?} {samples}x: typeless dimension {allocation_support}, depth load {depth_support}, stencil load {stencil_support:?}, admitted {expected}",
                format.core
            );
            let query = device.texture_support(&desc);
            let created = device.create_texture(&desc);
            assert_eq!(
                created.is_ok(),
                expected,
                "{:?} {view_dimension:?} {samples}x",
                format.core
            );
            match query {
                Support::Unsupported(reason) => {
                    assert_eq!(created.err(), Some(Error::Unsupported(reason)))
                }
                Support::Supported(facts) => {
                    assert!(!facts.filterable);
                    assert!(facts.sample_counts.contains(&samples));
                    check_views(
                        &device,
                        &created.unwrap(),
                        format,
                        view_dimension,
                        samples,
                        layers,
                    );
                }
            }
        }
    }
}

#[test]
fn depth_cube_uses_plane_cube_support_with_layered_allocation() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let native = native_device(&device);
    let usage = TextureUsage::TEXTURE_BINDING;
    for format in FORMATS {
        let desc = TextureDesc {
            label: None,
            dimension: TextureDimension::D2,
            extent: [4, 4, 1],
            array_layers: 13,
            format: format.core,
            mip_levels: 1,
            samples: 1,
            usage,
            view_formats: vec![],
        };
        let Support::Supported(_) = device.texture_support(&desc) else {
            continue;
        };
        let texture = device.create_texture(&desc).unwrap();
        let plane_has_cube = supports(
            &native,
            format.depth,
            D3D12_FORMAT_SUPPORT1_TEXTURECUBE | D3D12_FORMAT_SUPPORT1_SHADER_LOAD,
        );
        for (dimension, layers) in [
            (TextureViewDimension::Cube, 0..6),
            (TextureViewDimension::Cube, 1..7),
            (TextureViewDimension::CubeArray, 1..13),
        ] {
            let desc = TextureViewDesc {
                format: format.core,
                dimension,
                aspects: TextureAspects::DEPTH,
                mips: 0..1,
                layers,
            };
            let query = device.texture_view_usage_support(&texture, &desc, usage);
            let view = device.create_texture_view_with_usage(&texture, &desc, usage);
            assert_eq!(
                view.is_ok(),
                plane_has_cube,
                "{:?} {:?}",
                format.core,
                desc.layers
            );
            assert_eq!(query, view.as_ref().map(|_| ()).map_err(Clone::clone));
            if let Ok(view) = view {
                bind(&device, &view, dimension, false, TextureSampleType::Depth).unwrap();
            }
            if format.stencil.is_some() {
                let combined = TextureViewDesc {
                    aspects: TextureAspects::DEPTH | TextureAspects::STENCIL,
                    ..desc
                };
                let error = Error::Unsupported("DX12 sampled cube view needs one aspect");
                assert_eq!(
                    device.texture_view_usage_support(&texture, &combined, usage),
                    Err(error.clone())
                );
                assert_eq!(
                    device
                        .create_texture_view_with_usage(&texture, &combined, usage)
                        .err(),
                    Some(error)
                );
            }
        }
        println!(
            "{:?}: typed depth plane cube support {plane_has_cube}",
            format.core
        );
    }
}

fn check_views(
    device: &Device<Dx12>,
    texture: &Texture<Dx12>,
    format: &Format,
    dimension: TextureViewDimension,
    samples: u32,
    layers: u32,
) {
    let depth = TextureAspects::DEPTH;
    let stencil = TextureAspects::STENCIL;
    let full = if format.stencil.is_some() {
        depth | stencil
    } else {
        depth
    };
    let view_desc = |aspects| TextureViewDesc {
        format: format.core,
        dimension,
        aspects,
        mips: 0..1,
        layers: 0..layers,
    };
    let attachment = view_desc(full);
    assert_eq!(
        device.texture_view_usage_support(texture, &attachment, TextureUsage::RENDER_ATTACHMENT),
        Ok(())
    );
    device
        .create_texture_view_with_usage(texture, &attachment, TextureUsage::RENDER_ATTACHMENT)
        .unwrap();
    for (aspect, sample_type, wrong_type) in [
        (depth, TextureSampleType::Depth, TextureSampleType::Uint),
        (stencil, TextureSampleType::Uint, TextureSampleType::Depth),
    ] {
        if aspect == stencil && format.stencil.is_none() {
            continue;
        }
        let desc = view_desc(aspect);
        let usage = TextureUsage::TEXTURE_BINDING;
        assert_eq!(
            device.texture_view_usage_support(texture, &desc, usage),
            Ok(())
        );
        let view = device
            .create_texture_view_with_usage(texture, &desc, usage)
            .unwrap();
        assert_eq!(
            bind(device, &view, dimension, samples > 1, sample_type),
            Ok(())
        );
        assert_eq!(
            bind(device, &view, dimension, samples > 1, wrong_type),
            Err(Error::InvalidState)
        );
    }
    if format.stencil.is_some() {
        let usage = TextureUsage::TEXTURE_BINDING;
        let refusal = Error::Unsupported("DX12 sampled depth-stencil view needs one aspect");
        assert_eq!(
            device.texture_view_usage_support(texture, &attachment, usage),
            Err(refusal.clone())
        );
        assert_eq!(
            device
                .create_texture_view_with_usage(texture, &attachment, usage)
                .err(),
            Some(refusal)
        );
        let combined = device.create_view(texture, &attachment).unwrap();
        assert_eq!(
            bind(
                device,
                &combined,
                dimension,
                samples > 1,
                TextureSampleType::Depth
            ),
            Err(Error::Unsupported("DX12 sampled texture without SRV"))
        );
    }
}

fn bind(
    device: &Device<Dx12>,
    view: &TextureView<Dx12>,
    dimension: TextureViewDimension,
    multisampled: bool,
    sample: TextureSampleType,
) -> Result<()> {
    let layout = device.create_bind_group_layout(&BindGroupLayoutDesc {
        label: None,
        entries: vec![BindGroupLayoutEntry {
            binding: 0,
            visibility: vec![ShaderStage::Compute],
            ty: BindingType::SampledTexture {
                sample,
                dimension,
                multisampled,
            },
            count: BindingCount::One,
            partially_bound: false,
            nonuniform_indexing: false,
        }],
    })?;
    device
        .create_bind_group(&BindGroupDesc {
            label: None,
            layout: &layout,
            entries: &[BindGroupEntry {
                binding: 0,
                resource: BindingResource::TextureView(view),
            }],
        })
        .map(drop)
}

fn sample_load_bit(samples: u32) -> D3D12_FORMAT_SUPPORT1 {
    if samples == 1 {
        D3D12_FORMAT_SUPPORT1_SHADER_LOAD
    } else {
        D3D12_FORMAT_SUPPORT1_MULTISAMPLE_LOAD
    }
}

fn native_device(device: &Device<Dx12>) -> ID3D12Device {
    let domain = device.native_interop().unwrap();
    // SAFETY: the guard retains the native device while the fixture clones its COM reference.
    unsafe {
        let guard = domain.acquire(NativeInteropRequest::Device).unwrap();
        ID3D12Device::from_raw_borrowed(&guard.raw_pointer())
            .unwrap()
            .clone()
    }
}

fn supports(native: &ID3D12Device, format: DXGI_FORMAT, required: D3D12_FORMAT_SUPPORT1) -> bool {
    let mut facts = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
        Format: format,
        ..Default::default()
    };
    // SAFETY: FORMAT_SUPPORT fills this initialized structure synchronously.
    unsafe {
        native.CheckFeatureSupport(
            D3D12_FEATURE_FORMAT_SUPPORT,
            std::ptr::from_mut(&mut facts).cast(),
            std::mem::size_of_val(&facts) as u32,
        )
    }
    .is_ok()
        && facts.Support1.contains(required)
}

fn multisample_quality(native: &ID3D12Device, format: DXGI_FORMAT, samples: u32) -> bool {
    if samples == 1 {
        return true;
    }
    let mut facts = D3D12_FEATURE_DATA_MULTISAMPLE_QUALITY_LEVELS {
        Format: format,
        SampleCount: samples,
        ..Default::default()
    };
    // SAFETY: MULTISAMPLE_QUALITY_LEVELS fills this initialized structure synchronously.
    unsafe {
        native.CheckFeatureSupport(
            D3D12_FEATURE_MULTISAMPLE_QUALITY_LEVELS,
            std::ptr::from_mut(&mut facts).cast(),
            std::mem::size_of_val(&facts) as u32,
        )
    }
    .is_ok()
        && facts.NumQualityLevels > 0
}
