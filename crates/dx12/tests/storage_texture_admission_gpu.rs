//! Typed UAV admission on the opened DX12 adapter.
#![cfg(all(windows, feature = "hardware-tests"))]

use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::{Dx12, Dx12Instance};
use std::sync::Arc;
use windows::{
    Win32::Graphics::{Direct3D12::*, Dxgi::Common::*},
    core::Interface,
};

#[path = "storage_texture_admission_gpu/bgra.rs"]
mod bgra;
#[path = "storage_texture_admission_gpu/dimensions.rs"]
mod dimensions;
#[path = "storage_texture_admission_gpu/mip_roles.rs"]
mod mip_roles;
#[path = "storage_texture_admission_gpu/srgb.rs"]
mod srgb;
#[path = "support/mod.rs"]
mod support;
use support::block;

const FORMATS: &[(TextureFormat, DXGI_FORMAT)] = &[
    (TextureFormat::R32Float, DXGI_FORMAT_R32_FLOAT),
    (TextureFormat::R32Uint, DXGI_FORMAT_R32_UINT),
    (TextureFormat::Rg32Float, DXGI_FORMAT_R32G32_FLOAT),
    (TextureFormat::Rgba8Unorm, DXGI_FORMAT_R8G8B8A8_UNORM),
    (TextureFormat::Rgba8Snorm, DXGI_FORMAT_R8G8B8A8_SNORM),
    (TextureFormat::Rgba16Snorm, DXGI_FORMAT_R16G16B16A16_SNORM),
    (TextureFormat::Rgba16Unorm, DXGI_FORMAT_R16G16B16A16_UNORM),
    (TextureFormat::Rg8Unorm, DXGI_FORMAT_R8G8_UNORM),
    (TextureFormat::R16Snorm, DXGI_FORMAT_R16_SNORM),
    (TextureFormat::Rgb10a2Unorm, DXGI_FORMAT_R10G10B10A2_UNORM),
    (TextureFormat::Rg11b10Ufloat, DXGI_FORMAT_R11G11B10_FLOAT),
    (TextureFormat::Bgra8Unorm, DXGI_FORMAT_B8G8R8A8_UNORM),
];

#[test]
fn typed_uav_support_matches_layout_and_bind_group_creation() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let native = native_device(&device);
    let mut store_only = false;
    for &(format, dxgi) in FORMATS {
        let (load, store) = typed_access(&native, dxgi);
        println!("{format:?}: native typed UAV load={load}, store={store}");
        store_only |= store && !load;
        check_format(&device, format, load, store);
    }
    if !store_only {
        eprintln!(
            "SKIP: no selected format has typed store without typed load on the default adapter"
        );
    }
}

#[test]
fn typed_uav_d1_d3_admission_matches_native_dimension_bits() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let native = native_device(&device);
    for (dimension, native_dimension) in [
        (TextureViewDimension::D1, D3D12_FORMAT_SUPPORT1_TEXTURE1D),
        (TextureViewDimension::D3, D3D12_FORMAT_SUPPORT1_TEXTURE3D),
    ] {
        for &(format, dxgi) in FORMATS {
            let (load, store) = typed_access_for_dimension(&native, dxgi, native_dimension);
            println!("{format:?} {dimension:?}: native typed UAV load={load}, store={store}");
            check_dimension_format(&device, format, dimension, load, store);
        }
    }
}

fn check_dimension_format(
    device: &Device<Dx12>,
    format: TextureFormat,
    dimension: TextureViewDimension,
    load: bool,
    store: bool,
) {
    let desc = dimension_texture_desc(format, dimension);
    let support = device.texture_support(&desc);
    let created = device.create_texture(&desc);
    assert_eq!(
        matches!(support, Support::Supported(_)),
        created.is_ok(),
        "{format:?} {dimension:?} allocation query/create parity"
    );
    let expected_allocation = load || store;
    assert_eq!(
        created.is_ok(),
        expected_allocation,
        "{format:?} {dimension:?} typed UAV allocation"
    );
    let view = match created {
        Ok(texture) => {
            let view_desc = view_desc(format, dimension, 0..1);
            let view_query = device.texture_view_usage_support(
                &texture,
                &view_desc,
                TextureUsage::STORAGE_BINDING,
            );
            let view = device.create_texture_view_with_usage(
                &texture,
                &view_desc,
                TextureUsage::STORAGE_BINDING,
            );
            assert_eq!(
                view_query,
                view.as_ref().map(|_| ()).map_err(Clone::clone),
                "{format:?} {dimension:?} storage view query/create parity"
            );
            Some(view.expect("typed UAV allocation must create its matching view"))
        }
        Err(_) => None,
    };
    for (access, expected) in [
        (StorageAccess::Read, load),
        (StorageAccess::Write, store),
        (StorageAccess::ReadWrite, load && store),
    ] {
        let layout = check_layout(device, format, dimension, access, &[ShaderStage::Compute]);
        assert_eq!(
            layout.is_some(),
            expected,
            "{format:?} {dimension:?} {access:?}"
        );
        if let Some(layout) = layout {
            let view = view
                .as_ref()
                .expect("an admitted storage layout requires an admitted typed UAV view");
            device
                .create_bind_group(&BindGroupDesc {
                    label: None,
                    layout: &layout,
                    entries: &[BindGroupEntry {
                        binding: 0,
                        resource: BindingResource::TextureView(&view),
                    }],
                })
                .unwrap();
        }
    }
}

fn check_format(device: &Device<Dx12>, format: TextureFormat, load: bool, store: bool) {
    for dimension in [TextureViewDimension::D2, TextureViewDimension::D2Array] {
        let view = (load || store).then(|| storage_view(device, format, dimension));
        for (access, expected) in [
            (StorageAccess::Read, load),
            (StorageAccess::Write, store),
            (StorageAccess::ReadWrite, load && store),
        ] {
            let layout = check_layout(device, format, dimension, access, &[ShaderStage::Compute]);
            assert_eq!(
                layout.is_some(),
                expected,
                "{format:?} {dimension:?} {access:?}"
            );
            if let Some(layout) = layout {
                let resource = BindingResource::TextureView(view.as_ref().unwrap());
                device
                    .create_bind_group(&BindGroupDesc {
                        label: None,
                        layout: &layout,
                        entries: &[BindGroupEntry {
                            binding: 0,
                            resource,
                        }],
                    })
                    .unwrap();
            }
        }
    }
}

#[test]
fn srgb_and_cube_storage_layouts_are_rejected() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    for format in [TextureFormat::Rgba8UnormSrgb, TextureFormat::Bgra8UnormSrgb] {
        for access in [
            StorageAccess::Read,
            StorageAccess::Write,
            StorageAccess::ReadWrite,
        ] {
            assert!(
                check_layout(
                    &device,
                    format,
                    TextureViewDimension::D2,
                    access,
                    &[ShaderStage::Compute]
                )
                .is_none()
            );
        }
    }
    for dimension in [TextureViewDimension::Cube, TextureViewDimension::CubeArray] {
        assert!(
            check_layout(
                &device,
                TextureFormat::R32Uint,
                dimension,
                StorageAccess::Write,
                &[ShaderStage::Compute]
            )
            .is_none()
        );
    }

    let cube = device
        .create_texture(&texture_desc(TextureFormat::R32Uint, 6))
        .unwrap();
    for (dimension, expected) in [
        (TextureViewDimension::D2Array, true),
        (TextureViewDimension::Cube, false),
        (TextureViewDimension::CubeArray, false),
    ] {
        let view = view_desc(TextureFormat::R32Uint, dimension, 0..6);
        check_view(
            &device,
            &cube,
            &view,
            TextureUsage::STORAGE_BINDING,
            expected,
        );
    }
}

fn check_view(
    device: &Device<Dx12>,
    texture: &Texture<Dx12>,
    desc: &TextureViewDesc,
    usage: TextureUsage,
    expected: bool,
) {
    let query = device.texture_view_usage_support(texture, desc, usage);
    let created = device.create_texture_view_with_usage(texture, desc, usage);
    assert_eq!(created.is_ok(), expected, "{desc:?} {usage:?}");
    assert_eq!(query, created.map(drop));
}

#[test]
fn atomic_layout_is_compute_only_and_exact_operations_are_shader_features() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let caps = device.capabilities();
    let exchange = [
        (
            SHADER_FEATURE_TEXTURE_ATOMIC_R32UINT_EXCHANGE,
            caps.texture_atomic_r32uint_exchange_compute,
        ),
        (
            SHADER_FEATURE_TEXTURE_ATOMIC_R32UINT_COMPARE_EXCHANGE,
            caps.texture_atomic_r32uint_compare_exchange_compute,
        ),
    ];
    let any_operation = [
        caps.texture_atomic_r32uint_compute,
        caps.texture_atomic_r32uint_min_compute,
        caps.texture_atomic_r32uint_max_compute,
        caps.texture_atomic_r32uint_and_compute,
        caps.texture_atomic_r32uint_or_compute,
        caps.texture_atomic_r32uint_xor_compute,
        caps.texture_atomic_r32uint_exchange_compute,
        caps.texture_atomic_r32uint_compare_exchange_compute,
    ]
    .into_iter()
    .any(|supported| supported);
    let atomic = |format, stages: &[ShaderStage]| {
        check_layout(
            &device,
            format,
            TextureViewDimension::D2,
            StorageAccess::Atomic,
            stages,
        )
    };
    let compute_layout = atomic(TextureFormat::R32Uint, &[ShaderStage::Compute]);
    assert_eq!(compute_layout.is_some(), any_operation);
    if let Some(layout) = compute_layout {
        let view = storage_view(&device, TextureFormat::R32Uint, TextureViewDimension::D2);
        device
            .create_bind_group(&BindGroupDesc {
                label: None,
                layout: &layout,
                entries: &[BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::TextureView(&view),
                }],
            })
            .unwrap();
    }
    assert!(atomic(TextureFormat::R32Uint, &[ShaderStage::Fragment]).is_none());
    assert!(
        atomic(
            TextureFormat::R32Uint,
            &[ShaderStage::Compute, ShaderStage::Fragment]
        )
        .is_none()
    );
    assert!(atomic(TextureFormat::Rgba8Unorm, &[ShaderStage::Compute]).is_none());

    // Route selection consults the specific operation, whereas the layout is
    // valid when at least one operation is exposed for the format and stage.
    let wgsl: &[u8] = br#"
@compute @workgroup_size(1) fn cs() {}
@fragment fn fs() -> @location(0) vec4<f32> { return vec4<f32>(0.0); }
"#;
    let hlsl: &[u8] = br#"
[numthreads(1, 1, 1)] void cs() {}
float4 fs() : SV_Target0 { return 0.0; }
"#;
    let descriptor = |format, bytes: &[u8], feature: &str, name: &str, stage| ShaderDesc {
        label: None,
        format,
        bytes: Arc::from(bytes),
        entries: vec![ShaderEntryPoint {
            name: name.into(),
            stage,
            workgroup_size: (stage == ShaderStage::Compute).then_some([1, 1, 1]),
        }],
        required_features: (!feature.is_empty())
            .then(|| feature.into())
            .into_iter()
            .collect(),
    };
    let supported_route =
        |desc: &ShaderDesc| !matches!(device.shader_route(desc), ShaderRoute::Unsupported);
    assert!(supported_route(&descriptor(
        ShaderFormat::Wgsl,
        wgsl,
        "",
        "cs",
        ShaderStage::Compute
    )));
    assert_eq!(
        supported_route(&descriptor(
            ShaderFormat::Wgsl,
            wgsl,
            SHADER_FEATURE_TEXTURE_ATOMIC_R32UINT_ADD,
            "cs",
            ShaderStage::Compute,
        )),
        caps.texture_atomic_r32uint_compute
    );
    for (feature, supported) in exchange {
        assert_eq!(
            supported_route(&descriptor(
                ShaderFormat::Hlsl(60),
                hlsl,
                feature,
                "cs",
                ShaderStage::Compute
            )),
            supported
        );
        assert!(!supported_route(&descriptor(
            ShaderFormat::Wgsl,
            wgsl,
            feature,
            "cs",
            ShaderStage::Compute
        )));
        assert!(!supported_route(&descriptor(
            ShaderFormat::Hlsl(60),
            hlsl,
            feature,
            "fs",
            ShaderStage::Fragment
        )));
        println!("{feature}: HLSL compute route {supported}, WGSL and fragment rejected");
    }
}

fn check_layout(
    device: &Device<Dx12>,
    format: TextureFormat,
    dimension: TextureViewDimension,
    access: StorageAccess,
    stages: &[ShaderStage],
) -> Option<BindGroupLayout<Dx12>> {
    let query = device.storage_texture_binding_support(format, dimension, access, stages);
    let layout = device.create_bind_group_layout(&BindGroupLayoutDesc {
        label: None,
        entries: vec![BindGroupLayoutEntry {
            binding: 0,
            visibility: stages.to_vec(),
            ty: BindingType::StorageTexture {
                format,
                dimension,
                access,
            },
            count: BindingCount::One,
            partially_bound: false,
            nonuniform_indexing: false,
        }],
    });
    assert_eq!(
        query,
        layout.as_ref().map(|_| ()).map_err(Clone::clone),
        "{format:?} {dimension:?} {access:?} {stages:?}"
    );
    layout.ok()
}

fn storage_view(
    device: &Device<Dx12>,
    format: TextureFormat,
    dimension: TextureViewDimension,
) -> TextureView<Dx12> {
    let (layers, selected) = if dimension == TextureViewDimension::D2 {
        (1, 0..1)
    } else {
        (3, 1..2)
    };
    let texture = device
        .create_texture(&texture_desc(format, layers))
        .unwrap();
    device
        .create_view(&texture, &view_desc(format, dimension, selected))
        .unwrap()
}

fn texture_desc(format: TextureFormat, array_layers: u32) -> TextureDesc {
    TextureDesc {
        label: None,
        dimension: TextureDimension::D2,
        extent: [4, 4, 1],
        array_layers,
        format,
        mip_levels: 1,
        samples: 1,
        usage: TextureUsage::STORAGE_BINDING,
        view_formats: vec![],
    }
}

fn dimension_texture_desc(format: TextureFormat, dimension: TextureViewDimension) -> TextureDesc {
    TextureDesc {
        label: None,
        dimension: if dimension == TextureViewDimension::D1 {
            TextureDimension::D1
        } else {
            TextureDimension::D3
        },
        extent: if dimension == TextureViewDimension::D1 {
            [4, 1, 1]
        } else {
            [4, 4, 4]
        },
        array_layers: 1,
        format,
        mip_levels: 1,
        samples: 1,
        usage: TextureUsage::STORAGE_BINDING,
        view_formats: vec![],
    }
}

fn view_desc(
    format: TextureFormat,
    dimension: TextureViewDimension,
    layers: std::ops::Range<u32>,
) -> TextureViewDesc {
    TextureViewDesc {
        format,
        dimension,
        aspects: TextureAspects::COLOR,
        mips: 0..1,
        layers,
    }
}

fn native_device(device: &Device<Dx12>) -> ID3D12Device {
    let domain = device.native_interop().unwrap();
    // SAFETY: the interop guard retains the native device while the fixture clones its reference.
    unsafe {
        let guard = domain.acquire(NativeInteropRequest::Device).unwrap();
        ID3D12Device::from_raw_borrowed(&guard.raw_pointer())
            .unwrap()
            .clone()
    }
}

fn typed_access(device: &ID3D12Device, format: DXGI_FORMAT) -> (bool, bool) {
    typed_access_for_dimension(device, format, D3D12_FORMAT_SUPPORT1_TEXTURE2D)
}

fn typed_access_for_dimension(
    device: &ID3D12Device,
    format: DXGI_FORMAT,
    dimension: D3D12_FORMAT_SUPPORT1,
) -> (bool, bool) {
    let mut facts = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
        Format: format,
        ..Default::default()
    };
    // SAFETY: FORMAT_SUPPORT accepts this initialized feature structure and fills it synchronously.
    let result = unsafe {
        device.CheckFeatureSupport(
            D3D12_FEATURE_FORMAT_SUPPORT,
            std::ptr::from_mut(&mut facts).cast(),
            std::mem::size_of_val(&facts) as u32,
        )
    };
    if result.is_err()
        || !facts.Support1.contains(
            dimension | D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW,
        )
    {
        return (false, false);
    }
    (
        facts
            .Support2
            .contains(D3D12_FORMAT_SUPPORT2_UAV_TYPED_LOAD),
        facts
            .Support2
            .contains(D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE),
    )
}
