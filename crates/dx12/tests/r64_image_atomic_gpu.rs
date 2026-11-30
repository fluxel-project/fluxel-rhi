//! Admission and execution of the native DX12 scalar R64Uint image ABI.
#![cfg(all(windows, feature = "hardware-tests"))]

use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::{Dx12, Dx12Instance};
use windows::{
    Win32::Graphics::{Direct3D12::*, Dxgi::Common::DXGI_FORMAT_R32G32_UINT},
    core::Interface,
};

#[path = "support/mod.rs"]
mod support;
#[path = "r64_image_atomic_gpu/workload.rs"]
mod workload;
use support::block;

const FEATURES: [&str; 3] = [
    SHADER_FEATURE_INT64_ATOMIC_IMAGE_R64UINT_ADD,
    SHADER_FEATURE_INT64_ATOMIC_IMAGE_R64UINT_UMIN,
    SHADER_FEATURE_INT64_ATOMIC_IMAGE_R64UINT_UMAX,
];
const STORAGE_COPY: TextureUsage = TextureUsage::STORAGE_BINDING
    .union(TextureUsage::COPY_SRC)
    .union(TextureUsage::COPY_DST);

fn texture_desc() -> TextureDesc {
    TextureDesc {
        label: None,
        dimension: TextureDimension::D2,
        extent: [3, 1, 1],
        array_layers: 1,
        format: TextureFormat::R64Uint,
        mip_levels: 1,
        samples: 1,
        usage: STORAGE_COPY,
        view_formats: vec![],
    }
}

#[test]
fn r64_image_admission_agrees_with_native_adapter_facts() {
    let instance = Dx12Instance::new().unwrap().instance().unwrap();
    let adapters = instance.enumerate().unwrap();
    assert!(!adapters.is_empty());
    for adapter in adapters {
        let device = block(instance.open(DeviceRequest {
            adapter: adapter.id,
            required_features: vec![],
        }))
        .unwrap_or_else(|error| panic!("{}: {error:?}", adapter.name));
        let supported = native_r64_support(&device, &adapter.name);
        workload::check_shader_routes(&device, supported);
        let caps = device.capabilities();
        assert_eq!(
            [
                caps.shader_int64_atomic_image_r64uint_add,
                caps.shader_int64_atomic_image_r64uint_umin,
                caps.shader_int64_atomic_image_r64uint_umax,
            ],
            [supported; 3],
            "{}",
            adapter.name
        );
        let desc = texture_desc();
        let texture = device.create_texture(&desc);
        assert_eq!(texture.is_ok(), supported, "{}", adapter.name);
        match device.texture_support(&desc) {
            Support::Supported(facts) => {
                assert_eq!(facts.compatible_view_formats, [TextureFormat::R64Uint]);
                assert!(!facts.filterable);
                assert_eq!(facts.sample_counts, [1]);
            }
            Support::Unsupported(reason) => {
                assert_eq!(texture.err(), Some(Error::Unsupported(reason)))
            }
        }
        let storage = |format, dimension, access, stage| {
            let query = device.storage_texture_binding_support(format, dimension, access, &[stage]);
            let layout = device.create_bind_group_layout(&BindGroupLayoutDesc {
                label: None,
                entries: vec![storage_entry(0, format, dimension, access, stage)],
            });
            assert_eq!(
                query,
                layout.map(drop),
                "{} {dimension:?} {access:?} {stage:?}",
                adapter.name
            );
            query.is_ok()
        };
        for (format, dimension, access, stage, expected) in [
            (
                TextureFormat::R64Uint,
                TextureViewDimension::D2,
                StorageAccess::Atomic,
                ShaderStage::Compute,
                supported,
            ),
            (
                TextureFormat::R64Uint,
                TextureViewDimension::D2Array,
                StorageAccess::Atomic,
                ShaderStage::Compute,
                false,
            ),
            (
                TextureFormat::R64Uint,
                TextureViewDimension::D2,
                StorageAccess::Atomic,
                ShaderStage::Fragment,
                false,
            ),
            (
                TextureFormat::R64Uint,
                TextureViewDimension::D2,
                StorageAccess::ReadWrite,
                ShaderStage::Compute,
                false,
            ),
            (
                TextureFormat::Rg64Uint,
                TextureViewDimension::D2,
                StorageAccess::Atomic,
                ShaderStage::Compute,
                false,
            ),
        ] {
            assert_eq!(storage(format, dimension, access, stage), expected);
        }
        for invalid in [
            TextureDesc {
                usage: STORAGE_COPY | TextureUsage::TEXTURE_BINDING,
                ..desc.clone()
            },
            TextureDesc {
                usage: STORAGE_COPY | TextureUsage::RENDER_ATTACHMENT,
                ..desc.clone()
            },
            TextureDesc {
                usage: TextureUsage::COPY_SRC,
                ..desc.clone()
            },
            TextureDesc {
                mip_levels: 2,
                ..desc.clone()
            },
            TextureDesc {
                array_layers: 2,
                ..desc.clone()
            },
            TextureDesc {
                samples: 4,
                ..desc.clone()
            },
            TextureDesc {
                dimension: TextureDimension::D1,
                ..desc.clone()
            },
            TextureDesc {
                view_formats: vec![TextureFormat::Rg32Uint],
                ..desc.clone()
            },
            TextureDesc {
                format: TextureFormat::Rg64Uint,
                ..desc.clone()
            },
        ] {
            assert!(matches!(
                device.texture_support(&invalid),
                Support::Unsupported(_)
            ));
            assert!(device.create_texture(&invalid).is_err());
        }
    }
}

fn storage_entry(
    binding: u32,
    format: TextureFormat,
    dimension: TextureViewDimension,
    access: StorageAccess,
    stage: ShaderStage,
) -> BindGroupLayoutEntry {
    BindGroupLayoutEntry {
        binding,
        visibility: vec![stage],
        ty: BindingType::StorageTexture {
            format,
            dimension,
            access,
        },
        count: BindingCount::One,
        partially_bound: false,
        nonuniform_indexing: false,
    }
}

fn native_r64_support(device: &Device<Dx12>, adapter: &str) -> bool {
    let domain = device.native_interop().unwrap();
    // SAFETY: the guard retains the borrowed COM device through the probes.
    unsafe {
        let guard = domain.acquire(NativeInteropRequest::Device).unwrap();
        let pointer = guard.raw_pointer();
        let native = ID3D12Device::from_raw_borrowed(&pointer).unwrap();
        let mut model = D3D12_FEATURE_DATA_SHADER_MODEL {
            HighestShaderModel: D3D_SHADER_MODEL_6_6,
        };
        let mut int64 = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
        let mut atomics = D3D12_FEATURE_DATA_D3D12_OPTIONS9::default();
        let mut format = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
            Format: DXGI_FORMAT_R32G32_UINT,
            ..Default::default()
        };
        let sm66 = query(native, D3D12_FEATURE_SHADER_MODEL, &mut model)
            && model.HighestShaderModel.0 >= D3D_SHADER_MODEL_6_6.0;
        let int64 = query(native, D3D12_FEATURE_D3D12_OPTIONS1, &mut int64)
            && int64.Int64ShaderOps.as_bool();
        let typed_int64 = query(native, D3D12_FEATURE_D3D12_OPTIONS9, &mut atomics)
            && atomics.AtomicInt64OnTypedResourceSupported.as_bool();
        let format = query(native, D3D12_FEATURE_FORMAT_SUPPORT, &mut format)
            && format.Support1.contains(
                D3D12_FORMAT_SUPPORT1_TEXTURE2D | D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW,
            )
            && format.Support2.contains(
                D3D12_FORMAT_SUPPORT2_UAV_TYPED_LOAD | D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE,
            );
        println!(
            "{adapter}: SM6.6={sm66} Int64ShaderOps={int64} OPTIONS9 typed Int64={typed_int64} R32G32_UINT D2 typed load/store={format}"
        );
        sm66 && int64 && typed_int64 && format
    }
}

/// # Safety
/// `value` must be the initialized output structure for `feature`.
unsafe fn query<T>(native: &ID3D12Device, feature: D3D12_FEATURE, value: &mut T) -> bool {
    // SAFETY: the caller selects the structure type; the pointer stays valid for this call.
    unsafe {
        native.CheckFeatureSupport(
            feature,
            std::ptr::from_mut(value).cast(),
            std::mem::size_of::<T>() as u32,
        )
    }
    .is_ok()
}
