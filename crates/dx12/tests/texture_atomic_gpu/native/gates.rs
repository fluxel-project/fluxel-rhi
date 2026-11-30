//! Native format support, shader routing, and binding admission.

use super::*;
use windows::{
    Win32::Graphics::{Direct3D12::*, Dxgi::Common::*},
    core::Interface,
};

const OPERATIONS: [D3D12_FORMAT_SUPPORT2; 8] = [
    D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_ADD,
    D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_UNSIGNED_MIN_OR_MAX,
    D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_UNSIGNED_MIN_OR_MAX,
    D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_BITWISE_OPS,
    D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_BITWISE_OPS,
    D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_BITWISE_OPS,
    D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_EXCHANGE,
    D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_COMPARE_STORE_OR_COMPARE_EXCHANGE,
];

#[test]
fn native_r32_atomic_routes_match_native_format_caps() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let caps = device.capabilities();
    for (signed, format, dxgi, features, reported, dxil) in [
        (
            false,
            TextureFormat::R32Uint,
            DXGI_FORMAT_R32_UINT,
            UINT,
            [
                caps.texture_atomic_r32uint_compute,
                caps.texture_atomic_r32uint_min_compute,
                caps.texture_atomic_r32uint_max_compute,
                caps.texture_atomic_r32uint_and_compute,
                caps.texture_atomic_r32uint_or_compute,
                caps.texture_atomic_r32uint_xor_compute,
                caps.texture_atomic_r32uint_exchange_compute,
                caps.texture_atomic_r32uint_compare_exchange_compute,
            ],
            UINT_DXIL,
        ),
        (
            true,
            TextureFormat::R32Sint,
            DXGI_FORMAT_R32_SINT,
            SINT,
            [
                caps.texture_atomic_r32sint_compute,
                caps.texture_atomic_r32sint_min_compute,
                caps.texture_atomic_r32sint_max_compute,
                caps.texture_atomic_r32sint_and_compute,
                caps.texture_atomic_r32sint_or_compute,
                caps.texture_atomic_r32sint_xor_compute,
                caps.texture_atomic_r32sint_exchange_compute,
                caps.texture_atomic_r32sint_compare_exchange_compute,
            ],
            SINT_DXIL,
        ),
    ] {
        let (facts, shader_model_60) = format_facts(&device, dxgi);
        let typed_access = facts.Support1.contains(
            D3D12_FORMAT_SUPPORT1_TEXTURE2D | D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW,
        ) && facts
            .Support2
            .contains(D3D12_FORMAT_SUPPORT2_UAV_TYPED_LOAD | D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE);
        let mut operations = OPERATIONS;
        if signed {
            operations[1..3].fill(D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_SIGNED_MIN_OR_MAX);
        }
        let stages = [ShaderStage::Compute];
        let layout = atomic_layout(&device, format, TextureViewDimension::D2);
        let layout_query = device.storage_texture_binding_support(
            format,
            TextureViewDimension::D2,
            StorageAccess::Atomic,
            &stages,
        );
        assert_eq!(
            layout_query,
            layout.as_ref().map(|_| ()).map_err(Clone::clone)
        );
        assert_eq!(layout.is_ok(), reported.into_iter().any(|present| present));
        for ((feature, supported), operation) in features.into_iter().zip(reported).zip(operations)
        {
            let native = shader_model_60 && typed_access && facts.Support2.contains(operation);
            assert_eq!(supported, native, "{feature}");
            println!("{feature}: capability={supported}, native={native}");
            for (route, bytes) in shader_sources(signed, dxil) {
                let desc = shader_desc(route, bytes, &[feature]);
                assert_eq!(
                    !matches!(device.shader_route(&desc), ShaderRoute::Unsupported),
                    supported,
                    "{feature} {route:?}"
                );
                let mut fragment = desc;
                fragment.entries[0].stage = ShaderStage::Fragment;
                assert!(
                    matches!(device.shader_route(&fragment), ShaderRoute::Unsupported),
                    "{feature} {route:?}"
                );
            }
        }
        assert!(
            device
                .storage_texture_binding_support(
                    format,
                    TextureViewDimension::D2,
                    StorageAccess::Atomic,
                    &[ShaderStage::Fragment],
                )
                .is_err()
        );
        assert!(atomic_layout(&device, format, TextureViewDimension::Cube).is_err());
    }
    assert!(atomic_layout(&device, TextureFormat::R32Float, TextureViewDimension::D2).is_err());
}

fn format_facts(
    device: &Device<Dx12>,
    format: DXGI_FORMAT,
) -> (D3D12_FEATURE_DATA_FORMAT_SUPPORT, bool) {
    let domain = device.native_interop().unwrap();
    let mut facts = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
        Format: format,
        ..Default::default()
    };
    let mut model = D3D12_FEATURE_DATA_SHADER_MODEL {
        HighestShaderModel: D3D_SHADER_MODEL_6_0,
    };
    // SAFETY: the interop guard retains the device and the query structures are
    // fully initialized and exclusive to the matching synchronous queries.
    let shader_model_60 = unsafe {
        let guard = domain.acquire(NativeInteropRequest::Device).unwrap();
        let pointer = guard.raw_pointer();
        let native = ID3D12Device::from_raw_borrowed(&pointer).unwrap();
        native
            .CheckFeatureSupport(
                D3D12_FEATURE_FORMAT_SUPPORT,
                std::ptr::from_mut(&mut facts).cast(),
                std::mem::size_of_val(&facts) as u32,
            )
            .unwrap();
        native
            .CheckFeatureSupport(
                D3D12_FEATURE_SHADER_MODEL,
                std::ptr::from_mut(&mut model).cast(),
                std::mem::size_of_val(&model) as u32,
            )
            .is_ok()
            && model.HighestShaderModel.0 >= D3D_SHADER_MODEL_6_0.0
    };
    (facts, shader_model_60)
}
