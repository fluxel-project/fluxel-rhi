//! Texture descriptor and format validation tests.
use super::*;

#[cfg(feature = "hardware-tests")]
#[path = "texture/native_mip.rs"]
mod native_mip;

#[test]
fn combined_depth_plane_formats_do_not_use_scalar_color_formats() {
    use api::{TextureAspects as A, TextureFormat as F};

    for (format, allocation, depth, stencil) in [
        (
            F::Depth24PlusStencil8,
            DXGI_FORMAT_R24G8_TYPELESS,
            DXGI_FORMAT_R24_UNORM_X8_TYPELESS,
            DXGI_FORMAT_X24_TYPELESS_G8_UINT,
        ),
        (
            F::Depth32FloatStencil8,
            DXGI_FORMAT_R32G8X24_TYPELESS,
            DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS,
            DXGI_FORMAT_X32_TYPELESS_G8X24_UINT,
        ),
    ] {
        let desc = api::TextureDesc {
            label: None,
            dimension: api::TextureDimension::D2,
            extent: [4, 4, 1],
            array_layers: 1,
            format,
            mip_levels: 1,
            samples: 1,
            usage: api::TextureUsage::TEXTURE_BINDING | api::TextureUsage::RENDER_ATTACHMENT,
            view_formats: vec![],
        };
        assert_eq!(allocation_format(&desc), Ok(allocation));
        assert_eq!(sampled_srv_format(format, A::DEPTH), depth);
        assert_eq!(sampled_srv_format(format, A::STENCIL), stencil);
    }
}

#[test]
fn typed_uav_load_and_store_require_their_own_format_bits() {
    use api::StorageAccess::{Atomic, Read, ReadWrite, Write};

    let mut facts = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
        Support1: D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW,
        Support2: D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE,
        ..Default::default()
    };
    assert!(typed_storage_access(&facts, None));
    assert!(typed_storage_access(&facts, Some(Write)));
    for access in [Read, ReadWrite, Atomic] {
        assert!(!typed_storage_access(&facts, Some(access)));
    }
    facts.Support2 = D3D12_FORMAT_SUPPORT2_UAV_TYPED_LOAD;
    assert!(typed_storage_access(&facts, Some(Read)));
    assert!(!typed_storage_access(&facts, Some(Write)));
    facts.Support2 |= D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE;
    assert!(typed_storage_access(&facts, Some(ReadWrite)));
    assert!(typed_storage_access(&facts, Some(Atomic)));
    facts.Support1 = D3D12_FORMAT_SUPPORT1_NONE;
    assert!(!typed_storage_access(&facts, None));
}

#[test]
fn r32_atomic_features_map_to_their_native_operation_bits() {
    use super::super::shader_atomics::{r32_texture_requirement, r32_texture_wgsl_supported};
    use api::{TextureFormat as F, *};

    let cases = [
        (
            SHADER_FEATURE_TEXTURE_ATOMIC_R32UINT_ADD,
            F::R32Uint,
            D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_ADD,
            true,
        ),
        (
            SHADER_FEATURE_TEXTURE_ATOMIC_R32SINT_ADD,
            F::R32Sint,
            D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_ADD,
            true,
        ),
        (
            SHADER_FEATURE_TEXTURE_ATOMIC_R32UINT_MIN,
            F::R32Uint,
            D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_UNSIGNED_MIN_OR_MAX,
            true,
        ),
        (
            SHADER_FEATURE_TEXTURE_ATOMIC_R32UINT_MAX,
            F::R32Uint,
            D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_UNSIGNED_MIN_OR_MAX,
            true,
        ),
        (
            SHADER_FEATURE_TEXTURE_ATOMIC_R32SINT_MIN,
            F::R32Sint,
            D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_SIGNED_MIN_OR_MAX,
            true,
        ),
        (
            SHADER_FEATURE_TEXTURE_ATOMIC_R32SINT_MAX,
            F::R32Sint,
            D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_SIGNED_MIN_OR_MAX,
            true,
        ),
        (
            SHADER_FEATURE_TEXTURE_ATOMIC_R32UINT_AND,
            F::R32Uint,
            D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_BITWISE_OPS,
            true,
        ),
        (
            SHADER_FEATURE_TEXTURE_ATOMIC_R32UINT_OR,
            F::R32Uint,
            D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_BITWISE_OPS,
            true,
        ),
        (
            SHADER_FEATURE_TEXTURE_ATOMIC_R32UINT_XOR,
            F::R32Uint,
            D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_BITWISE_OPS,
            true,
        ),
        (
            SHADER_FEATURE_TEXTURE_ATOMIC_R32SINT_AND,
            F::R32Sint,
            D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_BITWISE_OPS,
            false,
        ),
        (
            SHADER_FEATURE_TEXTURE_ATOMIC_R32SINT_OR,
            F::R32Sint,
            D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_BITWISE_OPS,
            false,
        ),
        (
            SHADER_FEATURE_TEXTURE_ATOMIC_R32SINT_XOR,
            F::R32Sint,
            D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_BITWISE_OPS,
            false,
        ),
        (
            SHADER_FEATURE_TEXTURE_ATOMIC_R32UINT_EXCHANGE,
            F::R32Uint,
            D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_EXCHANGE,
            false,
        ),
        (
            SHADER_FEATURE_TEXTURE_ATOMIC_R32SINT_EXCHANGE,
            F::R32Sint,
            D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_EXCHANGE,
            false,
        ),
        (
            SHADER_FEATURE_TEXTURE_ATOMIC_R32UINT_COMPARE_EXCHANGE,
            F::R32Uint,
            D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_COMPARE_STORE_OR_COMPARE_EXCHANGE,
            false,
        ),
        (
            SHADER_FEATURE_TEXTURE_ATOMIC_R32SINT_COMPARE_EXCHANGE,
            F::R32Sint,
            D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_COMPARE_STORE_OR_COMPARE_EXCHANGE,
            false,
        ),
    ];

    for (feature, format, operation, wgsl) in cases {
        assert_eq!(r32_texture_requirement(feature), Some((format, operation)));
        assert_eq!(
            r32_texture_wgsl_supported(format, operation),
            wgsl,
            "{feature}"
        );
        let mut facts = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
            Support1: D3D12_FORMAT_SUPPORT1_TEXTURE2D
                | D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW,
            Support2: operation | D3D12_FORMAT_SUPPORT2_UAV_TYPED_LOAD,
            ..Default::default()
        };
        let write = D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE;
        let atomic = Some(api::StorageAccess::Atomic);
        assert!(
            !typed_storage_access(&facts, atomic),
            "{feature} missing store"
        );
        facts.Support2 = operation | write;
        assert!(
            !typed_storage_access(&facts, atomic),
            "{feature} missing load"
        );
        facts.Support2 |= D3D12_FORMAT_SUPPORT2_UAV_TYPED_LOAD;
        assert!(typed_storage_access(&facts, atomic), "{feature}");
    }
    assert_eq!(r32_texture_requirement("unknown"), None);
}

#[test]
fn float_filterability_requires_single_sample_load_and_filter_support() {
    let load = D3D12_FORMAT_SUPPORT1_SHADER_LOAD;
    let filter = D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE;
    let both = load | filter;
    for format in [
        api::TextureFormat::R32Float,
        api::TextureFormat::Rg32Float,
        api::TextureFormat::Rgba32Float,
    ] {
        assert!(!filterable_color(format, 1, load));
        assert!(!filterable_color(format, 1, filter));
        assert!(filterable_color(format, 1, both));
        assert!(!filterable_color(format, 4, both));
    }
    assert!(!filterable_color(api::TextureFormat::Rgba8Uint, 1, both));
    assert!(!filterable_color(api::TextureFormat::Depth32Float, 1, both));
    assert_eq!(sample_load_requirement(1), load);
    assert_eq!(
        sample_load_requirement(4),
        D3D12_FORMAT_SUPPORT1_MULTISAMPLE_LOAD
    );
}

#[test]
fn bc_subsets_reject_non_dxgi_and_invalid_layouts() {
    let mut desc = api::TextureDesc {
        label: None,
        dimension: api::TextureDimension::D2,
        extent: [8, 8, 1],
        array_layers: 1,
        format: api::TextureFormat::Bc1RgbaUnorm,
        mip_levels: 1,
        samples: 1,
        usage: api::TextureUsage::TEXTURE_BINDING | api::TextureUsage::COPY_DST,
        view_formats: vec![],
    };
    assert!(valid(&desc).is_ok());
    desc.extent[0] = 7;
    assert!(valid(&desc).is_ok()); // Device feature query decides nonaligned top levels.
    desc.extent[0] = 8;
    desc.mip_levels = 2;
    assert!(valid(&desc).is_ok());
    desc.mip_levels = 1;
    desc.format = api::TextureFormat::Etc2Rgb8Unorm;
    assert!(valid(&desc).is_err());
    desc.format = api::TextureFormat::Astc {
        block: [4, 4],
        srgb: false,
        hdr: false,
    };
    assert!(valid(&desc).is_err());
}

#[test]
fn dsv_array_range_preserves_the_selected_layers() {
    let view = api::TextureViewDesc {
        format: api::TextureFormat::Depth32Float,
        dimension: api::TextureViewDimension::D2Array,
        aspects: api::TextureAspects::DEPTH,
        mips: 0..1,
        layers: 3..5,
    };
    assert_eq!(dsv_layers(&view), Ok(DsvLayers { start: 3, count: 2 }));
}

#[test]
fn dsv_array_range_rejects_an_empty_range() {
    let view = api::TextureViewDesc {
        format: api::TextureFormat::Depth32Float,
        dimension: api::TextureViewDimension::D2Array,
        aspects: api::TextureAspects::DEPTH,
        mips: 0..1,
        layers: 2..2,
    };
    assert!(matches!(dsv_layers(&view), Err(Error::InvalidRange)));
}

#[test]
fn array_depth_view_lowers_its_selected_layers() {
    let view = api::TextureViewDesc {
        format: api::TextureFormat::Depth32Float,
        dimension: api::TextureViewDimension::D2Array,
        aspects: api::TextureAspects::DEPTH,
        mips: 0..1,
        layers: 3..5,
    };
    let desc = depth_dsv_desc(&view, 1, true).unwrap();
    assert_eq!(desc.ViewDimension, D3D12_DSV_DIMENSION_TEXTURE2DARRAY);
    // SAFETY: `depth_dsv_desc` initialized the union's Texture2DArray arm
    // for the asserted view dimension immediately above.
    let array = unsafe { desc.Anonymous.Texture2DArray };
    assert_eq!(array.FirstArraySlice, 3);
    assert_eq!(array.ArraySize, 2);

    let ms_desc = depth_dsv_desc(&view, 4, true).unwrap();
    assert_eq!(ms_desc.ViewDimension, D3D12_DSV_DIMENSION_TEXTURE2DMSARRAY);
    // SAFETY: the asserted dimension selects the initialized union arm.
    let ms_array = unsafe { ms_desc.Anonymous.Texture2DMSArray };
    assert_eq!(ms_array.FirstArraySlice, 3);
    assert_eq!(ms_array.ArraySize, 2);
}

#[test]
fn depth_view_selects_nonzero_mip() {
    let view = api::TextureViewDesc {
        format: api::TextureFormat::Depth32Float,
        dimension: api::TextureViewDimension::D2Array,
        aspects: api::TextureAspects::DEPTH,
        mips: 2..3,
        layers: 1..2,
    };
    let desc = depth_dsv_desc(&view, 1, true).unwrap();
    // SAFETY: the D2Array view selects the initialized Texture2DArray arm.
    assert_eq!(unsafe { desc.Anonymous.Texture2DArray }.MipSlice, 2);
    assert!(depth_dsv_desc(&view, 4, true).is_err());
}
