//! Reserved texture admission against native tiled-resource tiers and limits.
#![cfg(all(windows, feature = "hardware-tests"))]

use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::{Dx12, Dx12Instance};
use windows::{Win32::Graphics::Direct3D12::*, core::Interface};

#[path = "support/mod.rs"]
mod support;
use support::block;

#[test]
fn reserved_texture_admission_matches_native_tiers_and_axis_limits() {
    let instance = Dx12Instance::new().unwrap().instance().unwrap();
    let mut adapters = instance.enumerate().unwrap();
    if !adapters.iter().any(|adapter| {
        instance
            .adapter_properties(adapter.id)
            .is_ok_and(|props| props.is_software == Some(true))
    }) {
        adapters.extend(instance.request_adapter(AdapterPreference::Software).ok());
    }
    let mut tiers = [0; 5];
    let mut checked_zero_shape_lower_tier = false;
    for adapter in adapters {
        let Ok(device) = block(instance.open(DeviceRequest {
            adapter: adapter.id,
            required_features: vec![],
        })) else {
            println!("{} could not be opened", adapter.name);
            continue;
        };
        let tier = native_tier(&device);
        assert!(
            (0..=4).contains(&tier),
            "{}: tiled tier {tier}",
            adapter.name
        );
        tiers[tier as usize] += 1;
        println!("{}: D3D12 Tiled Resources Tier {tier}", adapter.name);
        assert_eq!(device.capabilities().sparse_allocation_residency, tier != 0);
        let Some(sparse) = device.sparse() else {
            assert_eq!(tier, 0);
            continue;
        };
        assert_ne!(tier, 0);
        verify_volume(&device, &sparse, tier);
        checked_zero_shape_lower_tier |= verify_array(&sparse, tier);
    }
    assert!(
        tiers[1..].iter().sum::<i32>() > 0,
        "no usable sparse DX12 device"
    );
    if tiers[0] == 0 {
        eprintln!("SKIP: Tiled Resources Tier 0 adapter unavailable for sparse residency gating");
    }
    if tiers[1] + tiers[2] == 0 {
        eprintln!("SKIP: Tiled Resources Tier 1/2 adapter unavailable for 3D refusal");
    }
    if !checked_zero_shape_lower_tier {
        eprintln!("SKIP: sub-Tier-4 zero-standard-shape array probe unavailable");
    }
}

fn native_tier(device: &Device<Dx12>) -> i32 {
    let interop = device.native_interop().unwrap();
    let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
    // SAFETY: the guard retains the device while the read-only query borrows
    // it, and the output type and byte size match the native feature selector.
    unsafe {
        let guard = interop.acquire(NativeInteropRequest::Device).unwrap();
        let pointer = guard.raw_pointer();
        ID3D12Device::from_raw_borrowed(&pointer)
            .unwrap()
            .CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS,
                (&mut options as *mut D3D12_FEATURE_DATA_D3D12_OPTIONS).cast(),
                std::mem::size_of_val(&options) as u32,
            )
    }
    .unwrap();
    options.TiledResourcesTier.0
}

fn texture_desc(dimension: TextureDimension, extent: [u32; 3], array_layers: u32) -> TextureDesc {
    TextureDesc {
        label: None,
        dimension,
        extent,
        array_layers,
        format: TextureFormat::Rgba8Unorm,
        mip_levels: 1,
        samples: 1,
        usage: TextureUsage::COPY_SRC | TextureUsage::COPY_DST,
        view_formats: vec![],
    }
}

fn verify_volume(device: &Device<Dx12>, sparse: &SparseDomain<'_, Dx12>, tier: i32) {
    let desc = texture_desc(TextureDimension::D3, [64, 64, 16], 1);
    if tier < 3 {
        assert_eq!(
            sparse.texture(&desc).err(),
            Some(Error::Unsupported(
                "DX12 sparse 3D textures require Tiled Resources Tier 3"
            ))
        );
        println!("3D reserved texture refused on Tier {tier}");
        return;
    }
    let volume = sparse.texture(&desc).unwrap();
    assert_eq!(sparse.tiling(&volume).unwrap().tile_bytes, 64 * 1024);
    let max = device.capabilities().limits.max_texture_dimension_3d;
    assert_ne!(max, 0);
    for axis in 0..3 {
        let mut boundary = desc.clone();
        boundary.extent[axis] = max;
        sparse
            .texture(&boundary)
            .unwrap_or_else(|error| panic!("3D axis {axis} at published limit: {error:?}"));
        boundary.extent[axis] += 1;
        assert_eq!(
            sparse.texture(&boundary).err(),
            Some(Error::Unsupported("DX12 sparse texture descriptor")),
            "oversized 3D axis {axis}"
        );
    }
    println!("3D max extent {max}: exact limit admitted and one-past-limit refused on all axes");
}

fn verify_array(sparse: &SparseDomain<'_, Dx12>, tier: i32) -> bool {
    let standard = texture_desc(TextureDimension::D2, [512, 512, 1], 2);
    let array = sparse.texture(&standard).unwrap();
    let tiling = sparse.tiling(&array).unwrap();
    assert_eq!(tiling.standard_mip_grids, [tiling.tile_grid]);
    assert!(tiling.tile_grid.into_iter().all(|axis| axis > 0));
    assert_eq!(tiling.packed_tail, None);
    println!("two-layer standard array grid {:?}", tiling.tile_grid);

    if tier >= 4 {
        return false;
    }
    let single = texture_desc(TextureDimension::D2, [4, 4, 1], 1);
    let small = sparse.texture(&single).unwrap();
    let rgba_zero = verify_sub_tile_array(sparse, small, single.clone(), tier);
    let bc = TextureDesc {
        format: TextureFormat::Bc1RgbaUnorm,
        ..single
    };
    let bc_zero = match sparse.texture(&bc) {
        Ok(small) => verify_sub_tile_array(sparse, small, bc, tier),
        Err(Error::Unsupported(reason)) => {
            println!("Tier {tier} BC1 probe unavailable: {reason}");
            false
        }
        Err(error) => panic!("Tier {tier} BC1 probe failed: {error:?}"),
    };
    rgba_zero || bc_zero
}

fn verify_sub_tile_array(
    sparse: &SparseDomain<'_, Dx12>,
    small: Texture<Dx12>,
    single: TextureDesc,
    tier: i32,
) -> bool {
    let tiling = sparse.tiling(&small).unwrap();
    let zero_shape = tiling.tile_extent[0] == 0 || tiling.tile_extent[1] == 0;
    if zero_shape {
        assert!(tiling.standard_mip_grids.is_empty());
    }
    let error = if zero_shape {
        "DX12 sparse array packed mip layout"
    } else {
        "DX12 sparse array mip smaller than tile"
    };
    let packed_array = TextureDesc {
        array_layers: 2,
        ..single
    };
    assert_eq!(
        sparse.texture(&packed_array).err(),
        Some(Error::Unsupported(error))
    );
    println!(
        "Tier {tier} {:?} single-slice probe shape {:?}, {} standard mips: refused array with {error}",
        packed_array.format,
        tiling.tile_extent,
        tiling.standard_mip_grids.len()
    );
    zero_shape
}
