//! Native tier and lane admission for programmable sample positions.

use windows::{
    Win32::Graphics::{Direct3D12::*, Dxgi::Common::*},
    core::Interface,
};

use super::*;

#[test]
fn programmable_sample_position_tier_matches_native_adapters() {
    let source = Dx12Instance::new().unwrap();
    let instance = source.instance().unwrap();
    let mut adapters = instance.enumerate().unwrap();
    match instance.request_adapter(AdapterPreference::Software) {
        Ok(adapter) if !adapters.iter().any(|known| known.id == adapter.id) => {
            adapters.push(adapter);
        }
        Ok(_) | Err(_) => {}
    }
    assert!(!adapters.is_empty(), "DX12 fixture requires an adapter");

    let mut unsupported = 0;
    let mut tier1 = 0;
    let mut tier2 = 0;
    for adapter in adapters {
        let name = adapter.name;
        let device = block(instance.open(DeviceRequest {
            adapter: adapter.id,
            required_features: vec![],
        }))
        .unwrap();
        let public = device.capabilities().programmable_sample_positions;
        assert_eq!(
            public,
            native_tier(&device),
            "adapter={name}: public sample-position capability disagrees with OPTIONS2"
        );
        eprintln!("adapter={name}, programmable_sample_positions={public:?}");
        let Some(domain) = device.programmable_sample_positions() else {
            unsupported += 1;
            assert!(device.programmable_sample_positions().is_none());
            continue;
        };
        assert_graphics_list1_and_patterns(&device, domain.tier());
        match domain.tier() {
            SamplePositionTier::Tier1 => tier1 += 1,
            SamplePositionTier::Tier2 => tier2 += 1,
        }
    }
    eprintln!("sample-position adapters: unsupported={unsupported}, tier1={tier1}, tier2={tier2}");
}

fn assert_graphics_list1_and_patterns(device: &Device<Dx12>, tier: SamplePositionTier) {
    let positions = device.programmable_sample_positions().unwrap();
    let graphics = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let mut encoder = device.encoder(graphics).unwrap();
    // SAFETY: the encoder guard retains the list for the synchronous interface query.
    unsafe {
        let guard = encoder.native_interop().unwrap();
        let raw = guard.raw_pointer();
        let list = ID3D12GraphicsCommandList::from_raw_borrowed(&raw).unwrap();
        assert!(list.cast::<ID3D12GraphicsCommandList1>().is_ok());
    }

    let single = [[-4, -4], [1, -4], [3, 2], [6, 5]].map(|[x, y]| SamplePosition { x, y });
    positions
        .set(
            &mut encoder,
            Some(SamplePositionPattern {
                samples_per_pixel: 4,
                pixel_count: 1,
                positions: &single,
            }),
        )
        .unwrap();
    let grid = std::array::from_fn::<_, 16, _>(|i| single[i % single.len()]);
    let grid = SamplePositionPattern {
        samples_per_pixel: 4,
        pixel_count: 4,
        positions: &grid,
    };
    match tier {
        SamplePositionTier::Tier1 => assert!(matches!(
            positions.set(&mut encoder, Some(grid)),
            Err(Error::Unsupported("programmable sample position pattern"))
        )),
        SamplePositionTier::Tier2 => positions.set(&mut encoder, Some(grid)).unwrap(),
    }
    positions.set(&mut encoder, None).unwrap();
    drop(encoder.finish().unwrap());

    if let Some(compute) = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Compute)
    {
        let mut encoder = device.encoder(compute.id).unwrap();
        assert_eq!(
            positions.set(
                &mut encoder,
                Some(SamplePositionPattern {
                    samples_per_pixel: 4,
                    pixel_count: 1,
                    positions: &single,
                }),
            ),
            Err(Error::WrongLane),
        );
        drop(encoder.finish().unwrap());
    }
}

fn native_tier(device: &Device<Dx12>) -> Option<SamplePositionTier> {
    let interop = device.native_interop().unwrap();
    // SAFETY: the native guard retains this device through the synchronous query.
    unsafe {
        let guard = interop.acquire(NativeInteropRequest::Device).unwrap();
        let raw = guard.raw_pointer();
        let native = ID3D12Device::from_raw_borrowed(&raw).unwrap();
        let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS2::default();
        native
            .CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS2,
                std::ptr::from_mut(&mut options).cast(),
                std::mem::size_of_val(&options) as u32,
            )
            .ok()?;
        match options.ProgrammableSamplePositionsTier {
            D3D12_PROGRAMMABLE_SAMPLE_POSITIONS_TIER_1 => Some(SamplePositionTier::Tier1),
            D3D12_PROGRAMMABLE_SAMPLE_POSITIONS_TIER_2 => Some(SamplePositionTier::Tier2),
            _ => None,
        }
    }
}

pub(super) fn native_depth_plane_resolve(device: &Device<Dx12>, format: TextureFormat) -> bool {
    let (plane, dsv) = match format {
        TextureFormat::Depth24PlusStencil8 => (
            DXGI_FORMAT_R24_UNORM_X8_TYPELESS,
            DXGI_FORMAT_D24_UNORM_S8_UINT,
        ),
        TextureFormat::Depth32FloatStencil8 => (
            DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS,
            DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
        ),
        _ => unreachable!(),
    };
    let domain = device.native_interop().unwrap();
    // SAFETY: the guard retains the device through the synchronous feature queries.
    unsafe {
        let guard = domain.acquire(NativeInteropRequest::Device).unwrap();
        let raw = guard.raw_pointer();
        let native = ID3D12Device::from_raw_borrowed(&raw).unwrap();
        let can_resolve = |format| {
            let mut facts = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
                Format: format,
                ..Default::default()
            };
            native
                .CheckFeatureSupport(
                    D3D12_FEATURE_FORMAT_SUPPORT,
                    std::ptr::from_mut(&mut facts).cast(),
                    std::mem::size_of_val(&facts) as u32,
                )
                .unwrap();
            facts
                .Support1
                .contains(D3D12_FORMAT_SUPPORT1_MULTISAMPLE_RESOLVE)
        };
        let plane_support = can_resolve(plane);
        println!(
            "{format:?}: native MULTISAMPLE_RESOLVE plane={plane_support}, DSV={}",
            can_resolve(dsv)
        );
        plane_support
    }
}
