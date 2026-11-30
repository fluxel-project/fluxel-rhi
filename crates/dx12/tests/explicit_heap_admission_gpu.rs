//! Native heap tiers, descriptor admission, and logical placement extents.
#![cfg(all(windows, feature = "hardware-tests"))]

use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::{Dx12, Dx12Instance};
use windows::{Win32::Graphics::Direct3D12::*, core::Interface};

#[path = "support/mod.rs"]
mod support;
use support::block;

const MIXED: u32 = 0;
const BUFFER: u32 = 3;
const NON_ATTACHMENT: u32 = 4;
const ATTACHMENT: u32 = 5;

#[test]
fn heap_query_matches_creation_and_native_resource_heap_tiers() {
    let instance = Dx12Instance::new().unwrap().instance().unwrap();
    let mut adapters = instance.enumerate().unwrap();
    if !adapters.iter().any(|adapter| {
        instance
            .adapter_properties(adapter.id)
            .is_ok_and(|properties| properties.is_software == Some(true))
    }) {
        adapters.extend(instance.request_adapter(AdapterPreference::Software).ok());
    }

    let mut tiers = [0; 2];
    for adapter in adapters {
        let device = match block(instance.open(DeviceRequest {
            adapter: adapter.id,
            required_features: vec![],
        })) {
            Ok(device) => device,
            Err(error) => {
                println!("{} unavailable: {error:?}", adapter.name);
                continue;
            }
        };
        let tier = native_heap_tier(&device);
        assert!(matches!(tier, 1 | 2), "{}: heap tier {tier}", adapter.name);
        tiers[(tier - 1) as usize] += 1;
        println!("{}: D3D12 Resource Heap Tier {tier}", adapter.name);
        verify_heap_classes(&device, tier);
        verify_heap_placements(&device, tier);
    }
    assert!(tiers.iter().sum::<i32>() > 0, "no usable DX12 adapters");
    for (index, adapters) in tiers.into_iter().enumerate() {
        if adapters == 0 {
            eprintln!("SKIP: Resource Heap Tier {} adapter unavailable", index + 1);
        }
    }
}

fn native_heap_tier(device: &Device<Dx12>) -> i32 {
    let domain = device.native_interop().unwrap();
    let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
    // SAFETY: the guard retains the device while the read-only query borrows
    // it, and the output's type and byte size match D3D12_FEATURE_D3D12_OPTIONS.
    unsafe {
        let guard = domain.acquire(NativeInteropRequest::Device).unwrap();
        let pointer = guard.raw_pointer();
        let native = ID3D12Device::from_raw_borrowed(&pointer).unwrap();
        native.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS,
            (&mut options as *mut D3D12_FEATURE_DATA_D3D12_OPTIONS).cast(),
            std::mem::size_of_val(&options) as u32,
        )
    }
    .unwrap();
    options.ResourceHeapTier.0
}

fn verify_heap_classes(device: &Device<Dx12>, tier: i32) {
    let memory = device.memory().unwrap();
    let check = |class, size, expected| {
        let descriptor = HeapDesc {
            native_memory_class: class,
            size,
        };
        assert_eq!(
            memory.heap_support(&descriptor),
            expected,
            "class {class}, size {size}: query"
        );
        assert_eq!(
            memory.heap(&descriptor).map(drop),
            expected,
            "class {class}, size {size}: creation"
        );
    };
    let size = u64::from(D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT) + 1;
    for class in 1..=ATTACHMENT {
        check(class, size, Ok(()));
        check(class, 0, Err(Error::InvalidRange));
        check(class, u64::MAX, Err(Error::InvalidRange));
    }
    let mixed = if tier == 2 {
        Ok(())
    } else {
        Err(Error::Unsupported(
            "DX12 mixed resource heap requires Resource Heap Tier 2",
        ))
    };
    check(MIXED, size, mixed);
    check(MIXED, 0, Err(Error::InvalidRange));
    check(MIXED, u64::MAX, Err(Error::InvalidRange));
    check(ATTACHMENT + 1, size, Err(Error::InvalidRange));
    check(u32::MAX, size, Err(Error::InvalidRange));
}

fn verify_heap_placements(device: &Device<Dx12>, tier: i32) {
    let memory = device.memory().unwrap();
    let buffer = BufferDesc {
        label: None,
        size: 64,
        usage: BufferUsage::COPY_SRC | BufferUsage::COPY_DST,
        memory: MemoryClass::Device,
    };
    let texture = |usage| TextureDesc {
        label: None,
        dimension: TextureDimension::D2,
        extent: [16, 16, 1],
        array_layers: 1,
        format: TextureFormat::Rgba8Unorm,
        mip_levels: 1,
        samples: 1,
        usage,
        view_formats: vec![],
    };
    let sampled = texture(TextureUsage::TEXTURE_BINDING);
    let attachment = texture(TextureUsage::RENDER_ATTACHMENT);
    let buffer_req = memory.buffer_requirements(&buffer).unwrap();
    let sampled_req = memory.texture_requirements(&sampled).unwrap();
    let attachment_req = memory.texture_requirements(&attachment).unwrap();
    for (req, class) in [
        (buffer_req, BUFFER),
        (sampled_req, NON_ATTACHMENT),
        (attachment_req, ATTACHMENT),
    ] {
        let mixed_bit = u64::from(tier == 2);
        assert_eq!(req.native_type_bits, (1 << class) | mixed_bit);
    }

    let offset = buffer_req.alignment;
    let end = offset + buffer_req.size;
    let make_heap = |size, native_memory_class| {
        let desc = HeapDesc {
            size,
            native_memory_class,
        };
        memory.heap_support(&desc).unwrap();
        memory.heap(&desc).unwrap()
    };
    let short = make_heap(end - 1, BUFFER);
    memory.place_buffer(&short, 0, &buffer).unwrap();
    assert_eq!(
        memory.place_buffer(&short, offset, &buffer).err(),
        Some(Error::InvalidRange)
    );
    let long = make_heap(end + 1, BUFFER);
    memory.place_buffer(&long, offset, &buffer).unwrap();
    assert_eq!(
        memory.place_buffer(&long, 1, &buffer).err(),
        Some(Error::InvalidRange)
    );
    assert_eq!(
        memory.place_texture(&long, 0, &sampled).err(),
        Some(Error::InvalidState)
    );
    println!(
        "buffer placement ending at {end}: heap size {} rejects, {} admits",
        end - 1,
        end + 1
    );

    if tier == 2 {
        let sampled_offset = buffer_req.size.next_multiple_of(sampled_req.alignment);
        let attachment_offset =
            (sampled_offset + sampled_req.size).next_multiple_of(attachment_req.alignment);
        let mixed = make_heap(attachment_offset + attachment_req.size, MIXED);
        let _buffer = memory.place_buffer(&mixed, 0, &buffer).unwrap();
        let _sampled = memory
            .place_texture(&mixed, sampled_offset, &sampled)
            .unwrap();
        let _attachment = memory
            .place_texture(&mixed, attachment_offset, &attachment)
            .unwrap();
        println!(
            "mixed heap places buffer, sampled texture and attachment at 0, {sampled_offset}, {attachment_offset}"
        );
    }
}
