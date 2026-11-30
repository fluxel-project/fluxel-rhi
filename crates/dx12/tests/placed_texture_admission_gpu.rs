//! DX12 placed-texture requirements, placement admission, and copy witness.
#![cfg(all(windows, feature = "hardware-tests"))]

use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::{Dx12, Dx12Instance};
use std::sync::Arc;

#[path = "support/mod.rs"]
mod support;
use support::block;

fn submit(device: &Device<Dx12>, lane: LaneId, work: RecordedWork<Dx12>) -> CompletionPoint<Dx12> {
    let plan = unsafe {
        SubmissionPlan::from_compiled(
            PlanId {
                device: device.id(),
                ordinal: 73_041,
            },
            Arc::from([StepDesc {
                lane,
                kind: StepKind::Commands,
                waits: vec![],
            }]),
        )
    };
    let step = plan.step(0);
    match unsafe {
        device.queue().submit(SubmitPacket {
            plan,
            steps: vec![BoundStep {
                step,
                payload: StepPayload::Commands(vec![work]),
            }],
            completion: CompletionRequest::End,
        })
    } {
        SubmitOutcome::Accepted(receipt) => receipt.checkpoints.into_iter().next().unwrap().point,
        _ => panic!("placed texture submission was not accepted"),
    }
}

fn texture(
    dimension: TextureDimension,
    extent: [u32; 3],
    layers: u32,
    format: TextureFormat,
    usage: TextureUsage,
) -> TextureDesc {
    TextureDesc {
        label: None,
        dimension,
        extent,
        array_layers: layers,
        format,
        mip_levels: 1,
        samples: 1,
        usage,
        view_formats: vec![],
    }
}

fn placed(
    memory: &MemoryDomain<'_, Dx12>,
    desc: &TextureDesc,
) -> (MemoryHeap<Dx12>, Texture<Dx12>) {
    let requirements = memory.texture_requirements(desc).unwrap();
    assert!(requirements.size > 0);
    assert!(requirements.alignment > 0);
    assert_ne!(requirements.native_type_bits, 0);
    assert!(!requirements.dedicated_only);
    let narrow_classes = requirements.native_type_bits & ((1 << 4) | (1 << 5));
    assert_eq!(narrow_classes.count_ones(), 1);
    let descriptor = HeapDesc {
        size: requirements.size,
        native_memory_class: narrow_classes.trailing_zeros(),
    };
    memory.heap_support(&descriptor).unwrap();
    let heap = memory.heap(&descriptor).unwrap();
    let texture = memory.place_texture(&heap, 0, desc).unwrap();
    (heap, texture)
}

#[test]
fn placed_texture_requirements_admit_dimensions_and_heap_classes() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let memory = device.memory().expect("DX12 placed-memory capability");
    let copy = TextureUsage::COPY_SRC | TextureUsage::COPY_DST;
    let cases = [
        texture(
            TextureDimension::D2,
            [4, 4, 1],
            1,
            TextureFormat::Rgba8Unorm,
            TextureUsage::TEXTURE_BINDING,
        ),
        texture(
            TextureDimension::D1,
            [8, 1, 1],
            1,
            TextureFormat::Rgba8Unorm,
            copy,
        ),
        texture(
            TextureDimension::D2,
            [4, 4, 1],
            1,
            TextureFormat::Rgba8Unorm,
            copy,
        ),
        texture(
            TextureDimension::D2,
            [4, 4, 1],
            2,
            TextureFormat::Rgba8Unorm,
            copy,
        ),
        texture(
            TextureDimension::D3,
            [4, 4, 2],
            1,
            TextureFormat::Rgba8Unorm,
            copy,
        ),
        texture(
            TextureDimension::D2,
            [4, 4, 1],
            1,
            TextureFormat::Rgba8Unorm,
            copy | TextureUsage::RENDER_ATTACHMENT,
        ),
        texture(
            TextureDimension::D2,
            [4, 4, 1],
            1,
            TextureFormat::Depth32Float,
            TextureUsage::RENDER_ATTACHMENT,
        ),
    ];
    for (index, desc) in cases.iter().enumerate() {
        let (heap, placed_texture) = placed(&memory, desc);
        println!(
            "placed texture shape {index}: {:?} {:?}, layers {}",
            desc.dimension, desc.extent, desc.array_layers
        );
        drop(placed_texture);
        drop(heap);
    }

    let multisampled = TextureDesc {
        samples: 4,
        ..cases[5].clone()
    };
    if matches!(device.texture_support(&multisampled), Support::Supported(_)) {
        let req = memory.texture_requirements(&multisampled).unwrap();
        assert_eq!(req.alignment, 4 * 1024 * 1024);
        assert_ne!(req.native_type_bits & (1 << 5), 0);
        placed(&memory, &multisampled);
        println!(
            "4x placed color attachment: alignment {} bytes",
            req.alignment
        );
    }

    let ordinary = texture(
        TextureDimension::D2,
        [4, 4, 1],
        1,
        TextureFormat::Rgba8Unorm,
        copy,
    );
    let (heap, _) = placed(&memory, &ordinary);
    let transient = texture(
        TextureDimension::D2,
        [4, 4, 1],
        1,
        TextureFormat::Rgba8Unorm,
        TextureUsage::RENDER_ATTACHMENT | TextureUsage::TRANSIENT_ATTACHMENT,
    );
    assert!(matches!(
        memory.texture_requirements(&transient),
        Err(Error::InvalidState)
    ));
    assert!(matches!(
        memory.place_texture(&heap, 0, &transient),
        Err(Error::InvalidState)
    ));
}

#[test]
fn placed_texture_copy_write_readback() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let memory = device.memory().expect("DX12 placed-memory capability");
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let desc = texture(
        TextureDimension::D2,
        [4, 4, 1],
        1,
        TextureFormat::Rgba8Unorm,
        TextureUsage::COPY_SRC | TextureUsage::COPY_DST,
    );
    let (_heap, placed_texture) = placed(&memory, &desc);
    let output = device
        .create_buffer(&BufferDesc {
            label: None,
            size: 1024,
            usage: BufferUsage::COPY_DST | BufferUsage::MAP_READ,
            memory: MemoryClass::Readback,
        })
        .unwrap();
    let mut pixels = vec![0u8; 1024];
    for row in 0..4 {
        for column in 0..4 {
            let offset = row * 256 + column * 4;
            pixels[offset..offset + 4].copy_from_slice(&[column as u8, row as u8, 91, 255]);
        }
    }
    let mut encoder = device.encoder(lane).unwrap();
    encoder
        .write_texture(
            TextureRegion {
                texture: &placed_texture,
                mip: 0,
                origin: [0, 0, 0],
                extent: [4, 4, 1],
                aspect: TextureAspects::COLOR,
            },
            TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: 256,
                rows_per_image: 4,
            },
            &pixels,
        )
        .unwrap();
    encoder
        .transition_resources(&[ResourceTransition::Texture(TextureBarrier {
            target: Subresources {
                texture: &placed_texture,
                aspects: TextureAspects::COLOR,
                mips: 0..1,
                layers: 0..1,
            },
            usage: StateTransition {
                from: TextureUses {
                    stages: StageMask::COPY,
                    accesses: AccessMask::COPY_WRITE,
                },
                to: TextureUses {
                    stages: StageMask::COPY,
                    accesses: AccessMask::COPY_READ,
                },
            },
            layout: Some((ImageLayout::CopyDst, ImageLayout::CopySrc)),
            ownership: None,
        })])
        .unwrap();
    encoder
        .texture_to_buffer(
            TextureRegion {
                texture: &placed_texture,
                mip: 0,
                origin: [0, 0, 0],
                extent: [4, 4, 1],
                aspect: TextureAspects::COLOR,
            },
            &output,
            TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: 256,
                rows_per_image: 4,
            },
        )
        .unwrap();
    let ticket = encoder.readback_buffer(&output, 0..1024).unwrap();
    let point = submit(&device, lane, encoder.finish().unwrap());
    block(device.wait_completion(&point)).unwrap();
    // SAFETY: completion covers the placed texture copy and readback transfer.
    let bytes = unsafe { block(device.read_after(ticket, &point)).unwrap().bytes };
    for row in 0..4 {
        for column in 0..4 {
            let offset = row * 256 + column * 4;
            assert_eq!(
                &bytes[offset..offset + 4],
                &[column as u8, row as u8, 91, 255]
            );
        }
    }
}
