//! Native attachment initialization after a copy-free compute ownership handoff.
#![cfg(all(windows, feature = "hardware-tests"))]

use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::Dx12Instance;
use std::sync::Arc;
#[path = "support/mod.rs"]
mod support;
use support::block;

#[test]
fn placed_color_first_blit_after_compute_handoff() {
    let d = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let lane = |class| {
        d.lanes()
            .iter()
            .find(|lane| lane.class == class)
            .unwrap()
            .id
    };
    let direct = lane(LaneClass::Graphics);
    let compute = lane(LaneClass::Compute);
    let memory = d.memory().unwrap();
    let mut desc = TextureDesc {
        label: None,
        dimension: TextureDimension::D2,
        extent: [4, 4, 1],
        array_layers: 1,
        format: TextureFormat::Rgba8Unorm,
        mip_levels: 1,
        samples: 1,
        usage: TextureUsage::COPY_SRC | TextureUsage::COPY_DST,
        view_formats: vec![],
    };
    let src = d.create_texture(&desc).unwrap();
    desc.usage |= TextureUsage::RENDER_ATTACHMENT;
    let requirements = memory.texture_requirements(&desc).unwrap();
    let heap = memory
        .heap(&HeapDesc {
            size: requirements.size,
            native_memory_class: requirements.native_type_bits.trailing_zeros(),
        })
        .unwrap();
    let dst = memory.place_texture(&heap, 0, &desc).unwrap();
    drop(heap);
    let readback = d
        .create_buffer(&BufferDesc {
            label: None,
            size: 1024,
            usage: BufferUsage::COPY_DST | BufferUsage::MAP_READ,
            memory: MemoryClass::Readback,
        })
        .unwrap();

    let scope = |stages, accesses| TextureUses { stages, accesses };
    let empty = scope(StageMask::EMPTY, AccessMask::EMPTY);
    let copy_read = scope(StageMask::COPY, AccessMask::COPY_READ);
    let copy_write = scope(StageMask::COPY, AccessMask::COPY_WRITE);
    let barrier = |texture, layouts, from, to, ownership| {
        ResourceTransition::Texture(TextureBarrier {
            target: Subresources {
                texture,
                aspects: TextureAspects::COLOR,
                mips: 0..1,
                layers: 0..1,
            },
            usage: StateTransition { from, to },
            layout: Some(layouts),
            ownership,
        })
    };
    let transfer = |ownership| {
        barrier(
            &dst,
            (ImageLayout::CopyDst, ImageLayout::Common),
            copy_write,
            empty,
            Some(ownership),
        )
    };
    let mut producer = d.encoder(compute).unwrap();
    producer
        .transition_resources(&[
            barrier(
                &dst,
                (ImageLayout::Undefined, ImageLayout::CopyDst),
                empty,
                copy_write,
                None,
            ),
            transfer(OwnershipTransfer::Release {
                from: compute,
                to: direct,
            }),
        ])
        .unwrap();

    let region = |texture| TextureRegion {
        texture,
        mip: 0,
        origin: [0, 0, 0],
        extent: [4, 4, 1],
        aspect: TextureAspects::COLOR,
    };
    let mut pixels = [0u8; 64];
    for (index, pixel) in pixels.chunks_exact_mut(4).enumerate() {
        pixel.copy_from_slice(&[index as u8 * 11, 67, 233 - index as u8, 255]);
    }
    let mut consumer = d.encoder(direct).unwrap();
    consumer
        .write_texture(
            region(&src),
            TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: 16,
                rows_per_image: 4,
            },
            &pixels,
        )
        .unwrap();
    consumer
        .transition_resources(&[
            transfer(OwnershipTransfer::Acquire {
                from: compute,
                to: direct,
            }),
            // The producer recorded only barriers. The caller activates the
            // placed target here and explicitly initializes its first use.
            ResourceTransition::Aliasing {
                before: None,
                after: Some(AliasedResource::Texture(&dst)),
            },
            barrier(
                &dst,
                (ImageLayout::Undefined, ImageLayout::CopyDst),
                empty,
                copy_write,
                None,
            ),
            barrier(
                &src,
                (ImageLayout::Common, ImageLayout::CopySrc),
                empty,
                copy_read,
                None,
            ),
        ])
        .unwrap();
    consumer
        .blit(region(&src), region(&dst), FilterMode::Nearest)
        .unwrap();
    consumer
        .transition_resources(&[barrier(
            &dst,
            (ImageLayout::CopyDst, ImageLayout::CopySrc),
            copy_write,
            copy_read,
            None,
        )])
        .unwrap();
    consumer
        .texture_to_buffer(
            region(&dst),
            &readback,
            TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: 256,
                rows_per_image: 4,
            },
        )
        .unwrap();
    let ticket = consumer.readback_buffer(&readback, 0..1024).unwrap();

    let id = PlanId {
        device: d.id(),
        ordinal: 98_914,
    };
    // SAFETY: the matched transfer is ordered by the Graphics step's GPU wait.
    let plan = unsafe {
        SubmissionPlan::from_compiled(
            id,
            Arc::from([
                StepDesc {
                    lane: compute,
                    kind: StepKind::Commands,
                    waits: vec![],
                },
                StepDesc {
                    lane: direct,
                    kind: StepKind::Commands,
                    waits: vec![StepWait {
                        previous: StepId { plan: id, index: 0 },
                        destination: AccessScope {
                            stages: StageMask::COPY,
                            accesses: AccessMask::COPY_WRITE,
                        },
                    }],
                },
            ]),
        )
    };
    let steps = [
        (plan.step(0), producer.finish().unwrap()),
        (plan.step(1), consumer.finish().unwrap()),
    ];
    let consumer_step = steps[1].0;
    // SAFETY: both works match their planned lanes, and the caller owns all
    // barriers, with the target's release ordered before its acquire and blit.
    let result = unsafe {
        d.queue().submit(SubmitPacket {
            plan,
            steps: steps
                .into_iter()
                .map(|(step, work)| BoundStep {
                    step,
                    payload: StepPayload::Commands(vec![work]),
                })
                .collect(),
            completion: CompletionRequest::End,
        })
    };
    let SubmitOutcome::Accepted(receipt) = result else {
        panic!("compute-to-graphics blit submission rejected");
    };
    let point = receipt
        .checkpoints
        .into_iter()
        .find(|check| {
            check
                .covers
                .lane_frontiers
                .contains(&(direct, consumer_step))
        })
        .unwrap()
        .point;
    block(d.wait_completion(&point)).unwrap();
    // SAFETY: the completed consumer step contains the ticket's readback.
    let bytes = unsafe { block(d.read_after(ticket, &point)).unwrap().bytes };
    for y in 0..4 {
        assert_eq!(&bytes[y * 256..y * 256 + 16], &pixels[y * 16..y * 16 + 16]);
    }
}
