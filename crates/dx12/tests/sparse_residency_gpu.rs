//! Synchronous residency keeps mapped sparse allocations usable without rebinding.
#![cfg(all(windows, feature = "hardware-tests"))]

use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::{Dx12, Dx12Instance};
use std::sync::Arc;

#[path = "support/mod.rs"]
mod support;
use support::block;

fn submit(
    device: &Device<Dx12>,
    lane: LaneId,
    ordinal: u64,
    payloads: Vec<StepPayload<Dx12>>,
) -> CompletionPoint<Dx12> {
    let plan = unsafe {
        SubmissionPlan::from_compiled(
            PlanId {
                device: device.id(),
                ordinal,
            },
            Arc::from(
                payloads
                    .iter()
                    .map(|payload| StepDesc {
                        lane,
                        kind: match payload {
                            StepPayload::SparseBind(_) => StepKind::SparseBind,
                            StepPayload::Commands(_) => StepKind::Commands,
                            _ => unreachable!(),
                        },
                        waits: vec![],
                    })
                    .collect::<Vec<_>>(),
            ),
        )
    };
    let steps = payloads
        .into_iter()
        .enumerate()
        .map(|(index, payload)| BoundStep {
            step: plan.step(index),
            payload,
        })
        .collect();
    match unsafe {
        device.queue().submit(SubmitPacket {
            plan,
            steps,
            completion: CompletionRequest::End,
        })
    } {
        SubmitOutcome::Accepted(receipt) => receipt.checkpoints.into_iter().next().unwrap().point,
        _ => panic!("sparse residency submission rejected"),
    }
}

fn texture(rt: bool) -> TextureDesc {
    TextureDesc {
        label: None,
        dimension: TextureDimension::D2,
        extent: [256, 256, 1],
        array_layers: 1,
        format: TextureFormat::Rgba8Unorm,
        mip_levels: 1,
        samples: 1,
        usage: if rt {
            TextureUsage::COPY_SRC | TextureUsage::COPY_DST | TextureUsage::RENDER_ATTACHMENT
        } else {
            TextureUsage::COPY_SRC | TextureUsage::COPY_DST
        },
        view_formats: vec![],
    }
}

#[test]
fn sparse_allocation_sync_residency_restores_without_rebinding() {
    run_sparse_residency([None; 2]);
}

#[test]
fn sparse_allocation_async_residency_restores_without_rebinding() {
    run_sparse_residency([
        Some(ResidencyBudget::AllowOverBudget),
        Some(ResidencyBudget::DenyOverBudget),
    ]);
}

#[test]
fn sparse_allocation_queue_residency_wait_precedes_direct_sparse_bind() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    if !device.capabilities().sparse_allocation_residency
        || !device.capabilities().async_heap_residency
        || !device.capabilities().residency_queue_waits
    {
        eprintln!("SKIP: sparse allocation queue residency waits unavailable");
        return;
    }
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let sparse = device.sparse().expect("sparse capability");
    for (ordinal, budget, color) in [
        (876120, ResidencyBudget::AllowOverBudget, [29, 101, 173, 255]),
        (876130, ResidencyBudget::DenyOverBudget, [211, 67, 43, 255]),
    ] {
        queue_wait_then_bind(&device, &sparse, lane, ordinal, budget, color);
    }
}

fn run_sparse_residency(budgets: [Option<ResidencyBudget>; 2]) {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    if !device.capabilities().sparse_allocation_residency {
        eprintln!("SKIP: sparse allocation residency unavailable");
        return;
    }
    if budgets.iter().any(Option::is_some) && !device.capabilities().async_heap_residency {
        eprintln!("SKIP: asynchronous sparse allocation residency unavailable");
        return;
    }
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let sparse = device.sparse().expect("sparse capability");
    let compute_lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Compute)
        .expect("DX12 publishes a compute lane alongside graphics")
        .id;
    for ((ordinal, rt, color), budget) in [
        (876100, false, [17, 41, 83, 255]),
        (876110, true, [193, 71, 29, 255]),
    ]
    .into_iter()
    .zip(budgets)
    {
        run_case(
            &device,
            &sparse,
            lane,
            compute_lane,
            ordinal,
            rt,
            color,
            budget,
        );
    }
}

fn run_case(
    device: &Device<Dx12>,
    sparse: &SparseDomain<'_, Dx12>,
    lane: LaneId,
    compute_lane: LaneId,
    ordinal: u64,
    rt: bool,
    color: [u8; 4],
    budget: Option<ResidencyBudget>,
) {
    let desc = texture(rt);
    let texture = sparse.texture(&desc).unwrap();
    let tiling = sparse.tiling(&texture).unwrap();
    let size = u64::from(tiling.tile_grid[0]) * u64::from(tiling.tile_grid[1]) * tiling.tile_bytes;
    let allocation = if rt {
        sparse.allocation_for(&texture, size).unwrap()
    } else {
        sparse.allocation(size).unwrap()
    };
    let bind = SparseBind {
        resource: texture.clone(),
        tiles: vec![SparseTile {
            aspect: None,
            mip: 0,
            layer: 0,
            origin: [0, 0, 0],
            count: tiling.tile_grid,
        }],
        allocation: Some(allocation.clone()),
        allocation_offset: 0,
    };
    {
        let rejected = SparseBind {
            resource: texture.clone(),
            tiles: vec![SparseTile {
                aspect: None,
                mip: 0,
                layer: 0,
                origin: [0, 0, 0],
                count: tiling.tile_grid,
            }],
            allocation: Some(allocation.clone()),
            allocation_offset: 0,
        };
        let plan = unsafe {
            SubmissionPlan::from_compiled(
                PlanId {
                    device: device.id(),
                    ordinal: ordinal - 1,
                },
                Arc::from([StepDesc {
                    lane: compute_lane,
                    kind: StepKind::SparseBind,
                    waits: vec![],
                }]),
            )
        };
        let step = plan.step(0);
        // SAFETY: preflight rejects the valid mapping before native queue handoff.
        let outcome = unsafe {
            device.queue().submit(SubmitPacket {
                plan,
                steps: vec![BoundStep {
                    step,
                    payload: StepPayload::SparseBind(vec![rejected]),
                }],
                completion: CompletionRequest::End,
            })
        };
        assert!(matches!(
            outcome,
            SubmitOutcome::Rejected {
                error: Error::Unsupported("DX12 sparse mappings require direct lane"),
                ..
            }
        ));
        println!("Compute rejected a valid sparse mapping before handoff");
    }
    let (work, ticket) = write_read(device, lane, &texture, color, ImageLayout::Common);
    let point = submit(
        device,
        lane,
        ordinal,
        vec![
            StepPayload::SparseBind(vec![bind]),
            StepPayload::Commands(vec![work]),
        ],
    );
    block(device.wait_completion(&point)).unwrap();
    assert_color(device, ticket, &point, color);
    let mut encoder = device.encoder(lane).unwrap();
    encoder
        .transition_resources(&[texture_barrier(
            &texture,
            TextureUses {
                stages: StageMask::COPY,
                accesses: AccessMask::COPY_READ,
            },
            TextureUses {
                stages: StageMask::EMPTY,
                accesses: AccessMask::EMPTY,
            },
            ImageLayout::CopySrc,
            ImageLayout::Common,
        )])
        .unwrap();
    let point = submit(
        device,
        lane,
        ordinal + 1,
        vec![StepPayload::Commands(vec![encoder.finish().unwrap()])],
    );
    block(device.wait_completion(&point)).unwrap();
    // SAFETY: `point` covers all prior tile uses and no work is submitted until restored.
    unsafe { sparse.evict_allocation(&allocation).unwrap() };
    if let Some(budget) = budget {
        let point = sparse
            .enqueue_allocation_residency(&allocation, budget)
            .unwrap();
        block(device.wait_completion(&point)).unwrap();
        println!("sparse asynchronous restore completed with {budget:?}");
    } else {
        sparse.make_allocation_resident(&allocation).unwrap();
    }
    let consumer_lane = if rt { lane } else { compute_lane };
    let (work, ticket) = read_existing(device, consumer_lane, &texture, ImageLayout::Common);
    let point = submit(
        device,
        consumer_lane,
        ordinal + 2,
        vec![StepPayload::Commands(vec![work])],
    );
    block(device.wait_completion(&point)).unwrap();
    assert_color(device, ticket, &point, color);
    println!(
        "sparse {} allocation retained mapped contents after restore on {}",
        if rt { "RT" } else { "non-RT" },
        if rt { "Direct" } else { "Compute" },
    );
}

fn queue_wait_then_bind(
    device: &Device<Dx12>,
    sparse: &SparseDomain<'_, Dx12>,
    lane: LaneId,
    ordinal: u64,
    budget: ResidencyBudget,
    color: [u8; 4],
) {
    let desc = texture(false);
    let texture = sparse.texture(&desc).unwrap();
    let tiling = sparse.tiling(&texture).unwrap();
    let size = u64::from(tiling.tile_grid[0]) * u64::from(tiling.tile_grid[1]) * tiling.tile_bytes;
    let allocation = sparse.allocation_for(&texture, size).unwrap();
    // SAFETY: this fresh allocation has no mappings or submitted GPU uses.
    unsafe { sparse.evict_allocation(&allocation).unwrap() };
    let residency = sparse
        .enqueue_allocation_residency_for_queue(&allocation, budget)
        .unwrap();
    let mut wait_encoder = device.encoder(lane).unwrap();
    wait_encoder.wait_for_residency(&residency).unwrap();
    let wait = wait_encoder.finish().unwrap();
    let bind = SparseBind {
        resource: texture.clone(),
        tiles: vec![SparseTile {
            aspect: None,
            mip: 0,
            layer: 0,
            origin: [0, 0, 0],
            count: tiling.tile_grid,
        }],
        allocation: Some(allocation),
        allocation_offset: 0,
    };
    let (work, ticket) = write_read(device, lane, &texture, color, ImageLayout::Common);
    // The recorded queue wait is deliberately submitted before the Direct
    // SparseBind. There is no host observation of `residency` before handoff.
    let point = submit(
        device,
        lane,
        ordinal,
        vec![
            StepPayload::Commands(vec![wait]),
            StepPayload::SparseBind(vec![bind]),
            StepPayload::Commands(vec![work]),
        ],
    );
    block(device.wait_completion(&point)).unwrap();
    assert_color(device, ticket, &point, color);
    println!("sparse {budget:?} queue residency wait preceded Direct SparseBind");
}

fn write_read(
    device: &Device<Dx12>,
    lane: LaneId,
    texture: &Texture<Dx12>,
    color: [u8; 4],
    old: ImageLayout,
) -> (RecordedWork<Dx12>, ReadbackTicket<Dx12>) {
    let pitch = 1024u32;
    let size = 256 * u64::from(pitch);
    let source = device
        .create_buffer(&BufferDesc {
            label: None,
            size,
            usage: BufferUsage::COPY_SRC | BufferUsage::COPY_DST,
            memory: MemoryClass::Device,
        })
        .unwrap();
    let output = device
        .create_buffer(&BufferDesc {
            label: None,
            size,
            usage: BufferUsage::COPY_DST | BufferUsage::MAP_READ,
            memory: MemoryClass::Readback,
        })
        .unwrap();
    let mut bytes = vec![0; size as usize];
    for pixel in bytes.chunks_exact_mut(4) {
        pixel.copy_from_slice(&color);
    }
    let mut encoder = device.encoder(lane).unwrap();
    encoder.write_buffer(&source, 0, &bytes).unwrap();
    encoder
        .transition_resources(&[
            ResourceTransition::Buffer(BufferBarrier {
                target: BufferSlice {
                    buffer: &source,
                    range: 0..size,
                },
                usage: StateTransition {
                    from: BufferUses {
                        stages: StageMask::EMPTY,
                        accesses: AccessMask::EMPTY,
                    },
                    to: BufferUses {
                        stages: StageMask::COPY,
                        accesses: AccessMask::COPY_READ,
                    },
                },
                ownership: None,
            }),
            texture_barrier(
                texture,
                TextureUses {
                    stages: StageMask::EMPTY,
                    accesses: AccessMask::EMPTY,
                },
                TextureUses {
                    stages: StageMask::COPY,
                    accesses: AccessMask::COPY_WRITE,
                },
                old,
                ImageLayout::CopyDst,
            ),
        ])
        .unwrap();
    let layout = TexelCopyBufferLayout {
        offset: 0,
        bytes_per_row: pitch,
        rows_per_image: 256,
    };
    let region = TextureRegion {
        texture,
        mip: 0,
        origin: [0, 0, 0],
        extent: [256, 256, 1],
        aspect: TextureAspects::COLOR,
    };
    encoder.buffer_to_texture(&source, layout, region).unwrap();
    encoder
        .transition_resources(&[texture_barrier(
            texture,
            TextureUses {
                stages: StageMask::COPY,
                accesses: AccessMask::COPY_WRITE,
            },
            TextureUses {
                stages: StageMask::COPY,
                accesses: AccessMask::COPY_READ,
            },
            ImageLayout::CopyDst,
            ImageLayout::CopySrc,
        )])
        .unwrap();
    encoder
        .texture_to_buffer(
            TextureRegion {
                texture,
                mip: 0,
                origin: [0, 0, 0],
                extent: [256, 256, 1],
                aspect: TextureAspects::COLOR,
            },
            &output,
            layout,
        )
        .unwrap();
    let ticket = encoder.readback_buffer(&output, 0..size).unwrap();
    (encoder.finish().unwrap(), ticket)
}

fn read_existing(
    device: &Device<Dx12>,
    lane: LaneId,
    texture: &Texture<Dx12>,
    old: ImageLayout,
) -> (RecordedWork<Dx12>, ReadbackTicket<Dx12>) {
    let pitch = 1024u32;
    let size = 256 * u64::from(pitch);
    let output = device
        .create_buffer(&BufferDesc {
            label: None,
            size,
            usage: BufferUsage::COPY_DST | BufferUsage::MAP_READ,
            memory: MemoryClass::Readback,
        })
        .unwrap();
    let mut encoder = device.encoder(lane).unwrap();
    encoder
        .transition_resources(&[texture_barrier(
            texture,
            TextureUses {
                stages: StageMask::EMPTY,
                accesses: AccessMask::EMPTY,
            },
            TextureUses {
                stages: StageMask::COPY,
                accesses: AccessMask::COPY_READ,
            },
            old,
            ImageLayout::CopySrc,
        )])
        .unwrap();
    encoder
        .texture_to_buffer(
            TextureRegion {
                texture,
                mip: 0,
                origin: [0, 0, 0],
                extent: [256, 256, 1],
                aspect: TextureAspects::COLOR,
            },
            &output,
            TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: pitch,
                rows_per_image: 256,
            },
        )
        .unwrap();
    let ticket = encoder.readback_buffer(&output, 0..size).unwrap();
    (encoder.finish().unwrap(), ticket)
}
fn texture_barrier<'a>(
    texture: &'a Texture<Dx12>,
    from: TextureUses,
    to: TextureUses,
    old: ImageLayout,
    new: ImageLayout,
) -> ResourceTransition<'a, Dx12> {
    ResourceTransition::Texture(TextureBarrier {
        target: Subresources {
            texture,
            aspects: TextureAspects::COLOR,
            mips: 0..1,
            layers: 0..1,
        },
        usage: StateTransition { from, to },
        layout: Some((old, new)),
        ownership: None,
    })
}
fn assert_color(
    device: &Device<Dx12>,
    ticket: ReadbackTicket<Dx12>,
    point: &CompletionPoint<Dx12>,
    color: [u8; 4],
) {
    let data = unsafe { block(device.read_after(ticket, point)).unwrap().bytes };
    assert_eq!(&data[0..4], &color);
    assert_eq!(
        &data[255 * 1024 + 255 * 4..255 * 1024 + 255 * 4 + 4],
        &color
    );
}
