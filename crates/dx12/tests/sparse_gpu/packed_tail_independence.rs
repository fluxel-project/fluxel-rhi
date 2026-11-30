//! Verifies independent Tier 4 packed-tail array mappings and contents.

use super::*;
use fluxel_rhi_dx12::Dx12;

#[test]
fn tier4_array_packed_tail_slices_remain_independent() {
    let d = block_on(Dx12Instance::new().unwrap().open_default()).unwrap();
    let lane = d
        .lanes()
        .iter()
        .find(|l| l.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let sparse = d.sparse().expect("sparse capability");
    let texture = match sparse.texture(&TextureDesc {
        label: None,
        dimension: TextureDimension::D2,
        extent: [256, 256, 1],
        array_layers: 2,
        format: TextureFormat::Rgba8Unorm,
        mip_levels: 9,
        samples: 1,
        usage: TextureUsage::COPY_SRC | TextureUsage::COPY_DST,
        view_formats: vec![],
    }) {
        Ok(texture) => texture,
        Err(Error::Unsupported(reason)) => {
            eprintln!("SKIP: Tier 4 packed array tails unavailable: {reason}");
            return;
        }
        Err(error) => panic!("sparse texture creation failed: {error:?}"),
    };
    let tiling = sparse.tiling(&texture).unwrap();
    let Some(tail) = tiling.packed_tail else {
        eprintln!("SKIP: texture has no packed tail");
        return;
    };
    assert!(!tiling.packed_tail_shared_by_layers);
    let tile = |layer| SparseTile {
        aspect: None,
        mip: tail.first_mip,
        layer,
        origin: [0, 0, 0],
        count: [tail.tile_count, 1, 1],
    };
    let allocation_size = u64::from(tail.tile_count) * tiling.tile_bytes;
    let binds = vec![
        SparseBind {
            resource: texture.clone(),
            tiles: vec![tile(0)],
            allocation: Some(sparse.allocation(allocation_size).unwrap()),
            allocation_offset: 0,
        },
        SparseBind {
            resource: texture.clone(),
            tiles: vec![tile(1)],
            allocation: Some(sparse.allocation(allocation_size).unwrap()),
            allocation_offset: 0,
        },
    ];
    let width = (256 >> tail.first_mip).max(1);
    let (mut encoder, ticket0) = tail_write_read(
        &d,
        lane,
        &texture,
        tail.first_mip,
        0,
        width,
        [17, 31, 47, 255],
        ImageLayout::Common,
    );
    let ticket1 = record_tail_write_read(
        &d,
        &mut encoder,
        &texture,
        tail.first_mip,
        1,
        width,
        [83, 97, 113, 255],
        ImageLayout::Common,
    );
    let point = submit_sparse_and_commands(&d, lane, 876020, binds, encoder.finish().unwrap());
    block_on(d.wait_completion(&point)).unwrap();
    assert_tail(&d, ticket0, &point, width, [17, 31, 47, 255]);
    assert_tail(&d, ticket1, &point, width, [83, 97, 113, 255]);

    let mut encoder = d.encoder(lane).unwrap();
    encoder
        .transition_resources(&[tail_barrier(
            &texture,
            tail.first_mip,
            0,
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
    let point = submit_commands(&d, lane, 876021, encoder.finish().unwrap());
    block_on(d.wait_completion(&point)).unwrap();
    let point = submit_sparse(
        &d,
        lane,
        876022,
        vec![SparseBind {
            resource: texture.clone(),
            tiles: vec![tile(0)],
            allocation: None,
            allocation_offset: 0,
        }],
    );
    block_on(d.wait_completion(&point)).unwrap();
    let mut encoder = d.encoder(lane).unwrap();
    let ticket1 = record_tail_read(&d, &mut encoder, &texture, tail.first_mip, 1, width);
    let point = submit_commands(&d, lane, 876023, encoder.finish().unwrap());
    block_on(d.wait_completion(&point)).unwrap();
    assert_tail(&d, ticket1, &point, width, [83, 97, 113, 255]);

    let point = submit_sparse(
        &d,
        lane,
        876024,
        vec![SparseBind {
            resource: texture.clone(),
            tiles: vec![tile(0)],
            allocation: Some(sparse.allocation(allocation_size).unwrap()),
            allocation_offset: 0,
        }],
    );
    block_on(d.wait_completion(&point)).unwrap();
    let (mut encoder, ticket0) = tail_write_read(
        &d,
        lane,
        &texture,
        tail.first_mip,
        0,
        width,
        [149, 163, 179, 255],
        ImageLayout::Common,
    );
    let ticket1 = record_tail_read(&d, &mut encoder, &texture, tail.first_mip, 1, width);
    let point = submit_commands(&d, lane, 876025, encoder.finish().unwrap());
    block_on(d.wait_completion(&point)).unwrap();
    assert_tail(&d, ticket0, &point, width, [149, 163, 179, 255]);
    assert_tail(&d, ticket1, &point, width, [83, 97, 113, 255]);
    println!("Tier4 packed-tail slice witnesses retained layer 1 while remapping layer 0");
}

fn tail_write_read(
    d: &Device<Dx12>,
    lane: LaneId,
    texture: &Texture<Dx12>,
    mip: u32,
    layer: u32,
    width: u32,
    color: [u8; 4],
    old: ImageLayout,
) -> (CommandEncoder<Dx12>, ReadbackTicket<Dx12>) {
    let mut encoder = d.encoder(lane).unwrap();
    let ticket = record_tail_write_read(d, &mut encoder, texture, mip, layer, width, color, old);
    (encoder, ticket)
}

fn record_tail_write_read(
    d: &Device<Dx12>,
    encoder: &mut CommandEncoder<Dx12>,
    texture: &Texture<Dx12>,
    mip: u32,
    layer: u32,
    width: u32,
    color: [u8; 4],
    old: ImageLayout,
) -> ReadbackTicket<Dx12> {
    let pitch = (width * 4 + 255) & !255;
    let size = u64::from(pitch) * u64::from(width);
    let source = d
        .create_buffer(&BufferDesc {
            label: None,
            size,
            usage: BufferUsage::COPY_SRC | BufferUsage::COPY_DST,
            memory: MemoryClass::Device,
        })
        .unwrap();
    let mut bytes = vec![0; size as usize];
    for row in 0..width as usize {
        for x in 0..width as usize {
            bytes[row * pitch as usize + x * 4..row * pitch as usize + x * 4 + 4]
                .copy_from_slice(&color);
        }
    }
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
            tail_barrier(
                texture,
                mip,
                layer,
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
        rows_per_image: width,
    };
    let region = tail_region(texture, mip, layer, width);
    encoder.buffer_to_texture(&source, layout, region).unwrap();
    encoder
        .transition_resources(&[tail_barrier(
            texture,
            mip,
            layer,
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
    let output = d
        .create_buffer(&BufferDesc {
            label: None,
            size,
            usage: BufferUsage::COPY_DST | BufferUsage::MAP_READ,
            memory: MemoryClass::Readback,
        })
        .unwrap();
    encoder
        .texture_to_buffer(tail_region(texture, mip, layer, width), &output, layout)
        .unwrap();
    encoder.readback_buffer(&output, 0..size).unwrap()
}

fn record_tail_read(
    d: &Device<Dx12>,
    encoder: &mut CommandEncoder<Dx12>,
    texture: &Texture<Dx12>,
    mip: u32,
    layer: u32,
    width: u32,
) -> ReadbackTicket<Dx12> {
    let pitch = (width * 4 + 255) & !255;
    let size = u64::from(pitch) * u64::from(width);
    let output = d
        .create_buffer(&BufferDesc {
            label: None,
            size,
            usage: BufferUsage::COPY_DST | BufferUsage::MAP_READ,
            memory: MemoryClass::Readback,
        })
        .unwrap();
    encoder
        .texture_to_buffer(
            tail_region(texture, mip, layer, width),
            &output,
            TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: pitch,
                rows_per_image: width,
            },
        )
        .unwrap();
    encoder.readback_buffer(&output, 0..size).unwrap()
}

fn tail_region(
    texture: &Texture<Dx12>,
    mip: u32,
    layer: u32,
    width: u32,
) -> TextureRegion<'_, Dx12> {
    TextureRegion {
        texture,
        mip,
        origin: [0, 0, layer],
        extent: [width, width, 1],
        aspect: TextureAspects::COLOR,
    }
}
fn tail_barrier(
    texture: &Texture<Dx12>,
    mip: u32,
    layer: u32,
    from: TextureUses,
    to: TextureUses,
    old: ImageLayout,
    new: ImageLayout,
) -> ResourceTransition<'_, Dx12> {
    ResourceTransition::Texture(TextureBarrier {
        target: Subresources {
            texture,
            aspects: TextureAspects::COLOR,
            mips: mip..mip + 1,
            layers: layer..layer + 1,
        },
        usage: StateTransition { from, to },
        layout: Some((old, new)),
        ownership: None,
    })
}

fn assert_tail(
    d: &Device<Dx12>,
    ticket: ReadbackTicket<Dx12>,
    point: &CompletionPoint<Dx12>,
    width: u32,
    color: [u8; 4],
) {
    let data = unsafe { block_on(d.read_after(ticket, point)).unwrap().bytes };
    let pitch = (width * 4 + 255) & !255;
    for row in 0..width as usize {
        for x in 0..width as usize {
            let offset = row * pitch as usize + x * 4;
            assert_eq!(&data[offset..offset + 4], &color);
        }
    }
}

fn submit_sparse(
    d: &Device<Dx12>,
    lane: LaneId,
    ordinal: u64,
    binds: Vec<SparseBind<Dx12>>,
) -> CompletionPoint<Dx12> {
    submit_steps(d, lane, ordinal, vec![StepPayload::SparseBind(binds)])
}
fn submit_commands(
    d: &Device<Dx12>,
    lane: LaneId,
    ordinal: u64,
    work: RecordedWork<Dx12>,
) -> CompletionPoint<Dx12> {
    submit_steps(d, lane, ordinal, vec![StepPayload::Commands(vec![work])])
}
fn submit_sparse_and_commands(
    d: &Device<Dx12>,
    lane: LaneId,
    ordinal: u64,
    binds: Vec<SparseBind<Dx12>>,
    work: RecordedWork<Dx12>,
) -> CompletionPoint<Dx12> {
    submit_steps(
        d,
        lane,
        ordinal,
        vec![
            StepPayload::SparseBind(binds),
            StepPayload::Commands(vec![work]),
        ],
    )
}
fn submit_steps(
    d: &Device<Dx12>,
    lane: LaneId,
    ordinal: u64,
    payloads: Vec<StepPayload<Dx12>>,
) -> CompletionPoint<Dx12> {
    let plan = unsafe {
        SubmissionPlan::from_compiled(
            PlanId {
                device: d.id(),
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
        d.queue().submit(SubmitPacket {
            plan,
            steps,
            completion: CompletionRequest::End,
        })
    } {
        SubmitOutcome::Accepted(receipt) => receipt.checkpoints.into_iter().next().unwrap().point,
        _ => panic!("sparse tail submission rejected"),
    }
}
