//! Upload, copy, and unsigned sampling of the public Stencil8 plane.
#![cfg(all(windows, feature = "hardware-tests"))]

use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::{Dx12, Dx12Instance};
use std::sync::Arc;

#[path = "support/mod.rs"]
mod support;
use support::block;

const WIDTH: u32 = 8;
const HEIGHT: u32 = 8;
const MARKER_X: u32 = 1;
const MARKER_Y: u32 = 1;
const MARKER: u8 = 37;
const PITCH: u32 = 512;
const STENCIL_BYTES: u64 = PITCH as u64 * HEIGHT as u64;
const FIRST_STENCIL: u64 = 512;
const READBACK_BYTES: u64 = FIRST_STENCIL + 2 * STENCIL_BYTES;

#[test]
fn stencil8_upload_copy_and_unsigned_sample_readback() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let desc = |usage| TextureDesc {
        label: None,
        dimension: TextureDimension::D2,
        extent: [WIDTH, HEIGHT, 1],
        array_layers: 1,
        format: TextureFormat::Stencil8,
        mip_levels: 1,
        samples: 1,
        usage,
        view_formats: vec![],
    };
    let source = device
        .create_texture(&desc(
            TextureUsage::COPY_DST | TextureUsage::COPY_SRC | TextureUsage::TEXTURE_BINDING,
        ))
        .unwrap();
    let target = device
        .create_texture(&desc(
            TextureUsage::COPY_DST | TextureUsage::COPY_SRC | TextureUsage::TEXTURE_BINDING,
        ))
        .unwrap();
    let source_view = device
        .create_view(
            &source,
            &TextureViewDesc {
                format: TextureFormat::Stencil8,
                dimension: TextureViewDimension::D2,
                aspects: TextureAspects::STENCIL,
                mips: 0..1,
                layers: 0..1,
            },
        )
        .unwrap();
    let target_view = device
        .create_view(
            &target,
            &TextureViewDesc {
                format: TextureFormat::Stencil8,
                dimension: TextureViewDimension::D2,
                aspects: TextureAspects::STENCIL,
                mips: 0..1,
                layers: 0..1,
            },
        )
        .unwrap();
    let layout = device
        .create_bind_group_layout(&BindGroupLayoutDesc {
            label: None,
            entries: vec![
                BindGroupLayoutEntry {
                    binding: 0,
                    visibility: vec![ShaderStage::Compute],
                    ty: BindingType::SampledTexture {
                        sample: TextureSampleType::Uint,
                        dimension: TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: BindingCount::One,
                    partially_bound: false,
                    nonuniform_indexing: false,
                },
                BindGroupLayoutEntry {
                    binding: 1,
                    visibility: vec![ShaderStage::Compute],
                    ty: BindingType::StorageBuffer {
                        dynamic_offset: false,
                        min_size: 16,
                        access: StorageAccess::ReadWrite,
                    },
                    count: BindingCount::One,
                    partially_bound: false,
                    nonuniform_indexing: false,
                },
            ],
        })
        .unwrap();
    let source_output = device
        .create_buffer(&BufferDesc {
            label: None,
            size: 16,
            usage: BufferUsage::STORAGE | BufferUsage::COPY_SRC,
            memory: MemoryClass::Device,
        })
        .unwrap();
    let target_output = device
        .create_buffer(&BufferDesc {
            label: None,
            size: 16,
            usage: BufferUsage::STORAGE | BufferUsage::COPY_SRC,
            memory: MemoryClass::Device,
        })
        .unwrap();
    let readback = device
        .create_buffer(&BufferDesc {
            label: None,
            size: READBACK_BYTES,
            usage: BufferUsage::COPY_DST | BufferUsage::MAP_READ,
            memory: MemoryClass::Readback,
        })
        .unwrap();
    let group_for = |view, output: &Buffer<Dx12>| {
        device
            .create_bind_group(&BindGroupDesc {
                label: None,
                layout: &layout,
                entries: &[
                    BindGroupEntry {
                        binding: 0,
                        resource: BindingResource::TextureView(view),
                    },
                    BindGroupEntry {
                        binding: 1,
                        resource: BindingResource::StorageBufferView {
                            buffer: output,
                            range: 0..16,
                            view: StorageBufferView::Raw,
                        },
                    },
                ],
            })
            .unwrap()
    };
    let source_group = group_for(&source_view, &source_output);
    let target_group = group_for(&target_view, &target_output);
    let pipeline_layout = device
        .create_pipeline_layout(&PipelineLayoutDesc {
            label: None,
            groups: &[&layout],
            push_constants: &[],
        })
        .unwrap();
    let shader = block(device.shader(ShaderDesc {
        label: None,
        format: ShaderFormat::Dxil,
        bytes: Arc::from(include_bytes!("assets/stencil_plane_sample.dxil").as_slice()),
        entries: vec![ShaderEntryPoint {
            name: "main".into(),
            stage: ShaderStage::Compute,
            workgroup_size: None,
        }],
        required_features: vec![],
    }))
    .unwrap();
    let compute = device.compute().unwrap();
    let pipeline = block(compute.create_pipeline(ComputePipelineDesc {
        label: None,
        layout: pipeline_layout,
        compute: PipelineStage {
            module: shader,
            entry: "main".into(),
            constants: vec![],
        },
        required_subgroup_size: None,
        cache: None,
    }))
    .unwrap();
    let region = |texture| TextureRegion {
        texture,
        mip: 0,
        origin: [0, 0, 0],
        extent: [WIDTH, HEIGHT, 1],
        aspect: TextureAspects::STENCIL,
    };
    let texture_barrier = |texture, from, to, old, new| {
        ResourceTransition::Texture(TextureBarrier {
            target: Subresources {
                texture,
                aspects: TextureAspects::STENCIL,
                mips: 0..1,
                layers: 0..1,
            },
            usage: StateTransition { from, to },
            layout: Some((old, new)),
            ownership: None,
        })
    };
    let buffer_barrier = |output, from, to| {
        ResourceTransition::Buffer(BufferBarrier {
            target: BufferSlice {
                buffer: output,
                range: 0..16,
            },
            usage: StateTransition { from, to },
            ownership: None,
        })
    };
    let empty_texture = TextureUses {
        stages: StageMask::EMPTY,
        accesses: AccessMask::EMPTY,
    };
    let copy_read = TextureUses {
        stages: StageMask::COPY,
        accesses: AccessMask::COPY_READ,
    };
    let copy_write = TextureUses {
        stages: StageMask::COPY,
        accesses: AccessMask::COPY_WRITE,
    };
    let shader_read = TextureUses {
        stages: StageMask::COMPUTE,
        accesses: AccessMask::SHADER_READ,
    };
    let buffer_empty = BufferUses {
        stages: StageMask::EMPTY,
        accesses: AccessMask::EMPTY,
    };
    let buffer_write = BufferUses {
        stages: StageMask::COMPUTE,
        accesses: AccessMask::SHADER_WRITE,
    };
    let buffer_copy = BufferUses {
        stages: StageMask::COPY,
        accesses: AccessMask::COPY_READ,
    };
    let mut upload = vec![0; (WIDTH * HEIGHT) as usize];
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            upload[(y * WIDTH + x) as usize] = (x + y * WIDTH + 1) as u8;
        }
    }
    upload[(MARKER_Y * WIDTH + MARKER_X) as usize] = MARKER;
    let mut encoder = device.encoder(lane).unwrap();
    encoder
        .write_texture(
            region(&source),
            TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: WIDTH,
                rows_per_image: HEIGHT,
            },
            &upload,
        )
        .unwrap();
    encoder
        .transition_resources(&[
            texture_barrier(
                &source,
                TextureUses {
                    stages: StageMask::FRAGMENT,
                    accesses: AccessMask::STENCIL_WRITE,
                },
                copy_read,
                ImageLayout::DepthStencilAttachment,
                ImageLayout::CopySrc,
            ),
            texture_barrier(
                &target,
                empty_texture,
                copy_write,
                ImageLayout::Undefined,
                ImageLayout::CopyDst,
            ),
            buffer_barrier(&source_output, buffer_empty, buffer_write),
            buffer_barrier(&target_output, buffer_empty, buffer_write),
        ])
        .unwrap();
    encoder
        .copy_texture(region(&source), region(&target))
        .unwrap();
    // The source and destination each reach a compute SRV after their separate
    // upload/copy histories. Sampling both proves source upload and plane copy.
    encoder
        .transition_resources(&[
            texture_barrier(
                &source,
                copy_read,
                shader_read,
                ImageLayout::CopySrc,
                ImageLayout::ShaderReadOnly,
            ),
            texture_barrier(
                &target,
                copy_write,
                shader_read,
                ImageLayout::CopyDst,
                ImageLayout::ShaderReadOnly,
            ),
        ])
        .unwrap();
    {
        let mut pass = compute.begin(&mut encoder).unwrap();
        pass.set_pipeline(&pipeline).unwrap();
        pass.set_bind_group(0, &source_group, &[]).unwrap();
        pass.dispatch([1, 1, 1]).unwrap();
        pass.finish().unwrap();
    }
    {
        let mut pass = compute.begin(&mut encoder).unwrap();
        pass.set_pipeline(&pipeline).unwrap();
        pass.set_bind_group(0, &target_group, &[]).unwrap();
        pass.dispatch([1, 1, 1]).unwrap();
        pass.finish().unwrap();
    }
    encoder
        .transition_resources(&[
            buffer_barrier(&source_output, buffer_write, buffer_copy),
            buffer_barrier(&target_output, buffer_write, buffer_copy),
            texture_barrier(
                &source,
                shader_read,
                copy_read,
                ImageLayout::ShaderReadOnly,
                ImageLayout::CopySrc,
            ),
            texture_barrier(
                &target,
                shader_read,
                copy_read,
                ImageLayout::ShaderReadOnly,
                ImageLayout::CopySrc,
            ),
        ])
        .unwrap();
    encoder
        .copy_buffer(&source_output, 0, &readback, 0, 16)
        .unwrap();
    encoder
        .copy_buffer(&target_output, 0, &readback, 16, 16)
        .unwrap();
    for (texture, offset) in [
        (&source, FIRST_STENCIL),
        (&target, FIRST_STENCIL + STENCIL_BYTES),
    ] {
        let layout = TexelCopyBufferLayout {
            offset,
            bytes_per_row: PITCH,
            rows_per_image: HEIGHT,
        };
        assert_eq!(
            encoder.texture_to_buffer_support(&region(texture), &readback, layout),
            Ok(())
        );
        encoder
            .texture_to_buffer(region(texture), &readback, layout)
            .unwrap();
    }
    let ticket = encoder
        .readback_buffer(&readback, 0..READBACK_BYTES)
        .unwrap();
    // SAFETY: the plan owns this encoder's sole graphics command step.
    let plan = unsafe {
        SubmissionPlan::from_compiled(
            PlanId {
                device: device.id(),
                ordinal: 181_995,
            },
            Arc::from([StepDesc {
                lane,
                kind: StepKind::Commands,
                waits: vec![],
            }]),
        )
    };
    let step = plan.step(0);
    // SAFETY: this finished encoder is the command payload for the planned step.
    let SubmitOutcome::Accepted(receipt) = (unsafe {
        device.queue().submit(SubmitPacket {
            plan,
            steps: vec![BoundStep {
                step,
                payload: StepPayload::Commands(vec![encoder.finish().unwrap()]),
            }],
            completion: CompletionRequest::End,
        })
    }) else {
        panic!("Stencil8 transfer submission rejected")
    };
    let point = receipt.checkpoints.into_iter().next().unwrap().point;
    block(device.wait_completion(&point)).unwrap();
    // SAFETY: the accepted point covers the output-buffer copy.
    let bytes = unsafe { block(device.read_after(ticket, &point)).unwrap().bytes };
    let words = bytes[..32]
        .chunks_exact(4)
        .map(|word| u32::from_ne_bytes(word.try_into().unwrap()))
        .collect::<Vec<_>>();
    println!("Stencil8 upload/copy sample readback {words:?}");
    assert_eq!(
        words,
        [u32::from(MARKER), 0, 0, 0, u32::from(MARKER), 0, 0, 0]
    );
    for (image, offset) in [FIRST_STENCIL, FIRST_STENCIL + STENCIL_BYTES]
        .into_iter()
        .enumerate()
    {
        for (row, expected) in upload.chunks_exact(WIDTH as usize).enumerate() {
            let start = offset as usize + row * PITCH as usize;
            assert_eq!(
                &bytes[start..start + WIDTH as usize],
                expected,
                "image {image}, row {row}"
            );
        }
    }
    println!(
        "Stencil8 raw stencil readback matched {} bytes in each texture",
        upload.len()
    );
}
