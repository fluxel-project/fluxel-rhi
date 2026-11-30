//! Cube and cube-array sampling preserve the selected layer contents.
#![cfg(all(windows, feature = "hardware-tests"))]
use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::Dx12Instance;
use std::{ops::Range, sync::Arc};
#[path = "support/mod.rs"]
mod support;
use support::block;
fn run_cube_sample_readback(
    array_layers: u32,
    view_dimension: TextureViewDimension,
    view_layers: Range<u32>,
    uploads: &[(u32, [u8; 4])],
    expected: &[f32],
    shader: (ShaderFormat, Arc<[u8]>),
    ordinal: u64,
) {
    let format = TextureFormat::Rgba8Unorm;
    let sample_bytes = std::mem::size_of_val(expected) as u64;
    assert!(!uploads.is_empty());
    let d = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let lane = d
        .lanes()
        .iter()
        .find(|v| v.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let tex = d
        .create_texture(&TextureDesc {
            label: None,
            dimension: TextureDimension::D2,
            extent: [8, 8, 1],
            array_layers,
            format,
            mip_levels: 1,
            samples: 1,
            usage: TextureUsage::COPY_SRC | TextureUsage::COPY_DST | TextureUsage::TEXTURE_BINDING,
            view_formats: vec![],
        })
        .unwrap();
    let dst = d
        .create_buffer(&BufferDesc {
            label: None,
            size: 2048,
            usage: BufferUsage::COPY_DST | BufferUsage::MAP_READ,
            memory: MemoryClass::Readback,
        })
        .unwrap();
    let row = 32;
    let region = |layer| TextureRegion {
        texture: &tex,
        mip: 0,
        origin: [0, 0, layer],
        extent: [8, 8, 1],
        aspect: TextureAspects::COLOR,
    };
    let mut e = d.encoder(lane).unwrap();
    for &(layer, color) in uploads {
        e.write_texture(
            region(layer),
            TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: row as u32,
                rows_per_image: 8,
            },
            &color.repeat(64),
        )
        .unwrap();
    }
    let view = d
        .create_view(
            &tex,
            &TextureViewDesc {
                format,
                dimension: view_dimension,
                aspects: TextureAspects::COLOR,
                mips: 0..1,
                layers: view_layers.clone(),
            },
        )
        .unwrap();
    let output = d
        .create_buffer(&BufferDesc {
            label: None,
            size: sample_bytes,
            usage: BufferUsage::STORAGE | BufferUsage::COPY_SRC,
            memory: MemoryClass::Device,
        })
        .unwrap();
    let output_read = d
        .create_buffer(&BufferDesc {
            label: None,
            size: sample_bytes,
            usage: BufferUsage::COPY_DST | BufferUsage::MAP_READ,
            memory: MemoryClass::Readback,
        })
        .unwrap();
    let layout = d
        .create_bind_group_layout(&BindGroupLayoutDesc {
            label: None,
            entries: vec![
                BindGroupLayoutEntry {
                    binding: 0,
                    visibility: vec![ShaderStage::Compute],
                    ty: BindingType::SampledTexture {
                        sample: TextureSampleType::Float,
                        dimension: view_dimension,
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
                        min_size: sample_bytes,
                        access: StorageAccess::ReadWrite,
                    },
                    count: BindingCount::One,
                    partially_bound: false,
                    nonuniform_indexing: false,
                },
                BindGroupLayoutEntry {
                    binding: 2,
                    visibility: vec![ShaderStage::Compute],
                    ty: BindingType::Sampler {
                        filtering: false,
                        comparison: false,
                    },
                    count: BindingCount::One,
                    partially_bound: false,
                    nonuniform_indexing: false,
                },
            ],
        })
        .unwrap();
    let sampler = d
        .create_sampler(&SamplerDesc {
            label: None,
            address: [AddressMode::ClampToEdge; 3],
            mag_filter: FilterMode::Nearest,
            min_filter: FilterMode::Nearest,
            mip_filter: FilterMode::Nearest,
            lod: 0.0..1.0,
            anisotropy: 1,
            compare: None,
            border: None,
        })
        .unwrap();
    let group = d
        .create_bind_group(&BindGroupDesc {
            label: None,
            layout: &layout,
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::TextureView(&view),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::StorageBufferView {
                        buffer: &output,
                        range: 0..sample_bytes,
                        view: StorageBufferView::Raw,
                    },
                },
                BindGroupEntry {
                    binding: 2,
                    resource: BindingResource::Sampler(&sampler),
                },
            ],
        })
        .unwrap();
    let pl = d
        .create_pipeline_layout(&PipelineLayoutDesc {
            label: None,
            groups: &[&layout],
            push_constants: &[],
        })
        .unwrap();
    let shader = block(d.shader(ShaderDesc {
        label: None,
        format: shader.0,
        bytes: shader.1,
        entries: vec![ShaderEntryPoint {
            name: "main".into(),
            stage: ShaderStage::Compute,
            workgroup_size: Some([1, 1, 1]),
        }],
        required_features: vec![],
    }))
    .unwrap();
    let pipeline = block(d.compute().unwrap().create_pipeline(ComputePipelineDesc {
        label: None,
        layout: pl,
        compute: PipelineStage {
            module: shader,
            entry: "main".into(),
            constants: vec![],
        },
        required_subgroup_size: None,
        cache: None,
    }))
    .unwrap();
    e.transition_resources(&[
        ResourceTransition::Texture(TextureBarrier {
            target: Subresources {
                texture: &tex,
                aspects: TextureAspects::COLOR,
                mips: 0..1,
                layers: view_layers.clone(),
            },
            usage: StateTransition {
                from: TextureUses {
                    stages: StageMask::EMPTY,
                    accesses: AccessMask::EMPTY,
                },
                to: TextureUses {
                    stages: StageMask::COMPUTE,
                    accesses: AccessMask::SHADER_READ,
                },
            },
            layout: Some((ImageLayout::Common, ImageLayout::ShaderReadOnly)),
            ownership: None,
        }),
        ResourceTransition::Buffer(BufferBarrier {
            target: BufferSlice {
                buffer: &output,
                range: 0..sample_bytes,
            },
            usage: StateTransition {
                from: BufferUses {
                    stages: StageMask::EMPTY,
                    accesses: AccessMask::EMPTY,
                },
                to: BufferUses {
                    stages: StageMask::COMPUTE,
                    accesses: AccessMask::SHADER_WRITE,
                },
            },
            ownership: None,
        }),
    ])
    .unwrap();
    {
        let mut pass = d.compute().unwrap().begin(&mut e).unwrap();
        pass.set_pipeline(&pipeline).unwrap();
        pass.set_bind_group(0, &group, &[]).unwrap();
        pass.dispatch([1, 1, 1]).unwrap();
        pass.finish().unwrap();
    }
    e.transition_resources(&[ResourceTransition::Buffer(BufferBarrier {
        target: BufferSlice {
            buffer: &output,
            range: 0..sample_bytes,
        },
        usage: StateTransition {
            from: BufferUses {
                stages: StageMask::COMPUTE,
                accesses: AccessMask::SHADER_WRITE,
            },
            to: BufferUses {
                stages: StageMask::COPY,
                accesses: AccessMask::COPY_READ,
            },
        },
        ownership: None,
    })])
    .unwrap();
    e.copy_buffer(&output, 0, &output_read, 0, sample_bytes)
        .unwrap();
    let sample_ticket = e.readback_buffer(&output_read, 0..sample_bytes).unwrap();
    e.transition_resources(&[ResourceTransition::Texture(TextureBarrier {
        target: Subresources {
            texture: &tex,
            aspects: TextureAspects::COLOR,
            mips: 0..1,
            layers: view_layers.start..view_layers.start + 1,
        },
        usage: StateTransition {
            from: TextureUses {
                stages: StageMask::COMPUTE,
                accesses: AccessMask::SHADER_READ,
            },
            to: TextureUses {
                stages: StageMask::COPY,
                accesses: AccessMask::COPY_READ,
            },
        },
        layout: Some((ImageLayout::ShaderReadOnly, ImageLayout::CopySrc)),
        ownership: None,
    })])
    .unwrap();
    e.texture_to_buffer(
        region(uploads[0].0),
        &dst,
        TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: 256,
            rows_per_image: 8,
        },
    )
    .unwrap();
    let ticket = e.readback_buffer(&dst, 0..2048).unwrap();
    let plan = unsafe {
        SubmissionPlan::from_compiled(
            PlanId {
                device: d.id(),
                ordinal,
            },
            Arc::from([StepDesc {
                lane,
                kind: StepKind::Commands,
                waits: vec![],
            }]),
        )
    };
    let step = plan.step(0);
    let outcome = unsafe {
        d.queue().submit(SubmitPacket {
            plan,
            steps: vec![BoundStep {
                step,
                payload: StepPayload::Commands(vec![e.finish().unwrap()]),
            }],
            completion: CompletionRequest::End,
        })
    };
    let point = match outcome {
        SubmitOutcome::Accepted(r) => r.checkpoints.into_iter().next().unwrap().point,
        _ => panic!("submission rejected"),
    };
    block(d.wait_completion(&point)).unwrap();
    let bytes = unsafe { block(d.read_after(ticket, &point)).unwrap().bytes };
    let sample = unsafe { block(d.read_after(sample_ticket, &point)).unwrap().bytes };
    assert_eq!(
        sample
            .chunks_exact(4)
            .map(|v| f32::from_ne_bytes(v.try_into().unwrap()))
            .collect::<Vec<_>>(),
        expected,
        "{format:?}"
    );
    let first_data = uploads[0].1.repeat(64);
    for y in 0..8 {
        assert_eq!(
            &bytes[y * 256..y * 256 + row],
            &first_data[y * row..y * row + row]
        );
    }
}

#[test]
fn cube_sample_readback() {
    run_cube_sample_readback(
        6,
        TextureViewDimension::Cube,
        0..6,
        &[(0, [255, 0, 0, 255])],
        &[1.0, 0.0, 0.0, 1.0],
        (
            ShaderFormat::Dxil,
            Arc::from(include_bytes!("assets/cube_sample.dxil").as_slice()),
        ),
        99510,
    );
}

#[test]
fn cube_array_sample_readback() {
    run_cube_sample_readback(
        12,
        TextureViewDimension::CubeArray,
        6..12,
        &[(6, [255, 0, 0, 255])],
        &[1.0, 0.0, 0.0, 1.0],
        (
            ShaderFormat::Dxil,
            Arc::from(include_bytes!("assets/cube_array_sample.dxil").as_slice()),
        ),
        99511,
    );
}

#[test]
fn non_aligned_cube_faces_sample_in_logical_order() {
    let wgsl = br#"
@group(0) @binding(0) var image: texture_cube<f32>;
@group(0) @binding(1) var<storage, read_write> result: array<vec4<f32>, 6>;
@group(0) @binding(2) var sampler0: sampler;
@compute @workgroup_size(1) fn main() {
    let directions = array<vec3<f32>, 6>(
        vec3<f32>(1,0,0), vec3<f32>(-1,0,0), vec3<f32>(0,1,0),
        vec3<f32>(0,-1,0), vec3<f32>(0,0,1), vec3<f32>(0,0,-1));
    for (var face = 0u; face < 6u; face++) {
        result[face] = textureSampleLevel(image, sampler0, directions[face], 0.0);
    }
}
"#;
    let uploads = cube_face_uploads(1, 1);
    let expected = expected_face_colors(&uploads);
    let shader_routes: [(ShaderFormat, &[u8]); 3] = [
        (ShaderFormat::Wgsl, wgsl),
        (
            ShaderFormat::Hlsl(60),
            include_bytes!("assets/cube_six_faces.hlsl"),
        ),
        (
            ShaderFormat::Dxil,
            include_bytes!("assets/cube_six_faces.dxil"),
        ),
    ];
    for (i, (format, source)) in shader_routes.into_iter().enumerate() {
        run_cube_sample_readback(
            7,
            TextureViewDimension::Cube,
            1..7,
            &uploads,
            &expected,
            (format, Arc::from(source)),
            99512 + i as u64,
        );
    }
}

#[test]
fn cube_array_faces_sample_in_order_from_each_start() {
    let source = [
        b"#define SAMPLE_TWO_CUBES\n".as_slice(),
        include_bytes!("assets/cube_six_faces.hlsl").as_slice(),
    ]
    .concat();
    let source: Arc<[u8]> = Arc::from(source);
    for start in [1, 6] {
        let uploads = cube_face_uploads(start, 2);
        let expected = expected_face_colors(&uploads);
        run_cube_sample_readback(
            start + 12,
            TextureViewDimension::CubeArray,
            start..start + 12,
            &uploads,
            &expected,
            (ShaderFormat::Hlsl(60), source.clone()),
            99520 + u64::from(start),
        );
    }
}

fn cube_face_uploads(start: u32, cubes: u32) -> Vec<(u32, [u8; 4])> {
    let colors = [
        [255, 0, 0],
        [0, 255, 0],
        [0, 0, 255],
        [255, 255, 0],
        [255, 0, 255],
        [0, 255, 255],
    ];
    (0..cubes * 6)
        .map(|face| {
            let [r, g, b] = colors[(face % 6) as usize];
            let alpha = if face < 6 { 255 } else { 128 };
            (start + face, [r, g, b, alpha])
        })
        .collect()
}

fn expected_face_colors(uploads: &[(u32, [u8; 4])]) -> Vec<f32> {
    uploads
        .iter()
        .flat_map(|&(_, rgba)| rgba.map(|channel| f32::from(channel) / 255.0))
        .collect()
}

#[test]
fn malformed_cube_ranges_match_support_and_creation_rejection() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let texture = device
        .create_texture(&TextureDesc {
            label: None,
            dimension: TextureDimension::D2,
            extent: [8, 8, 1],
            array_layers: 7,
            format: TextureFormat::Rgba8Unorm,
            mip_levels: 1,
            samples: 1,
            usage: TextureUsage::TEXTURE_BINDING,
            view_formats: vec![],
        })
        .unwrap();
    for dimension in [TextureViewDimension::Cube, TextureViewDimension::CubeArray] {
        for layers in [1..6, 2..8] {
            let desc = TextureViewDesc {
                format: TextureFormat::Rgba8Unorm,
                dimension,
                aspects: TextureAspects::COLOR,
                mips: 0..1,
                layers,
            };
            assert!(device.texture_view_support(&texture, &desc).is_err());
            assert!(device.create_view(&texture, &desc).is_err());
        }
    }
}
