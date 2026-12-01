//! WGSL raster shader specialization and binding ABI GPU checks.
#![cfg(all(windows, feature = "hardware-tests"))]
use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::Dx12Instance;
use std::sync::Arc;

#[path = "wgsl_vertex_index_gpu/counted.rs"]
mod counted;
#[path = "wgsl_vertex_index_gpu/secondary.rs"]
mod secondary;
#[path = "support/mod.rs"]
mod support;
use support::block as block_on;

#[test]
fn native_and_wgsl_draw_index_semantics() {
    for indexed in [false, true] {
        for indirect in 0..=2 {
            run(indexed, indirect, false, false);
            run(indexed, indirect, true, false);
        }
    }
    for indirect in 0..=2 {
        run(true, indirect, false, true);
    }
    run(false, 3, false, false);
    run(true, 3, false, true);
}

fn run(indexed: bool, indirect: u8, native: bool, negative: bool) {
    run_inner(indexed, indirect, native, negative, None);
}

fn run_inner(
    indexed: bool,
    indirect: u8,
    native: bool,
    negative: bool,
    batch: Option<counted::Batch>,
) {
    run_inner_mode(indexed, indirect, native, negative, batch, false);
}

fn run_inner_mode(
    indexed: bool,
    indirect: u8,
    native: bool,
    negative: bool,
    batch: Option<counted::Batch>,
    secondary: bool,
) {
    let d = block_on(Dx12Instance::new().unwrap().open_default()).unwrap();
    let lane = d
        .lanes()
        .iter()
        .find(|l| l.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let (vertex_shader, fragment_shader) = if native {
        let vertex = block_on(d.shader(ShaderDesc {
            label: None,
            format: ShaderFormat::Dxil,
            bytes: Arc::from(&include_bytes!("assets/native_vertex_index.vs.dxil")[..]),
            entries: vec![ShaderEntryPoint {
                name: "vs".into(),
                stage: ShaderStage::Vertex,
                workgroup_size: None,
            }],
            required_features: vec![],
        }))
        .unwrap();
        let fragment = block_on(d.shader(ShaderDesc {
            label: None,
            format: ShaderFormat::Dxil,
            bytes: Arc::from(&include_bytes!("assets/native_vertex_index.ps.dxil")[..]),
            entries: vec![ShaderEntryPoint {
                name: "ps".into(),
                stage: ShaderStage::Fragment,
                workgroup_size: None,
            }],
            required_features: vec![],
        }))
        .unwrap();
        (vertex, fragment)
    } else {
        let source = b"
struct V { @builtin(position) p: vec4<f32>, @location(0) @interpolate(flat) color: vec4<f32>, };
struct VertexBuiltins { @builtin(vertex_index) vertex: u32, @builtin(instance_index) instance: u32, };
fn indices(input: VertexBuiltins) -> vec2<u32> { return vec2(input.vertex, input.instance); }
@vertex fn vs_main(input: VertexBuiltins) -> V {
  var o: V;
  let input_indices = indices(input);
  let i = input_indices.x - 5u;
  let x = f32((i << 1u) & 2u);
  let y = f32(i & 2u);
  o.p = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.5, 1.0);
  o.color = vec4<f32>(f32(input_indices.x) / 255.0, f32(input_indices.y) / 255.0, 0.0, 1.0);
  return o;
}
@fragment fn ps_main(@location(0) @interpolate(flat) color: vec4<f32>) -> @location(0) vec4<f32> { return color; }
";
        let shader = block_on(d.shader(ShaderDesc {
            label: None,
            format: ShaderFormat::Wgsl,
            bytes: Arc::from(&source[..]),
            entries: vec![
                ShaderEntryPoint {
                    name: "vs_main".into(),
                    stage: ShaderStage::Vertex,
                    workgroup_size: None,
                },
                ShaderEntryPoint {
                    name: "ps_main".into(),
                    stage: ShaderStage::Fragment,
                    workgroup_size: None,
                },
            ],
            required_features: vec![],
        }))
        .unwrap();
        (shader.clone(), shader)
    };
    let layout = d
        .create_pipeline_layout(&PipelineLayoutDesc {
            label: None,
            groups: &[],
            push_constants: &[],
        })
        .unwrap();
    let pipeline = block_on(d.raster_pipeline(RasterPipelineDesc {
        label: None,
        layout,
        vertex: PipelineStage {
            module: vertex_shader,
            entry: if native { "vs" } else { "vs_main" }.into(),
            constants: vec![],
        },
        fragment: Some(PipelineStage {
            module: fragment_shader,
            entry: if native { "ps" } else { "ps_main" }.into(),
            constants: vec![],
        }),
        vertex_buffers: vec![],
        color_targets: vec![Some(ColorTargetState {
            format: TextureFormat::Rgba8Unorm,
            blend: None,
            write_mask: 15,
        })],
        primitive: PrimitiveState {
            topology: PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face: FrontFace::Ccw,
            cull_mode: CullMode::None,
            unclipped_depth: false,
            polygon_mode: PolygonMode::Fill,
            conservative: false,
        },
        depth_stencil: None,
        multisample: MultisampleState {
            count: 1,
            mask: u64::from(u32::MAX),
            alpha_to_coverage_enabled: false,
        },
        multiview: None,
        cache: None,
    }))
    .unwrap();
    if !native && indirect == 0 && batch.is_none() {
        let route = d.multi_draw_count_route(&pipeline, 1).unwrap().unwrap();
        let legacy = std::env::var_os("FLUXEL_DX12_TEST_VERTEX_OFFSET_ROOT").is_some();
        println!("aggregate WGSL vertex/instance profile: legacy_root={legacy}, route={route:?}");
        if legacy {
            assert_ne!(route.preprocess, IndirectCountPreprocess::None);
        }
    }
    let secondary_signature = secondary.then(secondary::signature);
    let color = d
        .create_texture(&TextureDesc {
            label: None,
            dimension: TextureDimension::D2,
            extent: [16, 16, 1],
            array_layers: 2,
            format: TextureFormat::Rgba8Unorm,
            mip_levels: 1,
            samples: 1,
            usage: TextureUsage::RENDER_ATTACHMENT.union(TextureUsage::COPY_SRC),
            view_formats: vec![],
        })
        .unwrap();
    let views = |texture: &Texture<_>, format, aspect| {
        (0..2)
            .map(|layer| {
                d.create_view(
                    texture,
                    &TextureViewDesc {
                        format,
                        dimension: TextureViewDimension::D2Array,
                        aspects: aspect,
                        mips: 0..1,
                        layers: layer..layer + 1,
                    },
                )
                .unwrap()
            })
            .collect::<Vec<_>>()
    };
    let colors = views(&color, TextureFormat::Rgba8Unorm, TextureAspects::COLOR);
    let dst = d
        .create_buffer(&BufferDesc {
            label: None,
            size: 8192,
            usage: BufferUsage::COPY_DST | BufferUsage::MAP_READ | BufferUsage::QUERY_RESOLVE,
            memory: MemoryClass::Readback,
        })
        .unwrap();
    let indices = d
        .create_buffer(&BufferDesc {
            label: None,
            size: 8,
            usage: BufferUsage::INDEX | BufferUsage::COPY_DST,
            memory: MemoryClass::Device,
        })
        .unwrap();
    let args_size = batch.map_or(52, |batch| {
        batch.offset + u64::from(batch.count) * u64::from(batch.stride)
    });
    let upload_args = batch.is_some_and(|batch| batch.upload);
    let args = d
        .create_buffer(&BufferDesc {
            label: None,
            size: args_size,
            usage: if upload_args {
                BufferUsage::INDIRECT | BufferUsage::MAP_WRITE
            } else {
                BufferUsage::INDIRECT | BufferUsage::COPY_DST | BufferUsage::STORAGE
            },
            memory: if upload_args {
                MemoryClass::Upload
            } else {
                MemoryClass::Device
            },
        })
        .unwrap();
    let mut e = d.encoder(lane).unwrap();
    let idx: [u16; 4] = if secondary && indexed {
        [0, 6, 7, 8]
    } else if negative {
        [6, 7, 8, 0]
    } else {
        [0, 1, 2, 0]
    };
    let idx_bytes: Vec<u8> = idx.into_iter().flat_map(u16::to_le_bytes).collect();
    e.write_buffer(&indices, 0, &idx_bytes).unwrap();
    let base = if negative { -1i32 } else { 5i32 };
    let secondary_work = if secondary {
        Some(secondary::record(
            &d,
            &pipeline,
            &indices,
            indexed,
            base,
            secondary_signature.as_ref().unwrap(),
        ))
    } else {
        None
    };
    let words = if indexed {
        [3u32, 1, 0, base as u32, 9, 1]
    } else {
        [3u32, 1, 5, 9, 0, 1]
    };
    let data: Vec<u8> = if let Some(batch) = batch {
        let mut records = vec![0u8; args_size as usize];
        for index in 0..batch.count {
            let start = (batch.offset + u64::from(index) * u64::from(batch.stride)) as usize;
            let mut record = words;
            if index + 1 == batch.count {
                record[if indexed { 4 } else { 3 }] = if batch.gpu_count { 77 } else { 10 };
            }
            let length = if indexed { 5 } else { 4 };
            for (word, value) in record[..length].iter().enumerate() {
                records[start + word * 4..start + word * 4 + 4]
                    .copy_from_slice(&value.to_le_bytes());
            }
        }
        if batch.counted && !batch.gpu_count {
            let start = batch.count_offset as usize;
            records[start..start + 4].copy_from_slice(&1u32.to_le_bytes());
        }
        records
    } else {
        words.into_iter().flat_map(u32::to_le_bytes).collect()
    };
    if indirect != 3 {
        if upload_args {
            // SAFETY: the newly-created upload allocation is not referenced by
            // submitted work, and this exclusive lease ends before recording.
            let mut mapped =
                unsafe { block_on(d.map_buffer(&args, 0..args_size, MapMode::Write)).unwrap() };
            mapped.bytes_mut().unwrap().copy_from_slice(&data);
            mapped.flush(0..args_size).unwrap();
        } else {
            e.write_buffer(&args, 0, &data).unwrap();
        }
    }
    let gpu_producer = indirect == 3 || batch.is_some_and(|batch| batch.gpu_count);
    if gpu_producer {
        counted::write_gpu_arguments(&d, &mut e, &args, args_size, batch, indexed, indirect);
    }
    e.transition_resources(&[
        ResourceTransition::Buffer(BufferBarrier {
            target: BufferSlice {
                buffer: &indices,
                range: 0..8,
            },
            usage: StateTransition {
                from: BufferUses {
                    stages: StageMask::EMPTY,
                    accesses: AccessMask::EMPTY,
                },
                to: BufferUses {
                    stages: StageMask::VERTEX_INPUT,
                    accesses: AccessMask::INDEX_READ,
                },
            },
            ownership: None,
        }),
        ResourceTransition::Buffer(BufferBarrier {
            target: BufferSlice {
                buffer: &args,
                range: 0..args_size,
            },
            usage: StateTransition {
                from: BufferUses {
                    stages: if gpu_producer {
                        StageMask::COMPUTE
                    } else {
                        StageMask::EMPTY
                    },
                    accesses: if gpu_producer {
                        AccessMask::SHADER_WRITE
                    } else {
                        AccessMask::EMPTY
                    },
                },
                to: BufferUses {
                    stages: StageMask::INDIRECT,
                    accesses: AccessMask::INDIRECT_READ,
                },
            },
            ownership: None,
        }),
    ])
    .unwrap();

    let empty = TextureUses {
        stages: StageMask::EMPTY,
        accesses: AccessMask::EMPTY,
    };
    let render = TextureUses {
        stages: StageMask::COLOR_OUTPUT,
        accesses: AccessMask::COLOR_WRITE,
    };
    let copy = TextureUses {
        stages: StageMask::COPY,
        accesses: AccessMask::COPY_READ,
    };
    let barrier = |from, to, layouts| {
        ResourceTransition::Texture(TextureBarrier {
            target: Subresources {
                texture: &color,
                aspects: TextureAspects::COLOR,
                mips: 0..1,
                layers: 0..2,
            },
            usage: StateTransition { from, to },
            layout: Some(layouts),
            ownership: None,
        })
    };
    e.transition_resources(&[barrier(
        empty,
        render,
        (ImageLayout::Undefined, ImageLayout::ColorAttachment),
    )])
    .unwrap();
    let attachments = [Some(ColorAttachment {
        view: AttachmentView::Texture(&colors[0]),
        resolve_target: None,
        load: LoadOp::Clear(ClearColor::Float([0.0; 4])),
        store: StoreOp::Store,
    })];
    let mut pass = e
        .begin_raster(&RasterPassDesc {
            label: None,
            colors: &attachments,
            depth_stencil: None,
            render_area: Rect {
                x: 0,
                y: 0,
                width: 16,
                height: 16,
            },
            multiview_mask: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            secondary_inheritance: secondary_signature.clone(),
        })
        .unwrap();
    pass.viewport(Viewport {
        x: 0.0,
        y: 0.0,
        width: 16.0,
        height: 16.0,
        min_depth: 0.0,
        max_depth: 1.0,
    })
    .unwrap();
    pass.scissor(Rect {
        x: 0,
        y: 0,
        width: 16,
        height: 16,
    })
    .unwrap();
    pass.set_pipeline(&pipeline).unwrap();
    if indexed && !secondary {
        pass.set_index_buffer(&indices, 0..8, IndexFormat::Uint16)
            .unwrap();
    }
    let extras = d.raster_extras().unwrap();
    if let Some((domain, work)) = &secondary_work {
        assert_eq!(indirect, 0, "secondary fixture records direct draws only");
        domain.execute(&mut pass, work).unwrap();
    } else if indirect == 4 {
        let batch = batch.unwrap();
        let record = |pass: &mut RasterPass<'_, _>| {
            if batch.counted {
                counted::assert_contract(
                    &d,
                    &pipeline,
                    &args,
                    batch.offset,
                    batch.count_offset,
                    batch.count,
                    batch.stride,
                    indexed,
                    native,
                    upload_args,
                );
                extras
                    .multi_draw_count(
                        pass,
                        &args,
                        batch.offset,
                        &args,
                        batch.count_offset,
                        batch.count,
                        batch.stride,
                        indexed,
                    )
                    .unwrap();
            } else {
                extras
                    .multi_draw(
                        pass,
                        &args,
                        batch.offset,
                        batch.count,
                        batch.stride,
                        indexed,
                    )
                    .unwrap();
            }
        };
        record(&mut pass);
    } else {
        match (indexed, indirect) {
            (false, 0) => pass.draw(5..8, 9..10).unwrap(),
            (true, 0) => pass.draw_indexed(0..3, base, 9..10).unwrap(),
            (_, 1) => extras.draw_indirect(&mut pass, &args, 0, indexed).unwrap(),
            (_, 2) => {
                let stride = if indexed { 20 } else { 16 };
                counted::assert_contract(
                    &d,
                    &pipeline,
                    &args,
                    0,
                    20,
                    1,
                    stride,
                    indexed,
                    native,
                    upload_args,
                );
                extras
                    .multi_draw_count(&mut pass, &args, 0, &args, 20, 1, stride, indexed)
                    .unwrap()
            }
            (_, 3) => {
                let stride = if indexed { 24 } else { 20 };
                counted::assert_contract(
                    &d,
                    &pipeline,
                    &args,
                    0,
                    48,
                    2,
                    stride,
                    indexed,
                    native,
                    upload_args,
                );
                extras
                    .multi_draw_count(&mut pass, &args, 0, &args, 48, 2, stride, indexed)
                    .unwrap()
            }
            _ => unreachable!(),
        }
    }

    pass.finish().unwrap();
    e.transition_resources(&[barrier(
        render,
        copy,
        (ImageLayout::ColorAttachment, ImageLayout::CopySrc),
    )])
    .unwrap();
    for layer in 0..2 {
        e.texture_to_buffer(
            TextureRegion {
                texture: &color,
                mip: 0,
                origin: [0, 0, layer],
                extent: [16, 16, 1],
                aspect: TextureAspects::COLOR,
            },
            &dst,
            TexelCopyBufferLayout {
                offset: u64::from(layer) * 4096,
                bytes_per_row: 256,
                rows_per_image: 16,
            },
        )
        .unwrap();
    }
    let ticket = e.readback_buffer(&dst, 0..8192).unwrap();
    let id = PlanId {
        device: d.id(),
        ordinal: 755321,
    };
    // SAFETY: the one-step plan uses this device's graphics lane.
    let plan = unsafe {
        SubmissionPlan::from_compiled(
            id,
            Arc::from([StepDesc {
                lane,
                kind: StepKind::Commands,
                waits: vec![],
            }]),
        )
    };
    let step = plan.step(0);
    // SAFETY: the work is consumed once on its recording lane.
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
        SubmitOutcome::Rejected { error, .. }
        | SubmitOutcome::Indeterminate { error, .. }
        | SubmitOutcome::PartiallyAccepted { error, .. } => panic!("submission failed: {error:?}"),
    };
    block_on(d.wait_completion(&point)).unwrap();
    // SAFETY: the awaited completion point covers the readback.
    let bytes = unsafe { block_on(d.read_after(ticket, &point)).unwrap().bytes };
    let center = 8 * 256 + 8 * 4;
    let expected = if native {
        &[0, 0, 0, 255][..]
    } else if indirect == 3 || batch.is_some_and(|batch| !batch.counted) {
        &[5, 10, 0, 255][..]
    } else {
        &[5, 9, 0, 255][..]
    };
    assert_eq!(
        &bytes[center..center + 4],
        expected,
        "{} {} {} draw readback",
        if secondary { "secondary" } else { "primary" },
        if indexed { "indexed" } else { "nonindexed" },
        if native { "native-reference" } else { "WGSL" },
    );
}
