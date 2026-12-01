//! Headless real-device coverage for standard WGSL immediate data on Vulkan.
#![cfg(feature = "hardware-tests")]

#[path = "wgsl_immediate_gpu/fixture.rs"]
mod fixture;
#[path = "support/mod.rs"]
mod support;

use fixture::*;
use fluxel_rhi_core::api::*;
use std::sync::Arc;
use support::block;

const NESTED_MATRIX: &[u8] = br#"
struct Inner { weight: f32, pair: vec2<u32>, }
struct Data { transform: mat3x2<f32>, inner: Inner, tail: u32, }
var<immediate> data: Data;
@group(0) @binding(0) var<storage, read_write> output: array<u32, 4>;
@compute @workgroup_size(1) fn main() {
  output[0] = bitcast<u32>(data.transform[2][1]);
  output[1] = bitcast<u32>(data.inner.weight);
  output[2] = data.inner.pair.y;
  output[3] = data.tail;
}
"#;

const DISJOINT_ENTRIES: &[u8] = br#"
var<immediate> first_value: u32;
var<immediate> second_value: u32;
@group(0) @binding(0) var<storage, read_write> output: array<u32, 2>;
@compute @workgroup_size(1) fn first() { output[0] = first_value; }
@compute @workgroup_size(1) fn second() { output[1] = second_value; }
"#;

const VERTEX: &[u8] = br#"
var<immediate> red: u32;
struct Output { @builtin(position) position: vec4<f32>, @location(0) color: f32, }
@vertex fn main(@builtin(vertex_index) index: u32) -> Output {
  let p = array<vec2<f32>, 3>(vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
  var out: Output;
  out.position = vec4(p[index], 0.0, 1.0);
  out.color = f32(red) / 255.0;
  return out;
}
"#;

const FRAGMENT: &[u8] = br#"
struct Channels { blue: u32, unused: u32, transform: mat2x2<f32>, }
var<immediate> channels: Channels;
@fragment fn main(@location(0) red: f32) -> @location(0) vec4<f32> {
  return vec4(red, channels.transform[1][1] / 255.0, f32(channels.blue) / 255.0, 1.0);
}
"#;

#[test]
fn standard_immediate_nested_matrix_and_disjoint_entries_read_back() {
    let device = device_or_skip();
    let Some(device) = device else { return };
    let lane = graphics_lane(&device);
    let output = storage_buffer(&device, 16);
    let readback = readback_buffer(&device, 16);
    let group_layout = storage_layout(&device, 16);
    let group = storage_group(&device, &group_layout, &output, 16);
    let layout = device
        .create_pipeline_layout(&PipelineLayoutDesc {
            label: None,
            groups: &[&group_layout],
            push_constants: &[
                PushConstantRange {
                    stages: vec![ShaderStage::Compute],
                    range: 0..28,
                },
                PushConstantRange {
                    stages: vec![ShaderStage::Compute],
                    range: 32..44,
                },
            ],
        })
        .unwrap();
    let pipeline = compute_pipeline(
        &device,
        &layout,
        shader(&device, NESTED_MATRIX, "main").unwrap(),
        "main",
    )
    .unwrap();

    let mut encoder = device.encoder(lane).unwrap();
    transition_buffer(
        &mut encoder,
        &output,
        16,
        BufferUses {
            stages: StageMask::EMPTY,
            accesses: AccessMask::EMPTY,
        },
        compute_write(),
    );
    {
        let mut pass = device.compute().unwrap().begin(&mut encoder).unwrap();
        pass.set_pipeline(&pipeline).unwrap();
        pass.set_bind_group(0, &group, &[]).unwrap();
        // WGSL offsets: matrix columns 0, 8, 16; inner members 24 and 32;
        // the tail follows at 40. Each update is an explicit DWORD write.
        pass.push_constants(0, &[0; 28]).unwrap();
        pass.push_constants(32, &[0; 12]).unwrap();
        pass.push_constants(20, &6.25f32.to_ne_bytes()).unwrap();
        pass.push_constants(24, &3.5f32.to_ne_bytes()).unwrap();
        pass.push_constants(36, &0x1122_3344u32.to_ne_bytes())
            .unwrap();
        pass.push_constants(40, &0x5566_7788u32.to_ne_bytes())
            .unwrap();
        pass.dispatch([1, 1, 1]).unwrap();
        pass.finish().unwrap();
    }
    transition_buffer(&mut encoder, &output, 16, compute_write(), copy_read());
    encoder.copy_buffer(&output, 0, &readback, 0, 16).unwrap();
    let ticket = encoder.readback_buffer(&readback, 0..16).unwrap();
    let point = submit(&device, lane, encoder.finish().unwrap(), 798_801);
    block(device.wait_completion(&point)).unwrap();
    // SAFETY: `point` covers the submission containing this ticket.
    let bytes = unsafe { block(device.read_after(ticket, &point)).unwrap().bytes };
    let words: Vec<_> = bytes[..16]
        .chunks_exact(4)
        .map(|x| u32::from_ne_bytes(x.try_into().unwrap()))
        .collect();
    assert_eq!(
        words,
        vec![
            6.25f32.to_bits(),
            3.5f32.to_bits(),
            0x1122_3344,
            0x5566_7788
        ]
    );
    eprintln!("Vulkan immediate matrix and nested fields: {words:x?}");

    // The module declares two immediate globals, but each selected entry uses
    // exactly one. The same public push-constant range is updated separately
    // before each dispatch, proving selection does not merge their values.
    let two_group_layout = storage_layout(&device, 8);
    let two_layout = compute_layout(&device, &two_group_layout, 0..4).unwrap();
    let module = block(
        device.shader(ShaderDesc {
            label: None,
            format: ShaderFormat::Wgsl,
            bytes: Arc::from(DISJOINT_ENTRIES),
            entries: ["first", "second"]
                .into_iter()
                .map(|name| ShaderEntryPoint {
                    name: name.into(),
                    stage: ShaderStage::Compute,
                    workgroup_size: Some([1, 1, 1]),
                })
                .collect(),
            required_features: vec![SHADER_FEATURE_IMMEDIATE_DATA.into()],
        }),
    )
    .unwrap();
    let first = compute_pipeline(&device, &two_layout, module.clone(), "first").unwrap();
    let second = compute_pipeline(&device, &two_layout, module, "second").unwrap();
    let output = storage_buffer(&device, 8);
    let readback = readback_buffer(&device, 8);
    let group = storage_group(&device, &two_group_layout, &output, 8);
    let mut encoder = device.encoder(lane).unwrap();
    transition_buffer(
        &mut encoder,
        &output,
        8,
        BufferUses {
            stages: StageMask::EMPTY,
            accesses: AccessMask::EMPTY,
        },
        compute_write(),
    );
    {
        let mut pass = device.compute().unwrap().begin(&mut encoder).unwrap();
        pass.set_pipeline(&first).unwrap();
        pass.set_bind_group(0, &group, &[]).unwrap();
        pass.push_constants(0, &17u32.to_ne_bytes()).unwrap();
        pass.dispatch([1, 1, 1]).unwrap();
        pass.finish().unwrap();
    }
    transition_buffer(&mut encoder, &output, 8, compute_write(), compute_write());
    {
        let mut pass = device.compute().unwrap().begin(&mut encoder).unwrap();
        pass.set_pipeline(&second).unwrap();
        pass.set_bind_group(0, &group, &[]).unwrap();
        pass.push_constants(0, &93u32.to_ne_bytes()).unwrap();
        pass.dispatch([1, 1, 1]).unwrap();
        pass.finish().unwrap();
    }
    transition_buffer(&mut encoder, &output, 8, compute_write(), copy_read());
    encoder.copy_buffer(&output, 0, &readback, 0, 8).unwrap();
    let ticket = encoder.readback_buffer(&readback, 0..8).unwrap();
    let point = submit(&device, lane, encoder.finish().unwrap(), 798_802);
    block(device.wait_completion(&point)).unwrap();
    // SAFETY: `point` covers the submission containing this ticket.
    let bytes = unsafe { block(device.read_after(ticket, &point)).unwrap().bytes };
    assert_eq!(&bytes[..8], &[17, 0, 0, 0, 93, 0, 0, 0]);
    eprintln!("Vulkan disjoint immediate entries: [17, 93]");
}

#[test]
fn standard_half_immediate_reads_nested_matrix() {
    let Some(device) = device_or_skip() else {
        return;
    };
    if !device.capabilities().shader_f16 {
        eprintln!("SKIP: Vulkan f16 arithmetic unavailable");
        return;
    }
    let mut desc = shader_descriptor(
        br#"
enable f16;
struct Matrix { value: mat2x2<f16>, }
struct Data { pair: vec2<f16>, matrix: Matrix, }
var<immediate> data: Data;
@group(0) @binding(0) var<storage, read_write> output: array<u32, 2>;
@compute @workgroup_size(1) fn main() {
  output[0] = bitcast<u32>(f32(data.pair.y + data.matrix.value[1][0]));
  output[1] = bitcast<u32>(f32(data.matrix.value[0][1]));
}
"#,
        "main",
        ShaderStage::Compute,
    );
    desc.required_features.push(SHADER_FEATURE_F16.into());
    let shader = block(device.shader(desc)).unwrap();
    let group_layout = storage_layout(&device, 8);
    let layout = compute_layout(&device, &group_layout, 0..12).unwrap();
    let pipeline = match compute_pipeline(&device, &layout, shader, "main") {
        Ok(pipeline) => pipeline,
        Err(Error::Unsupported("Vulkan storagePushConstant16")) => {
            eprintln!("SKIP: Vulkan f16 immediate storage unavailable");
            return;
        }
        Err(error) => panic!("Vulkan half immediate pipeline: {error:?}"),
    };
    let output = storage_buffer(&device, 8);
    let readback = readback_buffer(&device, 8);
    let group = storage_group(&device, &group_layout, &output, 8);
    let lane = graphics_lane(&device);
    let mut encoder = device.encoder(lane).unwrap();
    let empty = BufferUses {
        stages: StageMask::EMPTY,
        accesses: AccessMask::EMPTY,
    };
    transition_buffer(&mut encoder, &output, 8, empty, compute_write());
    let mut pass = device.compute().unwrap().begin(&mut encoder).unwrap();
    pass.set_pipeline(&pipeline).unwrap();
    pass.set_bind_group(0, &group, &[]).unwrap();
    let bytes: Vec<_> = [0x4800_4700u32, 0x4000_3c00, 0x4400_4200]
        .into_iter()
        .flat_map(u32::to_ne_bytes)
        .collect();
    pass.push_constants(0, &bytes).unwrap();
    pass.dispatch([1, 1, 1]).unwrap();
    pass.finish().unwrap();
    transition_buffer(&mut encoder, &output, 8, compute_write(), copy_read());
    encoder.copy_buffer(&output, 0, &readback, 0, 8).unwrap();
    let ticket = encoder.readback_buffer(&readback, 0..8).unwrap();
    let point = submit(&device, lane, encoder.finish().unwrap(), 798_804);
    block(device.wait_completion(&point)).unwrap();
    // SAFETY: `point` covers the copy into this readback ticket.
    let bytes = unsafe { block(device.read_after(ticket, &point)).unwrap().bytes };
    assert_eq!(&bytes[..4], &11.0f32.to_ne_bytes());
    assert_eq!(&bytes[4..8], &2.0f32.to_ne_bytes());
    eprintln!("Vulkan nested f16 immediate: [11.0, 2.0]");
}

#[test]
fn standard_immediate_rejects_invalid_types_gates_and_ranges() {
    let device = device_or_skip();
    let Some(device) = device else { return };
    for source in [
        b"var<immediate> data: array<u32, 2>; @compute @workgroup_size(1) fn main() {}".as_slice(),
        b"struct Bad { values: array<u32, 2>, } var<immediate> data: Bad; @compute @workgroup_size(1) fn main() {}".as_slice(),
        b"struct Inner { values: array<u32, 2>, } struct Bad { inner: Inner, } var<immediate> data: Bad; @compute @workgroup_size(1) fn main() {}".as_slice(),
    ] {
        assert!(matches!(shader(&device, source, "main"), Err(Error::Shader(_))));
    }
    let ungated = block(device.shader(ShaderDesc {
        label: None,
        format: ShaderFormat::Wgsl,
        bytes: Arc::from(
            b"var<immediate> value: u32; @compute @workgroup_size(1) fn main() {}".as_slice(),
        ),
        entries: vec![ShaderEntryPoint {
            name: "main".into(),
            stage: ShaderStage::Compute,
            workgroup_size: Some([1, 1, 1]),
        }],
        required_features: vec![],
    }));
    assert!(matches!(
        ungated,
        Err(Error::Unsupported(_)) | Err(Error::Shader(_))
    ));

    let group = storage_layout(&device, 16);
    let legal = shader(&device, NESTED_MATRIX, "main").unwrap();
    let insufficient = compute_layout(&device, &group, 0..4).unwrap();
    assert!(matches!(
        compute_pipeline(&device, &insufficient, legal, "main"),
        Err(Error::Shader(_))
    ));

    let exactly_64 = b"struct Full { a0:u32,a1:u32,a2:u32,a3:u32,a4:u32,a5:u32,a6:u32,a7:u32,a8:u32,a9:u32,a10:u32,a11:u32,a12:u32,a13:u32,a14:u32,a15:u32, } var<immediate> data: Full; @group(0) @binding(0) var<storage, read_write> output: array<u32, 1>; @compute @workgroup_size(1) fn main() { output[0] = data.a15; }";
    let full = shader(&device, exactly_64, "main").unwrap();
    let full_layout = compute_layout(&device, &group, 0..64).unwrap();
    assert!(compute_pipeline(&device, &full_layout, full, "main").is_ok());
    assert!(matches!(shader(&device, b"struct TooLarge { a0:u32,a1:u32,a2:u32,a3:u32,a4:u32,a5:u32,a6:u32,a7:u32,a8:u32,a9:u32,a10:u32,a11:u32,a12:u32,a13:u32,a14:u32,a15:u32,a16:u32, } var<immediate> data: TooLarge; @compute @workgroup_size(1) fn main() {}", "main"), Err(Error::InvalidRange)));
}

#[test]
fn standard_immediate_raster_updates_are_stage_specific() {
    let device = device_or_skip();
    let Some(device) = device else { return };
    let lane = graphics_lane(&device);
    let layout = device
        .create_pipeline_layout(&PipelineLayoutDesc {
            label: None,
            groups: &[],
            push_constants: &[
                PushConstantRange {
                    stages: vec![ShaderStage::Vertex],
                    range: 0..4,
                },
                PushConstantRange {
                    stages: vec![ShaderStage::Fragment],
                    range: 0..24,
                },
            ],
        })
        .unwrap();
    let pipeline = block(device.raster_pipeline(RasterPipelineDesc {
        label: None,
        layout,
        vertex: PipelineStage {
            module: shader_stage(&device, VERTEX, "main", ShaderStage::Vertex).unwrap(),
            entry: "main".into(),
            constants: vec![],
        },
        fragment: Some(PipelineStage {
            module: shader_stage(&device, FRAGMENT, "main", ShaderStage::Fragment).unwrap(),
            entry: "main".into(),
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
    let texture = device
        .create_texture(&TextureDesc {
            label: None,
            dimension: TextureDimension::D2,
            extent: [1, 1, 1],
            array_layers: 1,
            format: TextureFormat::Rgba8Unorm,
            mip_levels: 1,
            samples: 1,
            usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::COPY_SRC,
            view_formats: vec![],
        })
        .unwrap();
    let view = device
        .create_view(
            &texture,
            &TextureViewDesc {
                format: TextureFormat::Rgba8Unorm,
                dimension: TextureViewDimension::D2,
                aspects: TextureAspects::COLOR,
                mips: 0..1,
                layers: 0..1,
            },
        )
        .unwrap();
    let readback = readback_buffer(&device, 256);
    let mut encoder = device.encoder(lane).unwrap();
    texture_transition(
        &mut encoder,
        &texture,
        TextureUses {
            stages: StageMask::EMPTY,
            accesses: AccessMask::EMPTY,
        },
        TextureUses {
            stages: StageMask::COLOR_OUTPUT,
            accesses: AccessMask::COLOR_WRITE,
        },
        ImageLayout::Undefined,
        ImageLayout::ColorAttachment,
    );
    let colors = [Some(ColorAttachment {
        view: AttachmentView::Texture(&view),
        resolve_target: None,
        load: LoadOp::Clear(ClearColor::Float([0.0; 4])),
        store: StoreOp::Store,
    })];
    let mut pass = encoder
        .begin_raster(&RasterPassDesc {
            label: None,
            colors: &colors,
            depth_stencil: None,
            render_area: Rect {
                x: 0,
                y: 0,
                width: 1,
                height: 1,
            },
            multiview_mask: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            secondary_inheritance: None,
        })
        .unwrap();
    pass.set_pipeline(&pipeline).unwrap();
    pass.viewport(Viewport {
        x: 0.0,
        y: 0.0,
        width: 1.0,
        height: 1.0,
        min_depth: 0.0,
        max_depth: 1.0,
    })
    .unwrap();
    pass.scissor(Rect {
        x: 0,
        y: 0,
        width: 1,
        height: 1,
    })
    .unwrap();
    let extras = device.raster_extras().unwrap();
    extras
        .push_constants(&mut pass, StageMask::VERTEX, 0, &17u32.to_ne_bytes())
        .unwrap();
    extras
        .push_constants(&mut pass, StageMask::FRAGMENT, 0, &187u32.to_ne_bytes())
        .unwrap();
    extras
        .push_constants(&mut pass, StageMask::FRAGMENT, 20, &93f32.to_ne_bytes())
        .unwrap();
    pass.draw(0..3, 0..1).unwrap();
    pass.finish().unwrap();
    texture_transition(
        &mut encoder,
        &texture,
        TextureUses {
            stages: StageMask::COLOR_OUTPUT,
            accesses: AccessMask::COLOR_WRITE,
        },
        TextureUses {
            stages: StageMask::COPY,
            accesses: AccessMask::COPY_READ,
        },
        ImageLayout::ColorAttachment,
        ImageLayout::CopySrc,
    );
    encoder
        .texture_to_buffer(
            TextureRegion {
                texture: &texture,
                mip: 0,
                origin: [0, 0, 0],
                extent: [1, 1, 1],
                aspect: TextureAspects::COLOR,
            },
            &readback,
            TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: 256,
                rows_per_image: 1,
            },
        )
        .unwrap();
    let ticket = encoder.readback_buffer(&readback, 0..256).unwrap();
    let point = submit(&device, lane, encoder.finish().unwrap(), 798_803);
    block(device.wait_completion(&point)).unwrap();
    // SAFETY: `point` covers the submission containing this ticket.
    let bytes = unsafe { block(device.read_after(ticket, &point)).unwrap().bytes };
    assert_eq!(&bytes[..4], &[17, 93, 187, 255]);
    eprintln!("Vulkan stage-specific immediate RGBA8: {:?}", &bytes[..4]);
}
