//! Stage-local CBV visibility and classic shader linkage in a DX12 PSO stream.

use super::*;

const STAGES: [ShaderStage; 3] = [
    ShaderStage::TessellationControl,
    ShaderStage::TessellationEvaluation,
    ShaderStage::Geometry,
];
const UNIFORM_STRIDE: u64 = 256;

#[test]
fn classic_stages_read_their_own_bindings_in_legacy_and_stream_psos() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let caps = device.capabilities();
    if !caps.geometry_shader || caps.max_tessellation_patch_control_points.is_none() {
        eprintln!("SKIP: DX12 classic shader stages unavailable");
        return;
    }
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let layout = |hidden| {
        let group = device
            .create_bind_group_layout(&BindGroupLayoutDesc {
                label: None,
                entries: STAGES
                    .into_iter()
                    .enumerate()
                    .map(|(i, stage)| BindGroupLayoutEntry {
                        binding: i as u32,
                        visibility: vec![if hidden == Some(stage) {
                            ShaderStage::Fragment
                        } else {
                            stage
                        }],
                        ty: BindingType::UniformBuffer {
                            dynamic_offset: false,
                            min_size: 16,
                        },
                        count: BindingCount::One,
                        partially_bound: false,
                        nonuniform_indexing: false,
                    })
                    .collect(),
            })
            .unwrap();
        let pipeline = device
            .create_pipeline_layout(&PipelineLayoutDesc {
                label: None,
                groups: &[&group],
                push_constants: &[],
            })
            .unwrap();
        (group, pipeline)
    };
    let (group_layout, pipeline_layout) = layout(None);
    let program = |name: &str, stage| PipelineStage {
        module: block(device.shader(ShaderDesc {
            label: None,
            format: ShaderFormat::Hlsl(60),
            bytes: Arc::from(&include_bytes!("../assets/classic_raster/stage_resources.hlsl")[..]),
            entries: vec![ShaderEntryPoint {
                name: name.into(),
                stage,
                workgroup_size: None,
            }],
            required_features: vec![],
        }))
        .unwrap(),
        entry: name.into(),
        constants: vec![],
    };
    let mut descriptor = RasterPipelineWithStagesDesc {
        raster: raster_desc(
            pipeline_layout,
            program("vs", ShaderStage::Vertex),
            program("ps", ShaderStage::Fragment),
            PrimitiveTopology::PatchList(3),
        ),
        geometry: Some(program("gs", ShaderStage::Geometry)),
        tessellation: Some(TessellationStages {
            control: program("hs", ShaderStage::TessellationControl),
            evaluation: program("ds", ShaderStage::TessellationEvaluation),
        }),
        dynamic_depth_bias: None,
        stencil_masks: None,
    };
    for stage in STAGES {
        let mut invalid = descriptor.clone();
        invalid.raster.layout = layout(Some(stage)).1;
        let support = device.raster_pipeline_with_stages_support(&invalid);
        let creation = block(device.raster_pipeline_with_stages(invalid));
        assert!(matches!(support, Err(Error::Shader(_))), "{stage:?}");
        assert!(matches!(creation, Err(Error::Shader(_))), "{stage:?}");
    }

    let run = |desc: &RasterPipelineWithStagesDesc<Dx12>, cases: &[(u64, f32)]| {
        device.raster_pipeline_with_stages_support(desc).unwrap();
        let pipeline = block(device.raster_pipeline_with_stages(desc.clone())).unwrap();
        for &(serial, factor) in cases {
            let mut encoder = device.encoder(lane).unwrap();
            let group = record_uniforms(&device, &mut encoder, &group_layout, [factor, 0.25, 0.75]);
            let bytes = draw_and_readback(
                &device,
                lane,
                &pipeline,
                encoder,
                Draw {
                    vertices: 3,
                    serial,
                    group: Some(&group),
                    multiview: desc.raster.multiview,
                },
            );
            for layer in 0..desc.raster.multiview.unwrap_or(1) as usize {
                let inside = pixel(&bytes, layer, 16, 20);
                assert_eq!(pixel(&bytes, layer, 0, 0), [0; 4]);
                if factor == 0.0 {
                    assert_eq!(inside, [0; 4]);
                } else {
                    assert!(inside[0] > 170, "layer={layer}, rgba={inside:?}");
                    assert_eq!(&inside[1..], &[64, 191, 255]);
                }
                println!(
                    "views={:?}, factor={factor}, layer={layer}, rgba={inside:?}",
                    desc.raster.multiview
                );
            }
        }
    };
    run(&descriptor, &[(74_910, 0.0), (74_911, 4.0)]);
    if !caps.multiview || caps.limits.max_multiview_views < 2 {
        eprintln!("SKIP: DX12 two-view PSO stream unavailable");
        return;
    }
    descriptor.raster.multiview = Some(2);
    run(&descriptor, &[(74_912, 0.0), (74_913, 4.0)]);
}

fn record_uniforms(
    device: &Device<Dx12>,
    encoder: &mut CommandEncoder<Dx12>,
    layout: &BindGroupLayout<Dx12>,
    values: [f32; 3],
) -> BindGroup<Dx12> {
    let size = UNIFORM_STRIDE * 3;
    let buffer = device
        .create_buffer(&BufferDesc {
            label: None,
            size,
            memory: MemoryClass::Device,
            usage: BufferUsage::UNIFORM | BufferUsage::COPY_DST,
        })
        .unwrap();
    let mut data = vec![0; size as usize];
    for (i, value) in values.into_iter().enumerate() {
        let start = i * UNIFORM_STRIDE as usize;
        data[start..start + 4].copy_from_slice(&value.to_le_bytes());
    }
    encoder.write_buffer(&buffer, 0, &data).unwrap();
    encoder
        .transition_resources(&[ResourceTransition::Buffer(BufferBarrier {
            target: BufferSlice {
                buffer: &buffer,
                range: 0..size,
            },
            usage: StateTransition {
                from: BufferUses {
                    stages: StageMask::EMPTY,
                    accesses: AccessMask::EMPTY,
                },
                to: BufferUses {
                    stages: StageMask::TESSELLATION_CONTROL
                        | StageMask::TESSELLATION_EVALUATION
                        | StageMask::GEOMETRY,
                    accesses: AccessMask::UNIFORM_READ,
                },
            },
            ownership: None,
        })])
        .unwrap();
    let entries = [0, 1, 2].map(|binding| {
        let offset = u64::from(binding) * UNIFORM_STRIDE;
        BindGroupEntry {
            binding,
            resource: BindingResource::Buffer {
                buffer: &buffer,
                range: offset..offset + UNIFORM_STRIDE,
            },
        }
    });
    device
        .create_bind_group(&BindGroupDesc {
            label: None,
            layout,
            entries: &entries,
        })
        .unwrap()
}
