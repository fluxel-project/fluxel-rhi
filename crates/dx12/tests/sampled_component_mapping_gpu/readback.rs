//! GPU-visible sampled color-component mappings.

use super::*;
use std::sync::Arc;

const PIXEL: [u8; 4] = [17, 49, 101, 199];
const OUTPUT_BYTES: u64 = 64;
const SHADER: &[u8] = br#"
@group(0) @binding(0) var image: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> output: array<vec4<u32>>;

@compute @workgroup_size(1)
fn main() {
    output[0] = vec4<u32>(round(textureLoad(image, vec2<i32>(0, 0), 0) * 255.0));
}
"#;

#[test]
fn sampled_component_mapping_reaches_compute_texture_load() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    if !device.capabilities().sampled_texture_component_mapping {
        eprintln!("SKIP: sampled texture component mapping is unavailable");
        return;
    }
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .expect("DX12 publishes a Direct lane")
        .id;
    let texture_desc = TextureDesc {
        label: Some("sampled-component-mapping".into()),
        dimension: TextureDimension::D2,
        extent: [1, 1, 1],
        array_layers: 1,
        format: TextureFormat::Rgba8Unorm,
        mip_levels: 1,
        samples: 1,
        usage: TextureUsage::COPY_DST | TextureUsage::TEXTURE_BINDING,
        view_formats: vec![],
    };
    assert!(matches!(
        device.texture_support(&texture_desc),
        Support::Supported(_)
    ));
    let texture = device.create_texture(&texture_desc).unwrap();
    let view_desc = TextureViewDesc {
        format: TextureFormat::Rgba8Unorm,
        dimension: TextureViewDimension::D2,
        aspects: TextureAspects::COLOR,
        mips: 0..1,
        layers: 0..1,
    };
    let default_view = device.create_view(&texture, &view_desc).unwrap();
    let identity = TextureComponentMapping::IDENTITY;
    let reorder = TextureComponentMapping([
        TextureComponent::Blue,
        TextureComponent::Green,
        TextureComponent::Red,
        TextureComponent::Alpha,
    ]);
    let constants = TextureComponentMapping([
        TextureComponent::Zero,
        TextureComponent::One,
        TextureComponent::Blue,
        TextureComponent::Red,
    ]);
    for mapping in [identity, reorder, constants] {
        device
            .sampled_texture_view_support(&texture, &view_desc, mapping)
            .unwrap();
    }
    let mapped_identity = device
        .create_sampled_texture_view(&texture, &view_desc, identity)
        .unwrap();
    let reordered = device
        .create_sampled_texture_view(&texture, &view_desc, reorder)
        .unwrap();
    let zero_one = device
        .create_sampled_texture_view(&texture, &view_desc, constants)
        .unwrap();

    let shader = block(device.shader(ShaderDesc {
        label: Some("sampled-component-mapping".into()),
        format: ShaderFormat::Wgsl,
        bytes: Arc::from(SHADER),
        entries: vec![ShaderEntryPoint {
            name: "main".into(),
            stage: ShaderStage::Compute,
            workgroup_size: Some([1, 1, 1]),
        }],
        required_features: vec![],
    }))
    .unwrap();
    let layout = device
        .create_bind_group_layout(&BindGroupLayoutDesc {
            label: None,
            entries: vec![
                layout_entry(
                    0,
                    BindingType::SampledTexture {
                        sample: TextureSampleType::UnfilterableFloat,
                        dimension: TextureViewDimension::D2,
                        multisampled: false,
                    },
                ),
                layout_entry(
                    1,
                    BindingType::StorageBuffer {
                        dynamic_offset: false,
                        min_size: 16,
                        access: StorageAccess::ReadWrite,
                    },
                ),
            ],
        })
        .unwrap();
    let pipeline_layout = device
        .create_pipeline_layout(&PipelineLayoutDesc {
            label: None,
            groups: &[&layout],
            push_constants: &[],
        })
        .unwrap();
    let pipeline = block(
        device
            .compute()
            .unwrap()
            .create_pipeline(ComputePipelineDesc {
                label: None,
                layout: pipeline_layout,
                compute: PipelineStage {
                    module: shader,
                    entry: "main".into(),
                    constants: vec![],
                },
                cache: None,
                required_subgroup_size: None,
            }),
    )
    .unwrap();
    let output = device
        .create_buffer(&BufferDesc {
            label: Some("sampled-component-output".into()),
            size: OUTPUT_BYTES,
            usage: BufferUsage::STORAGE | BufferUsage::COPY_SRC,
            memory: MemoryClass::Device,
        })
        .unwrap();
    let groups = [
        group(&device, &layout, &default_view, &output, 0),
        group(&device, &layout, &mapped_identity, &output, 16),
        group(&device, &layout, &reordered, &output, 32),
        group(&device, &layout, &zero_one, &output, 48),
    ];

    let mut encoder = device.encoder(lane).unwrap();
    encoder
        .write_texture(
            TextureRegion {
                texture: &texture,
                mip: 0,
                origin: [0, 0, 0],
                extent: [1, 1, 1],
                aspect: TextureAspects::COLOR,
            },
            TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: 4,
                rows_per_image: 1,
            },
            &PIXEL,
        )
        .unwrap();
    encoder
        .transition_resources(&[
            ResourceTransition::Texture(TextureBarrier {
                target: Subresources {
                    texture: &texture,
                    aspects: TextureAspects::COLOR,
                    mips: 0..1,
                    layers: 0..1,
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
            buffer_barrier(
                &output,
                BufferUses {
                    stages: StageMask::EMPTY,
                    accesses: AccessMask::EMPTY,
                },
                BufferUses {
                    stages: StageMask::COMPUTE,
                    accesses: AccessMask::SHADER_WRITE,
                },
            ),
        ])
        .unwrap();
    let compute = device.compute().unwrap();
    let mut pass = compute.begin(&mut encoder).unwrap();
    pass.set_pipeline(&pipeline).unwrap();
    for group in &groups {
        pass.set_bind_group(0, group, &[]).unwrap();
        pass.dispatch([1, 1, 1]).unwrap();
    }
    pass.finish().unwrap();
    encoder
        .transition_resources(&[buffer_barrier(
            &output,
            BufferUses {
                stages: StageMask::COMPUTE,
                accesses: AccessMask::SHADER_WRITE,
            },
            BufferUses {
                stages: StageMask::COPY,
                accesses: AccessMask::COPY_READ,
            },
        )])
        .unwrap();
    let ticket = encoder.readback_buffer(&output, 0..OUTPUT_BYTES).unwrap();
    let point = submit(&device, lane, encoder.finish().unwrap());
    block(device.wait_completion(&point)).unwrap();
    // SAFETY: this completion covers all texture loads and the output readback.
    let bytes = unsafe { block(device.read_after(ticket, &point)) }
        .unwrap()
        .bytes;
    let actual = std::array::from_fn::<[u32; 4], 4, _>(|slot| {
        std::array::from_fn(|component| {
            let offset = slot * 16 + component * 4;
            u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
        })
    });
    assert_eq!(
        actual,
        [
            [17, 49, 101, 199],
            [17, 49, 101, 199],
            [101, 49, 17, 199],
            [0, 255, 101, 17],
        ]
    );
    println!("sampled RGBA8 identity, component reorder, zero, and one mappings read back exactly");
}

fn layout_entry(binding: u32, ty: BindingType) -> BindGroupLayoutEntry {
    BindGroupLayoutEntry {
        binding,
        visibility: vec![ShaderStage::Compute],
        ty,
        count: BindingCount::One,
        partially_bound: false,
        nonuniform_indexing: false,
    }
}

fn group(
    device: &Device<Dx12>,
    layout: &BindGroupLayout<Dx12>,
    view: &TextureView<Dx12>,
    output: &Buffer<Dx12>,
    offset: u64,
) -> BindGroup<Dx12> {
    device
        .create_bind_group(&BindGroupDesc {
            label: None,
            layout,
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::TextureView(view),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::StorageBufferView {
                        buffer: output,
                        range: offset..offset + 16,
                        view: StorageBufferView::Raw,
                    },
                },
            ],
        })
        .unwrap()
}

fn buffer_barrier<'a>(
    buffer: &'a Buffer<Dx12>,
    from: BufferUses,
    to: BufferUses,
) -> ResourceTransition<'a, Dx12> {
    ResourceTransition::Buffer(BufferBarrier {
        target: BufferSlice {
            buffer,
            range: 0..OUTPUT_BYTES,
        },
        usage: StateTransition { from, to },
        ownership: None,
    })
}
