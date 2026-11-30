//! Real execution of explicit DX12 register maps with source and stripped DXIL.
#![cfg(all(windows, feature = "hardware-tests"))]

use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::{Dx12, Dx12Instance};
use std::sync::Arc;

#[path = "support/single_submission.rs"]
mod single_submission;
#[path = "support/mod.rs"]
mod support;
use support::block;

const FIRST: u32 = 2;
const SECOND: u32 = 4;
const COLORS: u32 = 8;
const SAMPLER: u32 = 10;
const OUTPUT: u32 = 12;
const INDEPENDENT: u32 = 3;
const PIXEL_FORMAT: TextureFormat = TextureFormat::Rgba8Unorm;
const OUTPUT_SIZE: u64 = 20;
const ALIGNED_OFFSET: u32 = 256;

#[test]
fn explicit_layout_maps_execute_and_cache_separately() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    assert!(device.capabilities().native_binding_registers);
    let groups = bind_group_layouts(&device);
    let desc = PipelineLayoutDesc {
        label: None,
        groups: &[&groups[0], &groups[1]],
        push_constants: &[],
    };
    let create_layout = |first, second, colors| {
        let registers = [
            register(0, FIRST, first),
            register(0, SECOND, second),
            register(0, COLORS, colors),
            register(0, SAMPLER, 5),
            register(0, OUTPUT, 5),
            register(1, INDEPENDENT, 5),
        ];
        device
            .pipeline_layout_native_register_support(&desc, &registers)
            .unwrap();
        let layout = device
            .create_pipeline_layout_with_native_registers(&desc, &registers)
            .unwrap();
        assert_eq!(
            layout.description().unwrap().native_binding_registers,
            registers
        );
        assert_eq!(layout.bind_group_layout(0).unwrap().entries().len(), 5);
        assert_eq!(
            layout.bind_group_layout(1).unwrap().entries()[0].binding,
            INDEPENDENT
        );
        layout
    };
    let normal = create_layout(5, 6, 5);
    let swapped = create_layout(6, 5, 5);
    let uncovered = create_layout(5, 6, 6);
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;

    for (format, bytes) in [
        (
            ShaderFormat::Hlsl(60),
            include_bytes!("assets/native_registers/mapping.hlsl").as_slice(),
        ),
        (
            ShaderFormat::Dxil,
            include_bytes!("assets/native_registers/mapping.dxil").as_slice(),
        ),
    ] {
        let shader = block(device.shader(ShaderDesc {
            label: None,
            format,
            bytes: Arc::from(bytes),
            entries: vec![ShaderEntryPoint {
                name: "main".into(),
                stage: ShaderStage::Compute,
                workgroup_size: Some([1, 1, 1]),
            }],
            required_features: vec![],
        }))
        .unwrap();
        let compute = device.compute().unwrap();
        let cache = device.create_pipeline_cache(None).unwrap();
        let pipeline =
            |layout: &PipelineLayout<Dx12>, cache: &PipelineCache<Dx12>| ComputePipelineDesc {
                label: None,
                layout: layout.clone(),
                compute: PipelineStage {
                    module: shader.clone(),
                    entry: "main".into(),
                    constants: vec![],
                },
                required_subgroup_size: None,
                cache: Some(cache.clone()),
            };
        let a = block(compute.create_pipeline(pipeline(&normal, &cache))).unwrap();
        let after_a = device.serialize_pipeline_cache(&cache).unwrap();
        assert_eq!(cache_count(&after_a), 1);
        let rejected = pipeline(&uncovered, &cache);
        let assert_uncovered = |result: Result<()>| {
            assert!(
                matches!(
                    &result,
                    Err(Error::Shader(message))
                        if message == "DX12 native register range 5..7 in space 0, class 1 is not fully mapped"
                ),
                "{format:?}: {result:?}"
            );
        };
        let supported = compute.pipeline_support(&rejected);
        if format == ShaderFormat::Dxil {
            assert_uncovered(supported);
        } else {
            // Source support is a descriptor query. Creation checks DXC's PSV.
            supported.unwrap();
        }
        assert_uncovered(block(compute.create_pipeline(rejected)).map(drop));
        assert_eq!(device.serialize_pipeline_cache(&cache).unwrap(), after_a);

        let restored = device.create_pipeline_cache(Some(&after_a)).unwrap();
        let b = block(compute.create_pipeline(pipeline(&swapped, &restored))).unwrap();
        let after_b = device.serialize_pipeline_cache(&restored).unwrap();
        assert_eq!(cache_count(&after_b), 2);
        let reloaded = device.create_pipeline_cache(Some(&after_b)).unwrap();
        let reloaded_a = block(compute.create_pipeline(pipeline(&normal, &reloaded))).unwrap();
        let reloaded_b = block(compute.create_pipeline(pipeline(&swapped, &reloaded))).unwrap();
        assert_eq!(
            cache_count(&device.serialize_pipeline_cache(&reloaded).unwrap()),
            2
        );

        for (program, expected) in [
            (a, [73, 41, 17, 29, 101]),
            (b, [41, 73, 17, 29, 101]),
            (reloaded_a, [73, 41, 17, 29, 101]),
            (reloaded_b, [41, 73, 17, 29, 101]),
        ] {
            let readback = dispatch(&device, lane, &groups, &program);
            assert_eq!(readback, expected, "{format:?}");
        }
        println!(
            "{format:?}: both maps and both cache reloads produced distinct expected readbacks"
        );
    }
}

fn register(group: u32, binding: u32, register: u32) -> NativeBindingRegister {
    NativeBindingRegister {
        group,
        binding,
        register,
    }
}

fn cache_count(bytes: &[u8]) -> u32 {
    // DX12's serialized PSO format starts with the version tag and entry count.
    assert_eq!(&bytes[..8], b"FXD12PC1");
    u32::from_le_bytes(bytes[8..12].try_into().unwrap())
}

fn bind_group_layouts(device: &Device<Dx12>) -> [BindGroupLayout<Dx12>; 2] {
    let entry = |binding, ty, count| BindGroupLayoutEntry {
        binding,
        visibility: vec![ShaderStage::Compute],
        ty,
        count,
        partially_bound: false,
        nonuniform_indexing: false,
    };
    let uniform = |dynamic_offset| BindingType::UniformBuffer {
        dynamic_offset,
        min_size: 16,
    };
    let storage = |min_size, access| BindingType::StorageBuffer {
        dynamic_offset: false,
        min_size,
        access,
    };
    let one = BindingCount::One;
    [
        vec![
            entry(FIRST, uniform(true), one),
            entry(SECOND, uniform(false), one),
            entry(
                COLORS,
                BindingType::SampledTexture {
                    sample: TextureSampleType::Float,
                    dimension: TextureViewDimension::D2,
                    multisampled: false,
                },
                BindingCount::Fixed(2),
            ),
            entry(
                SAMPLER,
                BindingType::Sampler {
                    filtering: true,
                    comparison: false,
                },
                one,
            ),
            entry(OUTPUT, storage(OUTPUT_SIZE, StorageAccess::ReadWrite), one),
        ],
        vec![entry(INDEPENDENT, storage(4, StorageAccess::Read), one)],
    ]
    .map(|entries| {
        device
            .create_bind_group_layout(&BindGroupLayoutDesc {
                label: None,
                entries,
            })
            .unwrap()
    })
}

fn dispatch(
    device: &Device<Dx12>,
    lane: LaneId,
    layouts: &[BindGroupLayout<Dx12>; 2],
    pipeline: &ComputePipeline<Dx12>,
) -> [u32; 5] {
    let buffer = |size, usage| {
        device
            .create_buffer(&BufferDesc {
                label: None,
                size,
                usage,
                memory: MemoryClass::Device,
            })
            .unwrap()
    };
    let uniform = buffer(512, BufferUsage::UNIFORM | BufferUsage::COPY_DST);
    let independent = buffer(4, BufferUsage::STORAGE | BufferUsage::COPY_DST);
    let output = buffer(OUTPUT_SIZE, BufferUsage::STORAGE | BufferUsage::COPY_SRC);
    let colors = [(); 2].map(|()| {
        device
            .create_texture(&TextureDesc {
                label: None,
                dimension: TextureDimension::D2,
                extent: [1, 1, 1],
                array_layers: 1,
                format: PIXEL_FORMAT,
                mip_levels: 1,
                samples: 1,
                usage: TextureUsage::COPY_DST | TextureUsage::TEXTURE_BINDING,
                view_formats: vec![],
            })
            .unwrap()
    });
    let views = [&colors[0], &colors[1]].map(|texture| {
        device
            .create_view(
                texture,
                &TextureViewDesc {
                    format: PIXEL_FORMAT,
                    dimension: TextureViewDimension::D2,
                    aspects: TextureAspects::COLOR,
                    mips: 0..1,
                    layers: 0..1,
                },
            )
            .unwrap()
    });
    let sampler = device
        .create_sampler(&SamplerDesc {
            label: None,
            address: [AddressMode::ClampToEdge; 3],
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            mip_filter: FilterMode::Linear,
            lod: 0.0..1.0,
            anisotropy: 1,
            compare: None,
            border: None,
        })
        .unwrap();
    let create_group = |index: usize, entries: &[BindGroupEntry<'_, Dx12>]| {
        device
            .create_bind_group(&BindGroupDesc {
                label: None,
                layout: &layouts[index],
                entries,
            })
            .unwrap()
    };
    let group0 = create_group(
        0,
        &[
            BindGroupEntry {
                binding: FIRST,
                resource: BindingResource::Buffer {
                    buffer: &uniform,
                    range: 0..256,
                },
            },
            BindGroupEntry {
                binding: SECOND,
                resource: BindingResource::Buffer {
                    buffer: &uniform,
                    range: 0..256,
                },
            },
            BindGroupEntry {
                binding: COLORS,
                resource: BindingResource::Array(
                    views
                        .iter()
                        .map(|view| Some(BindingResource::TextureView(view)))
                        .collect(),
                ),
            },
            BindGroupEntry {
                binding: SAMPLER,
                resource: BindingResource::Sampler(&sampler),
            },
            storage_entry(OUTPUT, &output, OUTPUT_SIZE),
        ],
    );
    let group1 = create_group(1, &[storage_entry(INDEPENDENT, &independent, 4)]);

    let mut encoder = device.encoder(lane).unwrap();
    let mut uniform_bytes = [0u8; 512];
    uniform_bytes[..4].copy_from_slice(&41u32.to_le_bytes());
    uniform_bytes[256..260].copy_from_slice(&73u32.to_le_bytes());
    encoder.write_buffer(&uniform, 0, &uniform_bytes).unwrap();
    encoder
        .write_buffer(&independent, 0, &101u32.to_le_bytes())
        .unwrap();
    for (texture, rgba) in colors.iter().zip([[17, 0, 0, 255], [0, 29, 0, 255]]) {
        encoder
            .write_texture(
                TextureRegion {
                    texture,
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
                &rgba,
            )
            .unwrap();
    }
    let empty = BufferUses {
        stages: StageMask::EMPTY,
        accesses: AccessMask::EMPTY,
    };
    let compute = |accesses| BufferUses {
        stages: StageMask::COMPUTE,
        accesses,
    };
    let write = compute(AccessMask::SHADER_WRITE);
    encoder
        .transition_resources(&[
            barrier(&uniform, 512, empty, compute(AccessMask::UNIFORM_READ)),
            barrier(&independent, 4, empty, compute(AccessMask::SHADER_READ)),
            barrier(&output, OUTPUT_SIZE, empty, write),
            texture_barrier(&colors[0]),
            texture_barrier(&colors[1]),
        ])
        .unwrap();
    let mut pass = device.compute().unwrap().begin(&mut encoder).unwrap();
    pass.set_pipeline(pipeline).unwrap();
    pass.set_bind_group(0, &group0, &[ALIGNED_OFFSET]).unwrap();
    pass.set_bind_group(1, &group1, &[]).unwrap();
    pass.dispatch([1, 1, 1]).unwrap();
    pass.finish().unwrap();
    encoder
        .transition_resources(&[barrier(
            &output,
            OUTPUT_SIZE,
            write,
            BufferUses {
                stages: StageMask::COPY,
                accesses: AccessMask::COPY_READ,
            },
        )])
        .unwrap();
    let ticket = encoder.readback_buffer(&output, 0..OUTPUT_SIZE).unwrap();
    let point = single_submission::submit(device, lane, encoder.finish().unwrap());
    block(device.wait_completion(&point)).unwrap();
    let bytes = block(device.read_private(ticket)).unwrap().bytes;
    assert_eq!(bytes.len(), OUTPUT_SIZE as usize);
    std::array::from_fn(|i| u32::from_le_bytes(bytes[i * 4..][..4].try_into().unwrap()))
}

fn storage_entry(binding: u32, buffer: &Buffer<Dx12>, size: u64) -> BindGroupEntry<'_, Dx12> {
    BindGroupEntry {
        binding,
        resource: BindingResource::StorageBufferView {
            buffer,
            range: 0..size,
            view: StorageBufferView::Raw,
        },
    }
}

fn barrier(
    buffer: &Buffer<Dx12>,
    size: u64,
    from: BufferUses,
    to: BufferUses,
) -> ResourceTransition<'_, Dx12> {
    ResourceTransition::Buffer(BufferBarrier {
        target: BufferSlice {
            buffer,
            range: 0..size,
        },
        usage: StateTransition { from, to },
        ownership: None,
    })
}

fn texture_barrier(texture: &Texture<Dx12>) -> ResourceTransition<'_, Dx12> {
    ResourceTransition::Texture(TextureBarrier {
        target: Subresources {
            texture,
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
    })
}
