//! Native planar format admission and typed sampled-plane readback.

use super::*;
use std::{sync::Arc, time::Duration};

const EXTENT: [u32; 3] = [4, 4, 1];
const PITCH: u32 = 512;
const SHADER: &str = r#"
@group(0) @binding(0) var luma: texture_2d<f32>;
@group(0) @binding(1) var chroma: texture_2d<f32>;
@group(0) @binding(2) var filtered_sampler: sampler;
@group(0) @binding(3) var<storage, read_write> output: array<u32>;

@compute @workgroup_size(1)
fn main() {
    output[0] = u32(round(textureLoad(luma, vec2<i32>(1, 2), 0).x * SCALE));
    let uv = textureLoad(chroma, vec2<i32>(1, 0), 0).xy;
    output[1] = u32(round(uv.x * SCALE));
    output[2] = u32(round(uv.y * SCALE));
    output[3] = u32(round(textureSampleLevel(luma, filtered_sampler, vec2<f32>(0.375, 0.625), 0.0).x * SCALE));
    let sampled_uv = textureSampleLevel(chroma, filtered_sampler, vec2<f32>(0.75, 0.25), 0.0).xy;
    output[4] = u32(round(sampled_uv.x * SCALE));
    output[5] = u32(round(sampled_uv.y * SCALE));
}
"#;

#[derive(Clone, Copy)]
struct Case {
    format: TextureFormat,
    capability: fn(&DeviceCapabilities) -> bool,
    luma_format: TextureFormat,
    chroma_format: TextureFormat,
    scale: u32,
    luma: u16,
    chroma: [u16; 2],
}

const CASES: [Case; 2] = [
    Case {
        format: TextureFormat::Nv12,
        capability: |caps| caps.planar_nv12,
        luma_format: TextureFormat::R8Unorm,
        chroma_format: TextureFormat::Rg8Unorm,
        scale: 255,
        luma: 173,
        chroma: [41, 217],
    },
    Case {
        format: TextureFormat::P010,
        capability: |caps| caps.planar_p010,
        luma_format: TextureFormat::R16Unorm,
        chroma_format: TextureFormat::Rg16Unorm,
        scale: 1023,
        luma: 683,
        chroma: [137, 941],
    },
];

#[test]
fn planar_capabilities_match_native_format_gates_and_reject_invalid_shapes() {
    let dx12 = Dx12Instance::new().unwrap();
    let device = block(dx12.open_default()).unwrap();
    check_planar_admission(&device, "default adapter");

    let instance = dx12.instance().unwrap();
    if let Ok(adapter) = instance.request_adapter(AdapterPreference::Software) {
        let opened = block(instance.open(DeviceRequest {
            adapter: adapter.id,
            required_features: vec![],
        }));
        if let Ok(software) = opened {
            check_planar_admission(&software, &adapter.name);
        }
    }
}

fn check_planar_admission(device: &Device<Dx12>, adapter: &str) {
    for case in CASES {
        let expected = native_planar_gate(device, case);
        println!(
            "{adapter} {:?} native planar gate = {expected}",
            case.format
        );
        assert_eq!(
            (case.capability)(device.capabilities()),
            expected,
            "{:#?}",
            case.format
        );

        let desc = texture_desc(
            case.format,
            TextureUsage::TEXTURE_BINDING | TextureUsage::COPY_DST,
        );
        match (expected, device.texture_support(&desc)) {
            (true, Support::Supported(support)) => {
                assert_eq!(
                    support.compatible_view_formats,
                    [case.luma_format, case.chroma_format]
                );
                device.create_texture(&desc).unwrap();
            }
            (false, Support::Unsupported(_)) => assert!(device.create_texture(&desc).is_err()),
            (true, Support::Unsupported(reason)) => {
                panic!(
                    "native {:#?} gate admitted, Core refused: {reason}",
                    case.format
                )
            }
            (false, Support::Supported(_)) => {
                panic!("native {:#?} gate refused, Core admitted", case.format)
            }
        }

        for bad in [
            TextureDesc {
                extent: [3, 4, 1],
                ..desc.clone()
            },
            TextureDesc {
                extent: [4, 3, 1],
                ..desc.clone()
            },
            TextureDesc {
                usage: TextureUsage::RENDER_ATTACHMENT,
                ..desc.clone()
            },
            TextureDesc {
                usage: TextureUsage::STORAGE_BINDING,
                ..desc.clone()
            },
        ] {
            assert!(matches!(
                device.texture_support(&bad),
                Support::Unsupported(_)
            ));
            assert!(device.create_texture(&bad).is_err());
        }
    }
}

#[test]
fn planar_typed_sampled_views_read_distinct_luma_and_chroma_words() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .expect("DX12 graphics lane")
        .id;
    for case in CASES {
        if !(case.capability)(device.capabilities()) {
            assert!(!native_planar_gate(&device, case));
            eprintln!("SKIP: {:?} typed planar views unavailable", case.format);
            continue;
        }
        let desc = texture_desc(
            case.format,
            TextureUsage::TEXTURE_BINDING | TextureUsage::COPY_DST,
        );
        let luma_bytes = plane_bytes(case, false);
        let chroma_bytes = plane_bytes(case, true);
        let initial = [
            TextureInitData {
                layout: TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: PITCH,
                    rows_per_image: 4,
                },
                bytes: &luma_bytes,
            },
            TextureInitData {
                layout: TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: PITCH,
                    rows_per_image: 2,
                },
                bytes: &chroma_bytes,
            },
        ];
        let mut encoder = device.encoder(lane).unwrap();
        assert!(matches!(
            device.create_texture_initialized(&mut encoder, &desc, &initial[..1]),
            Err(Error::InvalidRange)
        ));
        let texture = device
            .create_texture_initialized(&mut encoder, &desc, &initial)
            .unwrap();
        reject_wrong_views(&device, &texture, case);
        let luma_desc = view(case.luma_format, TextureAspects::PLANE_0);
        let chroma_desc = view(case.chroma_format, TextureAspects::PLANE_1);
        device
            .texture_view_usage_support(&texture, &luma_desc, TextureUsage::TEXTURE_BINDING)
            .unwrap();
        device
            .texture_view_usage_support(&texture, &chroma_desc, TextureUsage::TEXTURE_BINDING)
            .unwrap();
        device.texture_view_support(&texture, &luma_desc).unwrap();
        let luma = device.create_view(&texture, &luma_desc).unwrap();
        let chroma = device
            .create_texture_view_with_usage(&texture, &chroma_desc, TextureUsage::TEXTURE_BINDING)
            .unwrap();

        let output = device
            .create_buffer(&BufferDesc {
                label: None,
                size: 24,
                usage: BufferUsage::STORAGE | BufferUsage::COPY_SRC,
                memory: MemoryClass::Device,
            })
            .unwrap();
        let layout = sampled_layout(&device);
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
        let group = device
            .create_bind_group(&BindGroupDesc {
                label: None,
                layout: &layout,
                entries: &[
                    BindGroupEntry {
                        binding: 0,
                        resource: BindingResource::TextureView(&luma),
                    },
                    BindGroupEntry {
                        binding: 1,
                        resource: BindingResource::TextureView(&chroma),
                    },
                    BindGroupEntry {
                        binding: 2,
                        resource: BindingResource::Sampler(&sampler),
                    },
                    BindGroupEntry {
                        binding: 3,
                        resource: BindingResource::StorageBufferView {
                            buffer: &output,
                            range: 0..24,
                            view: StorageBufferView::Raw,
                        },
                    },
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
        let shader_source = SHADER.replace("SCALE", &format!("{}.0", case.scale));
        let shader = block(device.shader(ShaderDesc {
            label: None,
            format: ShaderFormat::Wgsl,
            bytes: Arc::from(shader_source.as_bytes()),
            entries: vec![ShaderEntryPoint {
                name: "main".into(),
                stage: ShaderStage::Compute,
                workgroup_size: Some([1, 1, 1]),
            }],
            required_features: vec![],
        }))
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

        assert!(matches!(
            device.encoder(lane).unwrap().write_texture(
                region(&texture, TextureAspects::PLANE_1, [4, 4, 1]),
                TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: PITCH,
                    rows_per_image: 2
                },
                &[0; 1024],
            ),
            Err(Error::InvalidRange)
        ));
        encoder
            .transition_resources(&[
                ResourceTransition::Texture(TextureBarrier {
                    target: Subresources {
                        texture: &texture,
                        aspects: TextureAspects::PLANE_0 | TextureAspects::PLANE_1,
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
                ResourceTransition::Buffer(BufferBarrier {
                    target: BufferSlice {
                        buffer: &output,
                        range: 0..24,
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
            let mut pass = device.compute().unwrap().begin(&mut encoder).unwrap();
            pass.set_pipeline(&pipeline).unwrap();
            pass.set_bind_group(0, &group, &[]).unwrap();
            pass.dispatch([1, 1, 1]).unwrap();
            pass.finish().unwrap();
        }
        encoder
            .transition_resources(&[ResourceTransition::Buffer(BufferBarrier {
                target: BufferSlice {
                    buffer: &output,
                    range: 0..24,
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
        let ticket = encoder.readback_buffer(&output, 0..24).unwrap();
        let point = submit(&device, lane, encoder.finish().unwrap());
        block(device.wait_completion_timeout(&point, Duration::from_secs(5))).unwrap();
        let words = block(device.read_private(ticket))
            .unwrap()
            .bytes
            .chunks_exact(4)
            .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
            .collect::<Vec<_>>();
        let expected = [
            u32::from(case.luma),
            u32::from(case.chroma[0]),
            u32::from(case.chroma[1]),
            u32::from(case.luma),
            u32::from(case.chroma[0]),
            u32::from(case.chroma[1]),
        ];
        if case.format == TextureFormat::Nv12 {
            assert_eq!(words, expected);
        } else {
            assert!(
                words
                    .iter()
                    .zip(expected)
                    .all(|(&actual, expected)| actual.abs_diff(expected) <= 1),
                "P010 sampled words {words:?}, expected quantized {expected:?}"
            );
        }
        println!("{:?}: typed Y/UV sampled words {:?}", case.format, words);
    }
}

fn texture_desc(format: TextureFormat, usage: TextureUsage) -> TextureDesc {
    TextureDesc {
        label: None,
        dimension: TextureDimension::D2,
        extent: EXTENT,
        array_layers: 1,
        format,
        mip_levels: 1,
        samples: 1,
        usage,
        view_formats: vec![],
    }
}

fn view(format: TextureFormat, aspects: TextureAspects) -> TextureViewDesc {
    TextureViewDesc {
        format,
        dimension: TextureViewDimension::D2,
        aspects,
        mips: 0..1,
        layers: 0..1,
    }
}

fn region<'a>(
    texture: &'a Texture<Dx12>,
    aspect: TextureAspects,
    extent: [u32; 3],
) -> TextureRegion<'a, Dx12> {
    TextureRegion {
        texture,
        mip: 0,
        origin: [0, 0, 0],
        extent,
        aspect,
    }
}

fn reject_wrong_views(device: &Device<Dx12>, texture: &Texture<Dx12>, case: Case) {
    let unsupported = Error::Unsupported("DX12 planar sampled view");
    for desc in [
        view(case.luma_format, TextureAspects::COLOR),
        view(case.luma_format, TextureAspects::PLANE_1),
        view(case.chroma_format, TextureAspects::PLANE_0),
        view(
            case.luma_format,
            TextureAspects::PLANE_0 | TextureAspects::PLANE_1,
        ),
    ] {
        assert_eq!(
            device.texture_view_usage_support(texture, &desc, TextureUsage::TEXTURE_BINDING),
            Err(unsupported.clone())
        );
    }
}

fn sampled_layout(device: &Device<Dx12>) -> BindGroupLayout<Dx12> {
    let sampled = |binding| BindGroupLayoutEntry {
        binding,
        visibility: vec![ShaderStage::Compute],
        ty: BindingType::SampledTexture {
            sample: TextureSampleType::Float,
            dimension: TextureViewDimension::D2,
            multisampled: false,
        },
        count: BindingCount::One,
        partially_bound: false,
        nonuniform_indexing: false,
    };
    device
        .create_bind_group_layout(&BindGroupLayoutDesc {
            label: None,
            entries: vec![
                sampled(0),
                sampled(1),
                BindGroupLayoutEntry {
                    binding: 2,
                    visibility: vec![ShaderStage::Compute],
                    ty: BindingType::Sampler {
                        filtering: true,
                        comparison: false,
                    },
                    count: BindingCount::One,
                    partially_bound: false,
                    nonuniform_indexing: false,
                },
                BindGroupLayoutEntry {
                    binding: 3,
                    visibility: vec![ShaderStage::Compute],
                    ty: BindingType::StorageBuffer {
                        dynamic_offset: false,
                        min_size: 24,
                        access: StorageAccess::ReadWrite,
                    },
                    count: BindingCount::One,
                    partially_bound: false,
                    nonuniform_indexing: false,
                },
            ],
        })
        .unwrap()
}

fn plane_bytes(case: Case, chroma: bool) -> Vec<u8> {
    let rows = if chroma { 2 } else { 4 };
    let components = if chroma { 2 } else { 1 };
    let bytes_per_component = if case.format == TextureFormat::Nv12 {
        1
    } else {
        2
    };
    let mut bytes = vec![0; PITCH as usize * rows];
    for y in 0..rows as usize {
        for x in 0..(if chroma { 2 } else { 4 }) {
            for component in 0..components {
                let value = if chroma {
                    case.chroma[component]
                } else {
                    case.luma
                };
                let offset =
                    y * PITCH as usize + (x * components + component) * bytes_per_component;
                if bytes_per_component == 1 {
                    bytes[offset] = value as u8;
                } else {
                    bytes[offset..offset + 2].copy_from_slice(&(value << 6).to_le_bytes());
                }
            }
        }
    }
    bytes
}

fn native_planar_gate(device: &Device<Dx12>, case: Case) -> bool {
    let native = native_device(device);
    let native_format = match case.format {
        TextureFormat::Nv12 => DXGI_FORMAT_NV12,
        TextureFormat::P010 => DXGI_FORMAT_P010,
        _ => unreachable!(),
    };
    let planes = match case.format {
        TextureFormat::Nv12 => [DXGI_FORMAT_R8_UNORM, DXGI_FORMAT_R8G8_UNORM],
        TextureFormat::P010 => [DXGI_FORMAT_R16_UNORM, DXGI_FORMAT_R16G16_UNORM],
        _ => unreachable!(),
    };
    let mut info = D3D12_FEATURE_DATA_FORMAT_INFO {
        Format: native_format,
        ..Default::default()
    };
    // SAFETY: every query writes only its initialized stack-local feature structure.
    unsafe {
        native.CheckFeatureSupport(
            D3D12_FEATURE_FORMAT_INFO,
            (&mut info as *mut D3D12_FEATURE_DATA_FORMAT_INFO).cast(),
            std::mem::size_of_val(&info) as u32,
        )
    }
    .is_ok()
        && info.PlaneCount == 2
        && native_format_supports(&native, native_format, D3D12_FORMAT_SUPPORT1_TEXTURE2D)
        && planes.into_iter().all(|format| {
            native_format_supports(
                &native,
                format,
                D3D12_FORMAT_SUPPORT1_TEXTURE2D
                    | D3D12_FORMAT_SUPPORT1_SHADER_LOAD
                    | D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE,
            )
        })
}

fn native_format_supports(
    native: &ID3D12Device,
    format: DXGI_FORMAT,
    required: D3D12_FORMAT_SUPPORT1,
) -> bool {
    let mut support = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
        Format: format,
        ..Default::default()
    };
    // SAFETY: D3D12 synchronously fills the exact initialized format-support structure.
    unsafe {
        native.CheckFeatureSupport(
            D3D12_FEATURE_FORMAT_SUPPORT,
            (&mut support as *mut D3D12_FEATURE_DATA_FORMAT_SUPPORT).cast(),
            std::mem::size_of_val(&support) as u32,
        )
    }
    .is_ok()
        && support.Support1.contains(required)
}
