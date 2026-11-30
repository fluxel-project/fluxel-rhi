//! DX12 linear and sRGB sampling from the same compressed texture allocation.
#![cfg(all(windows, feature = "hardware-tests"))]

use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::{Dx12, Dx12Instance};
use std::sync::Arc;
use windows::{Win32::Graphics::Direct3D12::*, core::Interface};

#[path = "support/mod.rs"]
mod support;
use support::block;

const MIDRANGE_RGB565: [u8; 8] = [0x10, 0x84, 0, 0, 0, 0, 0, 0];
const BC7_BLOCK: [u8; 16] = [64, 32, 16, 8, 4, 2, 255, 127, 0, 0, 0, 0, 0, 0, 0, 0];
const SHADER: &str = "
    @group(0) @binding(0) var linear_view: texture_2d<f32>;
    @group(0) @binding(1) var srgb_view: texture_2d<f32>;
    @group(0) @binding(2) var<storage, read_write> output: array<vec4<f32>, 2>;
    @compute @workgroup_size(1) fn main() {
        output[0] = textureLoad(linear_view, vec2<i32>(1, 1), 0);
        output[1] = textureLoad(srgb_view, vec2<i32>(1, 1), 0);
    }
";

#[test]
fn bc_linear_and_srgb_views_share_the_uploaded_blocks() {
    use TextureFormat::*;
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let unaligned_supported = native_unaligned_bc_support(&device);
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let sampled_entry = |binding| BindGroupLayoutEntry {
        binding,
        visibility: vec![ShaderStage::Compute],
        ty: BindingType::SampledTexture {
            sample: TextureSampleType::UnfilterableFloat,
            dimension: TextureViewDimension::D2,
            multisampled: false,
        },
        count: BindingCount::One,
        partially_bound: false,
        nonuniform_indexing: false,
    };
    let layout = device
        .create_bind_group_layout(&BindGroupLayoutDesc {
            label: None,
            entries: vec![
                sampled_entry(0),
                sampled_entry(1),
                BindGroupLayoutEntry {
                    binding: 2,
                    visibility: vec![ShaderStage::Compute],
                    ty: BindingType::StorageBuffer {
                        dynamic_offset: false,
                        min_size: 32,
                        access: StorageAccess::ReadWrite,
                    },
                    count: BindingCount::One,
                    partially_bound: false,
                    nonuniform_indexing: false,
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
    let shader = block(device.shader(ShaderDesc {
        label: None,
        format: ShaderFormat::Wgsl,
        bytes: Arc::from(SHADER.as_bytes()),
        entries: vec![ShaderEntryPoint {
            name: "main".into(),
            stage: ShaderStage::Compute,
            workgroup_size: Some([1, 1, 1]),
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

    let bc2 = [[0x88; 8], MIDRANGE_RGB565].concat();
    let bc3 = [[128, 0, 0, 0, 0, 0, 0, 0], MIDRANGE_RGB565].concat();
    let rgb565 = [132.0 / 255.0, 130.0 / 255.0, 132.0 / 255.0];
    let cases = [
        (
            Bc1RgbaUnorm,
            Bc1RgbaUnormSrgb,
            Bc2RgbaUnorm,
            MIDRANGE_RGB565.as_slice(),
            rgb565,
            1.0,
        ),
        (
            Bc2RgbaUnorm,
            Bc2RgbaUnormSrgb,
            Bc3RgbaUnorm,
            bc2.as_slice(),
            rgb565,
            136.0 / 255.0,
        ),
        (
            Bc3RgbaUnorm,
            Bc3RgbaUnormSrgb,
            Bc7RgbaUnorm,
            bc3.as_slice(),
            rgb565,
            128.0 / 255.0,
        ),
        (
            Bc7RgbaUnorm,
            Bc7RgbaUnormSrgb,
            Bc3RgbaUnorm,
            BC7_BLOCK.as_slice(),
            [128.0 / 255.0; 3],
            254.0 / 255.0,
        ),
    ];
    let sampled = TextureUsage::TEXTURE_BINDING;
    for (index, (linear, srgb, foreign, bytes, rgb, alpha)) in cases.into_iter().enumerate() {
        for (reverse, (base, alternate)) in [(linear, srgb), (srgb, linear)].into_iter().enumerate()
        {
            let mut desc = TextureDesc {
                label: None,
                dimension: TextureDimension::D2,
                extent: [4, 4, 1],
                array_layers: 1,
                format: base,
                mip_levels: 1,
                samples: 1,
                usage: sampled | TextureUsage::COPY_DST,
                view_formats: vec![],
            };
            let view_desc = |format| TextureViewDesc {
                format,
                dimension: TextureViewDimension::D2,
                aspects: TextureAspects::COLOR,
                mips: 0..1,
                layers: 0..1,
            };
            let Support::Supported(only_base) = device.texture_support(&desc) else {
                panic!("DX12 BC base allocation unsupported: {base:?}");
            };
            assert_eq!(only_base.compatible_view_formats, [base]);
            let base_only = device.create_texture(&desc).unwrap();
            let error = device
                .texture_view_usage_support(&base_only, &view_desc(alternate), sampled)
                .unwrap_err();
            assert_eq!(
                device.create_view(&base_only, &view_desc(alternate)).err(),
                Some(error.clone())
            );
            assert_eq!(
                device
                    .create_texture_view_with_usage(&base_only, &view_desc(alternate), sampled)
                    .err(),
                Some(error)
            );
            desc.view_formats = vec![foreign];
            assert!(matches!(
                device.texture_support(&desc),
                Support::Unsupported(_)
            ));
            assert!(device.create_texture(&desc).is_err());

            desc.view_formats = vec![alternate];
            let Support::Supported(pair) = device.texture_support(&desc) else {
                panic!("DX12 BC view pair unsupported: {base:?} -> {alternate:?}");
            };
            assert_eq!(pair.compatible_view_formats, [base, alternate]);
            let texture = device.create_texture(&desc).unwrap();
            let explicit = |format| {
                let view = view_desc(format);
                assert_eq!(
                    device.texture_view_usage_support(&texture, &view, sampled),
                    Ok(())
                );
                device
                    .create_texture_view_with_usage(&texture, &view, sampled)
                    .unwrap()
            };
            let linear_view = explicit(linear);
            let srgb_view = explicit(srgb);
            device.create_view(&texture, &view_desc(alternate)).unwrap();
            let foreign_view = view_desc(foreign);
            let error = device
                .texture_view_usage_support(&texture, &foreign_view, sampled)
                .unwrap_err();
            assert_eq!(
                device
                    .create_texture_view_with_usage(&texture, &foreign_view, sampled)
                    .err(),
                Some(error)
            );

            // The alternate declaration must leave the base-extent admission unchanged.
            desc.extent = [7, 5, 1];
            let paired_extent = device.texture_support(&desc);
            let paired_texture = device.create_texture(&desc);
            desc.view_formats.clear();
            let base_extent = device.texture_support(&desc);
            let base_texture = device.create_texture(&desc);
            match (paired_extent, base_extent) {
                (Support::Supported(_), Support::Supported(_)) => {
                    assert!(
                        unaligned_supported,
                        "{base:?}: OPTIONS8 forbids this extent"
                    );
                    println!("{base:?} unaligned extent: typed and paired allocations admitted");
                    paired_texture.unwrap();
                    base_texture.unwrap();
                }
                (Support::Unsupported(pair), Support::Unsupported(typed)) => {
                    assert!(
                        !unaligned_supported,
                        "{base:?}: OPTIONS8 allows this extent"
                    );
                    println!(
                        "{base:?} unaligned extent: typed and paired allocations rejected ({typed})"
                    );
                    assert_eq!(pair, typed);
                    assert_eq!(paired_texture.err(), Some(Error::Unsupported(pair)));
                    assert_eq!(base_texture.err(), Some(Error::Unsupported(typed)));
                }
                _ => panic!(
                    "{base:?}: unaligned extent admission differs between typed and paired allocations"
                ),
            }

            let output = device
                .create_buffer(&BufferDesc {
                    label: None,
                    size: 32,
                    usage: BufferUsage::STORAGE | BufferUsage::COPY_SRC,
                    memory: MemoryClass::Device,
                })
                .unwrap();
            let readback = device
                .create_buffer(&BufferDesc {
                    label: None,
                    size: 32,
                    usage: BufferUsage::COPY_DST | BufferUsage::MAP_READ,
                    memory: MemoryClass::Readback,
                })
                .unwrap();
            let group = device
                .create_bind_group(&BindGroupDesc {
                    label: None,
                    layout: &layout,
                    entries: &[
                        BindGroupEntry {
                            binding: 0,
                            resource: BindingResource::TextureView(&linear_view),
                        },
                        BindGroupEntry {
                            binding: 1,
                            resource: BindingResource::TextureView(&srgb_view),
                        },
                        BindGroupEntry {
                            binding: 2,
                            resource: BindingResource::StorageBufferView {
                                buffer: &output,
                                range: 0..32,
                                view: StorageBufferView::Raw,
                            },
                        },
                    ],
                })
                .unwrap();
            let mut encoder = device.encoder(lane).unwrap();
            encoder
                .write_texture(
                    TextureRegion {
                        texture: &texture,
                        mip: 0,
                        origin: [0, 0, 0],
                        extent: [4, 4, 1],
                        aspect: TextureAspects::COLOR,
                    },
                    TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: bytes.len() as u32,
                        rows_per_image: 1,
                    },
                    bytes,
                )
                .unwrap();
            let empty = BufferUses {
                stages: StageMask::EMPTY,
                accesses: AccessMask::EMPTY,
            };
            let write = BufferUses {
                stages: StageMask::COMPUTE,
                accesses: AccessMask::SHADER_WRITE,
            };
            let read = BufferUses {
                stages: StageMask::COPY,
                accesses: AccessMask::COPY_READ,
            };
            let output_barrier = |from, to| {
                ResourceTransition::Buffer(BufferBarrier {
                    target: BufferSlice {
                        buffer: &output,
                        range: 0..32,
                    },
                    usage: StateTransition { from, to },
                    ownership: None,
                })
            };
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
                    output_barrier(empty, write),
                ])
                .unwrap();
            {
                let mut pass = compute.begin(&mut encoder).unwrap();
                pass.set_pipeline(&pipeline).unwrap();
                pass.set_bind_group(0, &group, &[]).unwrap();
                pass.dispatch([1, 1, 1]).unwrap();
                pass.finish().unwrap();
            }
            encoder
                .transition_resources(&[output_barrier(write, read)])
                .unwrap();
            encoder.copy_buffer(&output, 0, &readback, 0, 32).unwrap();
            let ticket = encoder.readback_buffer(&readback, 0..32).unwrap();
            // SAFETY: the only step is on the graphics lane used by the encoder.
            let plan = unsafe {
                SubmissionPlan::from_compiled(
                    PlanId {
                        device: device.id(),
                        ordinal: 99720 + (index * 2 + reverse) as u64,
                    },
                    Arc::from([StepDesc {
                        lane,
                        kind: StepKind::Commands,
                        waits: vec![],
                    }]),
                )
            };
            let step = plan.step(0);
            // SAFETY: the payload contains the finished encoder for this single step.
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
                panic!("BC view sampling submission rejected");
            };
            let point = receipt.checkpoints.into_iter().next().unwrap().point;
            block(device.wait_completion(&point)).unwrap();
            // SAFETY: the accepted completion point covers the readback ticket.
            let bytes = unsafe { block(device.read_after(ticket, &point)).unwrap().bytes };
            let values = bytes
                .chunks_exact(4)
                .map(|v| f32::from_ne_bytes(v.try_into().unwrap()))
                .collect::<Vec<_>>();
            let srgb_to_linear = |v: f32| ((v + 0.055) / 1.055).powf(2.4);
            let expected = [
                rgb[0],
                rgb[1],
                rgb[2],
                alpha,
                srgb_to_linear(rgb[0]),
                srgb_to_linear(rgb[1]),
                srgb_to_linear(rgb[2]),
                alpha,
            ];
            println!("{base:?} -> {alternate:?}: expected {expected:?}, read back {values:?}");
            assert_eq!(values.len(), expected.len());
            for (actual, expected) in values.iter().zip(expected) {
                assert!(
                    (actual - expected).abs() < 0.003,
                    "{base:?}: {actual} vs {expected}"
                );
            }
        }
    }
}

fn native_unaligned_bc_support(device: &Device<Dx12>) -> bool {
    let domain = device.native_interop().unwrap();
    // SAFETY: the scoped guard retains the native device, and the query writes
    // only to the initialized OPTIONS8 structure during the call.
    unsafe {
        let guard = domain.acquire(NativeInteropRequest::Device).unwrap();
        let pointer = guard.raw_pointer();
        let native = ID3D12Device::from_raw_borrowed(&pointer).unwrap();
        let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS8::default();
        native
            .CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS8,
                std::ptr::from_mut(&mut options).cast(),
                std::mem::size_of_val(&options) as u32,
            )
            .is_ok()
            && options.UnalignedBlockTexturesSupported.as_bool()
    }
}
