//! Native admission and multisampled stencil-only descriptor execution.
#![cfg(all(windows, feature = "hardware-tests"))]

use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::{Dx12, Dx12Instance};
use std::sync::Arc;
use windows::{
    Win32::Graphics::{Direct3D12::*, Dxgi::Common::*},
    core::Interface,
};

#[path = "stencil8_gpu/refusals.rs"]
mod refusals;
#[path = "support/mod.rs"]
mod support;
use support::block;

#[test]
fn stencil8_msaa_admission_matches_the_native_attachment_and_stencil_plane() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let native = native_device(&device);
    let available = |format, bits| {
        let mut facts = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
            Format: format,
            ..Default::default()
        };
        // SAFETY: FORMAT_SUPPORT writes the matching initialized structure synchronously.
        unsafe {
            native.CheckFeatureSupport(
                D3D12_FEATURE_FORMAT_SUPPORT,
                std::ptr::from_mut(&mut facts).cast(),
                std::mem::size_of_val(&facts) as u32,
            )
        }
        .is_ok()
            && facts.Support1.contains(bits)
    };
    let allocation_2d = available(DXGI_FORMAT_R24G8_TYPELESS, D3D12_FORMAT_SUPPORT1_TEXTURE2D);
    let dsv_2d = available(
        DXGI_FORMAT_D24_UNORM_S8_UINT,
        D3D12_FORMAT_SUPPORT1_TEXTURE2D | D3D12_FORMAT_SUPPORT1_DEPTH_STENCIL,
    );
    let usage = TextureUsage::TEXTURE_BINDING | TextureUsage::RENDER_ATTACHMENT;
    let mut readback_case = None;
    for samples in [1, 2, 4, 8, 16, 32] {
        let native_stencil_load = available(
            DXGI_FORMAT_X24_TYPELESS_G8_UINT,
            if samples == 1 {
                D3D12_FORMAT_SUPPORT1_SHADER_LOAD
            } else {
                D3D12_FORMAT_SUPPORT1_MULTISAMPLE_LOAD
            },
        );
        let expected = allocation_2d
            && dsv_2d
            && native_stencil_load
            && native_attachment_samples(&native, samples);
        for (dimension, layers) in [
            (TextureViewDimension::D2, 1),
            (TextureViewDimension::D2Array, 3),
        ] {
            let desc = TextureDesc {
                label: None,
                dimension: TextureDimension::D2,
                extent: [4, 4, 1],
                array_layers: layers,
                format: TextureFormat::Stencil8,
                mip_levels: 1,
                samples,
                usage,
                view_formats: vec![],
            };
            let created = device.create_texture(&desc);
            let query = device.texture_support(&desc);
            assert_eq!(created.is_ok(), expected, "{dimension:?} {samples}x");
            match query {
                Support::Unsupported(reason) => {
                    assert_eq!(created.err(), Some(Error::Unsupported(reason)))
                }
                Support::Supported(facts) => {
                    assert!(facts.sample_counts.contains(&samples));
                    let texture = created.unwrap();
                    let desc = stencil_view(dimension, 0..layers);
                    for role in [
                        TextureUsage::RENDER_ATTACHMENT,
                        TextureUsage::TEXTURE_BINDING,
                    ] {
                        assert_eq!(
                            device.texture_view_usage_support(&texture, &desc, role),
                            Ok(())
                        );
                        device
                            .create_texture_view_with_usage(&texture, &desc, role)
                            .unwrap();
                    }
                    if layers > 1 && samples > 1 && (samples == 4 || readback_case.is_none()) {
                        readback_case = Some((texture, samples));
                    }
                }
            }
            println!("Stencil8 {dimension:?} {samples}x: native and RHI admitted={expected}");
        }
    }
    if let Some((texture, samples)) = readback_case {
        sample_msaa_array(&device, &texture, samples);
    } else {
        eprintln!("SKIP: no native Stencil8 MSAA array route on this adapter");
    }
}

fn stencil_view(dimension: TextureViewDimension, layers: std::ops::Range<u32>) -> TextureViewDesc {
    TextureViewDesc {
        format: TextureFormat::Stencil8,
        dimension,
        aspects: TextureAspects::STENCIL,
        mips: 0..1,
        layers,
    }
}

fn native_device(device: &Device<Dx12>) -> ID3D12Device {
    let domain = device.native_interop().unwrap();
    // SAFETY: the device guard retains the native pointer while the COM reference is cloned.
    unsafe {
        let guard = domain.acquire(NativeInteropRequest::Device).unwrap();
        ID3D12Device::from_raw_borrowed(&guard.raw_pointer())
            .unwrap()
            .clone()
    }
}

fn native_attachment_samples(native: &ID3D12Device, samples: u32) -> bool {
    if samples == 1 {
        return true;
    }
    let mut levels = D3D12_FEATURE_DATA_MULTISAMPLE_QUALITY_LEVELS {
        Format: DXGI_FORMAT_D24_UNORM_S8_UINT,
        SampleCount: samples,
        ..Default::default()
    };
    // SAFETY: the query writes the matching initialized structure synchronously.
    unsafe {
        native.CheckFeatureSupport(
            D3D12_FEATURE_MULTISAMPLE_QUALITY_LEVELS,
            std::ptr::from_mut(&mut levels).cast(),
            std::mem::size_of_val(&levels) as u32,
        )
    }
    .is_ok()
        && levels.NumQualityLevels != 0
}

fn sample_msaa_array(device: &Device<Dx12>, texture: &Texture<Dx12>, samples: u32) {
    const MARKERS: [u32; 2] = [39, 211];
    const SOURCE: &[u8] = br#"
Texture2DMSArray<uint4> stencil : register(t0);
RWByteAddressBuffer output : register(u1);
[numthreads(1, 1, 1)]
void main(uint3 thread : SV_DispatchThreadID) {
    uint width, height, layers, samples;
    stencil.GetDimensions(width, height, layers, samples);
    uint value = stencil.Load(int3(1, 1, thread.y), thread.x).x;
    output.Store((thread.y * samples + thread.x) * 4, value);
}
"#;
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let dimension = TextureViewDimension::D2Array;
    let view = device
        .create_texture_view_with_usage(
            texture,
            &stencil_view(dimension, 1..3),
            TextureUsage::TEXTURE_BINDING,
        )
        .unwrap();
    let attachments = [1, 2].map(|layer| {
        device
            .create_texture_view_with_usage(
                texture,
                &stencil_view(dimension, layer..layer + 1),
                TextureUsage::RENDER_ATTACHMENT,
            )
            .unwrap()
    });
    let size = u64::from(samples) * 8;
    let output = device
        .create_buffer(&BufferDesc {
            label: None,
            size,
            usage: BufferUsage::STORAGE | BufferUsage::COPY_SRC,
            memory: MemoryClass::Device,
        })
        .unwrap();
    let readback = device
        .create_buffer(&BufferDesc {
            label: None,
            size,
            usage: BufferUsage::MAP_READ | BufferUsage::COPY_DST,
            memory: MemoryClass::Readback,
        })
        .unwrap();
    let layout = device
        .create_bind_group_layout(&BindGroupLayoutDesc {
            label: None,
            entries: [
                BindingType::SampledTexture {
                    sample: TextureSampleType::Uint,
                    dimension,
                    multisampled: true,
                },
                BindingType::StorageBuffer {
                    dynamic_offset: false,
                    min_size: size,
                    access: StorageAccess::ReadWrite,
                },
            ]
            .into_iter()
            .enumerate()
            .map(|(binding, ty)| BindGroupLayoutEntry {
                binding: binding as u32,
                visibility: vec![ShaderStage::Compute],
                ty,
                count: BindingCount::One,
                partially_bound: false,
                nonuniform_indexing: false,
            })
            .collect(),
        })
        .unwrap();
    let group = device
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
                        range: 0..size,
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
    let shader = block(device.shader(ShaderDesc {
        label: None,
        format: ShaderFormat::Hlsl(60),
        bytes: Arc::from(SOURCE),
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
    let mut encoder = device.encoder(lane).unwrap();
    let stencil = TextureUses {
        stages: StageMask::FRAGMENT,
        accesses: AccessMask::STENCIL_WRITE,
    };
    let sample = TextureUses {
        stages: StageMask::COMPUTE,
        accesses: AccessMask::SHADER_READ,
    };
    let texture_barrier = |from, to, old, new| {
        ResourceTransition::Texture(TextureBarrier {
            target: Subresources {
                texture,
                aspects: TextureAspects::STENCIL,
                mips: 0..1,
                layers: 1..3,
            },
            usage: StateTransition { from, to },
            layout: Some((old, new)),
            ownership: None,
        })
    };
    encoder
        .transition_resources(&[texture_barrier(
            TextureUses {
                stages: StageMask::EMPTY,
                accesses: AccessMask::EMPTY,
            },
            stencil,
            ImageLayout::Undefined,
            ImageLayout::DepthStencilAttachment,
        )])
        .unwrap();
    for (view, marker) in attachments.iter().zip(MARKERS) {
        encoder
            .begin_raster(&RasterPassDesc {
                label: None,
                colors: &[],
                depth_stencil: Some(DepthStencilAttachment {
                    view: AttachmentView::Texture(view),
                    depth: None,
                    stencil: Some((LoadOp::Clear(marker), StoreOp::Store)),
                    depth_read_only: false,
                    stencil_read_only: false,
                }),
                render_area: Rect {
                    x: 0,
                    y: 0,
                    width: 4,
                    height: 4,
                },
                multiview_mask: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                secondary_inheritance: None,
            })
            .unwrap()
            .finish()
            .unwrap();
    }
    let write = BufferUses {
        stages: StageMask::COMPUTE,
        accesses: AccessMask::SHADER_WRITE,
    };
    let output_barrier = |from, to| {
        ResourceTransition::Buffer(BufferBarrier {
            target: BufferSlice {
                buffer: &output,
                range: 0..size,
            },
            usage: StateTransition { from, to },
            ownership: None,
        })
    };
    encoder
        .transition_resources(&[
            texture_barrier(
                stencil,
                sample,
                ImageLayout::DepthStencilAttachment,
                ImageLayout::ShaderReadOnly,
            ),
            output_barrier(
                BufferUses {
                    stages: StageMask::EMPTY,
                    accesses: AccessMask::EMPTY,
                },
                write,
            ),
        ])
        .unwrap();
    {
        let mut pass = compute.begin(&mut encoder).unwrap();
        pass.set_pipeline(&pipeline).unwrap();
        pass.set_bind_group(0, &group, &[]).unwrap();
        pass.dispatch([samples, 2, 1]).unwrap();
        pass.finish().unwrap();
    }
    encoder
        .transition_resources(&[output_barrier(
            write,
            BufferUses {
                stages: StageMask::COPY,
                accesses: AccessMask::COPY_READ,
            },
        )])
        .unwrap();
    encoder.copy_buffer(&output, 0, &readback, 0, size).unwrap();
    let ticket = encoder.readback_buffer(&readback, 0..size).unwrap();
    // SAFETY: the only command step uses the encoder's graphics lane.
    let plan = unsafe {
        SubmissionPlan::from_compiled(
            PlanId {
                device: device.id(),
                ordinal: 182_001,
            },
            Arc::from([StepDesc {
                lane,
                kind: StepKind::Commands,
                waits: vec![],
            }]),
        )
    };
    let step = plan.step(0);
    // SAFETY: the finished encoder is submitted once on its planned lane.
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
        panic!("Stencil8 MSAA submission rejected")
    };
    let point = receipt.checkpoints.into_iter().next().unwrap().point;
    block(device.wait_completion(&point)).unwrap();
    // SAFETY: the accepted completion covers the readback ticket.
    let bytes = unsafe { block(device.read_after(ticket, &point)).unwrap().bytes };
    let values: Vec<_> = bytes
        .chunks_exact(4)
        .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    let expected: Vec<_> = MARKERS
        .into_iter()
        .flat_map(|marker| std::iter::repeat_n(marker, samples as usize))
        .collect();
    println!("Stencil8 MSAA {samples}x array markers: expected {expected:?}, read back {values:?}");
    assert_eq!(values, expected);
}
