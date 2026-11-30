//! Upload color texture arrays and read back packed texel rows.
#![cfg(all(windows, feature = "hardware-tests"))]
use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::{Dx12, Dx12Instance};
use std::sync::Arc;
#[path = "support/mod.rs"]
mod support;
use support::block;
#[test]
fn color_array_buffer_roundtrip() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    check(&device, TextureDimension::D2, 3, 99530, false);
}
#[test]
fn d1_array_buffer_roundtrip() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    check(&device, TextureDimension::D1, 1, 99531, false);
}

#[test]
fn packed_color_pitch_matches_adapter_support() {
    let dx12 = Dx12Instance::new().unwrap();
    let hardware = block(dx12.open_default()).unwrap();
    check(&hardware, TextureDimension::D2, 3, 99532, true);

    let instance = dx12.instance().unwrap();
    if let Ok(adapter) = instance.request_adapter(AdapterPreference::Software) {
        let request = DeviceRequest {
            adapter: adapter.id,
            required_features: vec![],
        };
        if let Ok(software) = block(instance.open(request)) {
            let restricted = !software.capabilities().texel_aligned_color_copies;
            println!(
                "{}: restricted placement and pitch {restricted}",
                adapter.name
            );
            if software.capabilities().texel_aligned_color_copies
                != hardware.capabilities().texel_aligned_color_copies
            {
                check(&software, TextureDimension::D2, 3, 99533, true);
            }
        }
    }
}

fn check(
    d: &Device<Dx12>,
    dimension: TextureDimension,
    rows: usize,
    ordinal: u64,
    try_packed: bool,
) {
    let format = TextureFormat::Rgba8Unorm;
    let aspect = TextureAspects::COLOR;
    let texel_aligned = d.capabilities().texel_aligned_color_copies;
    let packed = TexelCopyBufferLayout {
        offset: 4,
        bytes_per_row: 40,
        rows_per_image: 5,
    };
    let layout = if try_packed && texel_aligned {
        packed
    } else {
        TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: 256,
            rows_per_image: 3,
        }
    };
    let pitch = layout.bytes_per_row as usize;
    let band = pitch * layout.rows_per_image as usize;
    let base = layout.offset as usize;
    let buffer_size = base + band * 3;
    let lane = d
        .lanes()
        .iter()
        .find(|v| v.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let tex = d
        .create_texture(&TextureDesc {
            label: None,
            dimension,
            extent: [8, rows as u32, 1],
            array_layers: 3,
            format,
            mip_levels: 1,
            samples: 1,
            usage: TextureUsage::COPY_DST | TextureUsage::COPY_SRC,
            view_formats: vec![],
        })
        .unwrap();
    let mut e = d.encoder(lane).unwrap();
    let upload = d
        .create_buffer(&BufferDesc {
            label: None,
            size: buffer_size as u64,
            usage: BufferUsage::COPY_SRC | BufferUsage::COPY_DST,
            memory: MemoryClass::Device,
        })
        .unwrap();
    let mut data = vec![0u8; buffer_size];
    for layer in 0..3 {
        for row in 0..rows {
            for column in 0..8 {
                let offset = base + layer * band + row * pitch + column * 4;
                data[offset..offset + 4].copy_from_slice(&[
                    layer as u8,
                    row as u8,
                    column as u8,
                    255,
                ]);
            }
        }
    }
    e.write_buffer(&upload, 0, &data).unwrap();
    e.transition_resources(&[
        ResourceTransition::Buffer(BufferBarrier {
            target: BufferSlice {
                buffer: &upload,
                range: 0..buffer_size as u64,
            },
            usage: StateTransition {
                from: BufferUses {
                    stages: StageMask::EMPTY,
                    accesses: AccessMask::EMPTY,
                },
                to: BufferUses {
                    stages: StageMask::COPY,
                    accesses: AccessMask::COPY_READ,
                },
            },
            ownership: None,
        }),
        ResourceTransition::Texture(TextureBarrier {
            target: Subresources {
                texture: &tex,
                aspects: aspect,
                mips: 0..1,
                layers: 0..3,
            },
            usage: StateTransition {
                from: TextureUses {
                    stages: StageMask::EMPTY,
                    accesses: AccessMask::EMPTY,
                },
                to: TextureUses {
                    stages: StageMask::COPY,
                    accesses: AccessMask::COPY_WRITE,
                },
            },
            layout: Some((ImageLayout::Undefined, ImageLayout::CopyDst)),
            ownership: None,
        }),
    ])
    .unwrap();
    let region = || TextureRegion {
        texture: &tex,
        mip: 0,
        origin: [0, 0, 0],
        extent: [8, rows as u32, 3],
        aspect,
    };
    if try_packed && !texel_aligned {
        assert_eq!(
            e.buffer_to_texture_support(&upload, packed, &region()),
            Err(Error::InvalidRange)
        );
    }
    e.buffer_to_texture_support(&upload, layout, &region())
        .unwrap();
    e.buffer_to_texture(&upload, layout, region()).unwrap();
    let output = d
        .create_buffer(&BufferDesc {
            label: None,
            size: buffer_size as u64,
            usage: BufferUsage::COPY_DST | BufferUsage::MAP_READ,
            memory: MemoryClass::Readback,
        })
        .unwrap();
    e.transition_resources(&[ResourceTransition::Texture(TextureBarrier {
        target: Subresources {
            texture: &tex,
            aspects: aspect,
            mips: 0..1,
            layers: 0..3,
        },
        usage: StateTransition {
            from: TextureUses {
                stages: StageMask::COPY,
                accesses: AccessMask::COPY_WRITE,
            },
            to: TextureUses {
                stages: StageMask::COPY,
                accesses: AccessMask::COPY_READ,
            },
        },
        layout: Some((ImageLayout::CopyDst, ImageLayout::CopySrc)),
        ownership: None,
    })])
    .unwrap();
    if try_packed && !texel_aligned {
        assert_eq!(
            e.texture_to_buffer_support(&region(), &output, packed),
            Err(Error::InvalidRange)
        );
    }
    e.texture_to_buffer_support(&region(), &output, layout)
        .unwrap();
    e.texture_to_buffer(region(), &output, layout).unwrap();
    let sample_ticket = e.readback_buffer(&output, 0..buffer_size as u64).unwrap();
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
    let sample = unsafe { block(d.read_after(sample_ticket, &point)).unwrap().bytes };
    let row_bytes = 32;
    for layer in 0..3 {
        for row in 0..rows {
            let offset = base + layer * band + row * pitch;
            assert_eq!(
                &sample[offset..offset + row_bytes],
                &data[offset..offset + row_bytes],
                "layer {layer}, row {row}"
            );
        }
    }
    if try_packed {
        println!(
            "texel-aligned copy capability {texel_aligned}; pitch {pitch}, offset {base}, three distinct layers verified"
        );
    }
}
