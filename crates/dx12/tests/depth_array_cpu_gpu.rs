//! CPU upload and texture copy across array layers.
#![cfg(all(windows, feature = "hardware-tests"))]
use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::Dx12Instance;
use std::sync::Arc;
#[path = "support/mod.rs"]
mod support;
use support::block;
#[test]
fn depth_array_cpu_and_texture_roundtrip() {
    check(TextureFormat::Depth32Float, TextureAspects::DEPTH, 0);
}

#[test]
fn fresh_depth_only_load_clear_covers_full_then_partial_area() {
    let d = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let lane = d
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let depth = d
        .create_texture(&TextureDesc {
            label: None,
            dimension: TextureDimension::D2,
            extent: [8, 3, 1],
            array_layers: 1,
            format: TextureFormat::Depth32Float,
            mip_levels: 1,
            samples: 1,
            usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::COPY_SRC,
            view_formats: vec![],
        })
        .unwrap();
    let view = d
        .create_view(
            &depth,
            &TextureViewDesc {
                format: TextureFormat::Depth32Float,
                dimension: TextureViewDimension::D2,
                aspects: TextureAspects::DEPTH,
                mips: 0..1,
                layers: 0..1,
            },
        )
        .unwrap();
    let readback = d
        .create_buffer(&BufferDesc {
            label: None,
            size: 768,
            usage: BufferUsage::COPY_DST | BufferUsage::MAP_READ,
            memory: MemoryClass::Readback,
        })
        .unwrap();
    let mut e = d.encoder(lane).unwrap();
    e.transition_resources(&[ResourceTransition::Texture(TextureBarrier {
        target: Subresources {
            texture: &depth,
            aspects: TextureAspects::DEPTH,
            mips: 0..1,
            layers: 0..1,
        },
        usage: StateTransition {
            from: TextureUses {
                stages: StageMask::EMPTY,
                accesses: AccessMask::EMPTY,
            },
            to: TextureUses {
                stages: StageMask::FRAGMENT,
                accesses: AccessMask::DEPTH_WRITE,
            },
        },
        layout: Some((ImageLayout::Undefined, ImageLayout::DepthStencilAttachment)),
        ownership: None,
    })])
    .unwrap();
    for (area, clear) in [
        (
            Rect {
                x: 0,
                y: 0,
                width: 8,
                height: 3,
            },
            0.25,
        ),
        (
            Rect {
                x: 1,
                y: 1,
                width: 2,
                height: 1,
            },
            0.75,
        ),
    ] {
        let pass = e
            .begin_raster(&RasterPassDesc {
                label: None,
                colors: &[],
                depth_stencil: Some(DepthStencilAttachment {
                    view: AttachmentView::Texture(&view),
                    depth: Some((LoadOp::Clear(clear), StoreOp::Store)),
                    stencil: None,
                    depth_read_only: false,
                    stencil_read_only: false,
                }),
                render_area: area,
                multiview_mask: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                secondary_inheritance: None,
            })
            .unwrap();
        pass.finish().unwrap();
    }
    e.transition_resources(&[ResourceTransition::Texture(TextureBarrier {
        target: Subresources {
            texture: &depth,
            aspects: TextureAspects::DEPTH,
            mips: 0..1,
            layers: 0..1,
        },
        usage: StateTransition {
            from: TextureUses {
                stages: StageMask::FRAGMENT,
                accesses: AccessMask::DEPTH_WRITE,
            },
            to: TextureUses {
                stages: StageMask::COPY,
                accesses: AccessMask::COPY_READ,
            },
        },
        layout: Some((ImageLayout::DepthStencilAttachment, ImageLayout::CopySrc)),
        ownership: None,
    })])
    .unwrap();
    e.texture_to_buffer(
        TextureRegion {
            texture: &depth,
            mip: 0,
            origin: [0, 0, 0],
            extent: [8, 3, 1],
            aspect: TextureAspects::DEPTH,
        },
        &readback,
        TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: 256,
            rows_per_image: 3,
        },
    )
    .unwrap();
    let ticket = e.readback_buffer(&readback, 0..768).unwrap();
    // SAFETY: this single commands step matches the encoder's Direct lane.
    let plan = unsafe {
        SubmissionPlan::from_compiled(
            PlanId {
                device: d.id(),
                ordinal: 99_533,
            },
            Arc::from([StepDesc {
                lane,
                kind: StepKind::Commands,
                waits: vec![],
            }]),
        )
    };
    let step = plan.step(0);
    // SAFETY: the work is submitted once on this device's matching lane.
    let SubmitOutcome::Accepted(receipt) = (unsafe {
        d.queue().submit(SubmitPacket {
            plan,
            steps: vec![BoundStep {
                step,
                payload: StepPayload::Commands(vec![e.finish().unwrap()]),
            }],
            completion: CompletionRequest::End,
        })
    }) else {
        panic!("depth-clear submission rejected")
    };
    let point = receipt.checkpoints.into_iter().next().unwrap().point;
    block(d.wait_completion(&point)).unwrap();
    // SAFETY: the checkpoint covers the recorded depth readback.
    let bytes = unsafe { block(d.read_after(ticket, &point)).unwrap().bytes };
    for y in 0..3 {
        for x in 0..8 {
            let value = f32::from_le_bytes(
                bytes[y * 256 + x * 4..y * 256 + x * 4 + 4]
                    .try_into()
                    .unwrap(),
            );
            let expected = if y == 1 && (1..3).contains(&x) {
                0.75
            } else {
                0.25
            };
            assert_eq!(value, expected, "({x},{y})");
        }
    }
    println!("depth-only load clear preserved 0.25 outside the 0.75 rectangle");
}
fn check(format: TextureFormat, aspect: TextureAspects, index: u64) {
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
            extent: [8, 3, 1],
            array_layers: 3,
            format,
            mip_levels: 1,
            samples: 1,
            usage: TextureUsage::COPY_DST | TextureUsage::COPY_SRC,
            view_formats: vec![],
        })
        .unwrap();
    let mut e = d.encoder(lane).unwrap();
    let mut data = vec![0u8; 2304];
    for y in 0..3 {
        for x in 0..8 {
            if aspect == TextureAspects::STENCIL {
                data[y * 256 + x] = (x + y * 8 + 1) as u8;
            } else {
                let p = y * 256 + x * 4;
                data[p..p + 4].copy_from_slice(&(((x + y * 8) as f32 / 64.0).to_le_bytes()));
            }
        }
    }
    let (first, rest) = data.split_at_mut(768);
    rest[..768].copy_from_slice(first);
    rest[768..].copy_from_slice(first);
    for layer in 0..3 {
        for row in 0..3 {
            let offset = layer * 768 + row * 256;
            data[offset..offset + 4]
                .copy_from_slice(&(0.125f32 * (layer + 1) as f32).to_le_bytes());
        }
    }
    e.write_texture(
        TextureRegion {
            texture: &tex,
            mip: 0,
            origin: [0, 0, 0],
            extent: [8, 3, 3],
            aspect,
        },
        TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: 256,
            rows_per_image: 3,
        },
        &data,
    )
    .unwrap();
    let output = d
        .create_buffer(&BufferDesc {
            label: None,
            size: 2304,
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
                stages: StageMask::FRAGMENT,
                accesses: AccessMask::DEPTH_WRITE,
            },
            to: TextureUses {
                stages: StageMask::COPY,
                accesses: AccessMask::COPY_READ,
            },
        },
        layout: Some((ImageLayout::DepthStencilAttachment, ImageLayout::CopySrc)),
        ownership: None,
    })])
    .unwrap();
    let target = d
        .create_texture(&TextureDesc {
            label: None,
            dimension: TextureDimension::D2,
            extent: [8, 3, 1],
            array_layers: 3,
            format,
            mip_levels: 1,
            samples: 1,
            usage: TextureUsage::COPY_DST | TextureUsage::COPY_SRC,
            view_formats: vec![],
        })
        .unwrap();
    e.transition_resources(&[ResourceTransition::Texture(TextureBarrier {
        target: Subresources {
            texture: &target,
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
    })])
    .unwrap();
    e.copy_texture(
        TextureRegion {
            texture: &tex,
            mip: 0,
            origin: [0, 0, 0],
            extent: [8, 3, 3],
            aspect,
        },
        TextureRegion {
            texture: &target,
            mip: 0,
            origin: [0, 0, 0],
            extent: [8, 3, 3],
            aspect,
        },
    )
    .unwrap();
    e.transition_resources(&[ResourceTransition::Texture(TextureBarrier {
        target: Subresources {
            texture: &target,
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
    e.texture_to_buffer(
        TextureRegion {
            texture: &target,
            mip: 0,
            origin: [0, 0, 0],
            extent: [8, 3, 3],
            aspect,
        },
        &output,
        TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: 256,
            rows_per_image: 3,
        },
    )
    .unwrap();
    let sample_ticket = e.readback_buffer(&output, 0..2304).unwrap();
    let plan = unsafe {
        SubmissionPlan::from_compiled(
            PlanId {
                device: d.id(),
                ordinal: 99530 + index as u64,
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
    let row_bytes = if aspect == TextureAspects::STENCIL {
        8
    } else {
        32
    };
    for layer in 0..3 {
        for row in 0..3 {
            let offset = layer * 768 + row * 256;
            assert_eq!(
                &sample[offset..offset + row_bytes],
                &data[offset..offset + row_bytes],
                "layer {layer}, row {row}"
            );
        }
    }
}
