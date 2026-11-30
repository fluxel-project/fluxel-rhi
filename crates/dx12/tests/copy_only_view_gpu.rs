//! Copy-only textures have no descriptor-view role while retaining transfer semantics.
#![cfg(all(windows, feature = "hardware-tests"))]

use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::{Dx12, Dx12Instance};
use std::sync::Arc;

#[path = "support/mod.rs"]
mod support;
use support::block;

const WIDTH: u32 = 4;
const HEIGHT: u32 = 4;
const READBACK_ROW: usize = 256;

#[test]
fn copy_only_textures_reject_views_and_preserve_transfer_bytes() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();

    // Source-only and destination-only allocations are valid transfer resources,
    // but neither has an API descriptor role.
    assert_copy_only_view_rejected(&device, TextureUsage::COPY_SRC);
    assert_copy_only_view_rejected(&device, TextureUsage::COPY_DST);

    let usage = TextureUsage::COPY_SRC | TextureUsage::COPY_DST;
    let source = copy_texture(&device, usage);
    let destination = copy_texture(&device, usage);
    assert_copy_only_view_rejected_for_texture(&device, &source);
    assert_copy_only_view_rejected_for_texture(&device, &destination);

    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let readback = device
        .create_buffer(&BufferDesc {
            label: None,
            size: (READBACK_ROW * HEIGHT as usize) as u64,
            usage: BufferUsage::COPY_DST | BufferUsage::MAP_READ,
            memory: MemoryClass::Readback,
        })
        .unwrap();
    let source_bytes = distinct_pixels();
    let mut encoder = device.encoder(lane).unwrap();
    encoder
        .write_texture(
            region(&source),
            TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: WIDTH * 4,
                rows_per_image: HEIGHT,
            },
            &source_bytes,
        )
        .unwrap();
    encoder
        .transition_resources(&[
            texture_barrier(
                &source,
                TextureUses {
                    stages: StageMask::EMPTY,
                    accesses: AccessMask::EMPTY,
                },
                TextureUses {
                    stages: StageMask::COPY,
                    accesses: AccessMask::COPY_READ,
                },
                ImageLayout::Common,
                ImageLayout::CopySrc,
            ),
            texture_barrier(
                &destination,
                TextureUses {
                    stages: StageMask::EMPTY,
                    accesses: AccessMask::EMPTY,
                },
                TextureUses {
                    stages: StageMask::COPY,
                    accesses: AccessMask::COPY_WRITE,
                },
                ImageLayout::Common,
                ImageLayout::CopyDst,
            ),
        ])
        .unwrap();
    encoder
        .copy_texture_support(&region(&source), &region(&destination))
        .unwrap();
    encoder
        .copy_texture(region(&source), region(&destination))
        .unwrap();
    encoder
        .transition_resources(&[texture_barrier(
            &destination,
            TextureUses {
                stages: StageMask::COPY,
                accesses: AccessMask::COPY_WRITE,
            },
            TextureUses {
                stages: StageMask::COPY,
                accesses: AccessMask::COPY_READ,
            },
            ImageLayout::CopyDst,
            ImageLayout::CopySrc,
        )])
        .unwrap();
    let layout = TexelCopyBufferLayout {
        offset: 0,
        bytes_per_row: READBACK_ROW as u32,
        rows_per_image: HEIGHT,
    };
    encoder
        .texture_to_buffer_support(&region(&destination), &readback, layout)
        .unwrap();
    encoder
        .texture_to_buffer(region(&destination), &readback, layout)
        .unwrap();
    let ticket = encoder
        .readback_buffer(&readback, 0..(READBACK_ROW * HEIGHT as usize) as u64)
        .unwrap();

    // SAFETY: this plan contains exactly the finished graphics-lane encoder.
    let plan = unsafe {
        SubmissionPlan::from_compiled(
            PlanId {
                device: device.id(),
                ordinal: 182_060,
            },
            Arc::from([StepDesc {
                lane,
                kind: StepKind::Commands,
                waits: vec![],
            }]),
        )
    };
    let step = plan.step(0);
    // SAFETY: the packet binds the finished encoder to its sole plan step.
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
        panic!("copy-only texture submission rejected");
    };
    let point = receipt.checkpoints.into_iter().next().unwrap().point;
    block(device.wait_completion(&point)).unwrap();
    // SAFETY: the accepted completion point covers the readback ticket.
    let bytes = unsafe { block(device.read_after(ticket, &point)).unwrap().bytes };
    for y in 0..HEIGHT as usize {
        let source_start = y * WIDTH as usize * 4;
        let readback_start = y * READBACK_ROW;
        assert_eq!(
            &bytes[readback_start..readback_start + WIDTH as usize * 4],
            &source_bytes[source_start..source_start + WIDTH as usize * 4],
            "row {y}"
        );
    }
    println!(
        "copy-only RGBA8 {WIDTH}x{HEIGHT}: {} readback bytes matched",
        source_bytes.len()
    );
}

fn assert_copy_only_view_rejected(device: &Device<Dx12>, usage: TextureUsage) {
    let texture = copy_texture(device, usage);
    assert_copy_only_view_rejected_for_texture(device, &texture);
}

fn assert_copy_only_view_rejected_for_texture(device: &Device<Dx12>, texture: &Texture<Dx12>) {
    let desc = view_desc();
    let default_error = device.texture_view_support(texture, &desc).unwrap_err();
    assert_eq!(
        default_error,
        Error::Unsupported("DX12 texture view has no descriptor role")
    );
    assert_eq!(
        device.create_view(texture, &desc).err(),
        Some(default_error),
        "default view creation must agree with its query"
    );
    for role in [
        TextureUsage::TEXTURE_BINDING,
        TextureUsage::STORAGE_BINDING,
        TextureUsage::RENDER_ATTACHMENT,
    ] {
        let query = device.texture_view_usage_support(texture, &desc, role);
        assert!(query.is_err(), "copy-only allocation accepted {role:?}");
        assert_eq!(
            query,
            device
                .create_texture_view_with_usage(texture, &desc, role)
                .as_ref()
                .map(|_| ())
                .map_err(Clone::clone),
            "explicit {role:?} view creation must agree with its query"
        );
    }
}

fn copy_texture(device: &Device<Dx12>, usage: TextureUsage) -> Texture<Dx12> {
    let desc = TextureDesc {
        label: None,
        dimension: TextureDimension::D2,
        extent: [WIDTH, HEIGHT, 1],
        array_layers: 1,
        format: TextureFormat::Rgba8Unorm,
        mip_levels: 1,
        samples: 1,
        usage,
        view_formats: vec![],
    };
    let Support::Supported(facts) = device.texture_support(&desc) else {
        panic!("copy-only RGBA8 allocation unsupported");
    };
    assert!(facts.compatible_view_formats.is_empty());
    device.create_texture(&desc).unwrap()
}

fn view_desc() -> TextureViewDesc {
    TextureViewDesc {
        format: TextureFormat::Rgba8Unorm,
        dimension: TextureViewDimension::D2,
        aspects: TextureAspects::COLOR,
        mips: 0..1,
        layers: 0..1,
    }
}

fn region(texture: &Texture<Dx12>) -> TextureRegion<'_, Dx12> {
    TextureRegion {
        texture,
        mip: 0,
        origin: [0, 0, 0],
        extent: [WIDTH, HEIGHT, 1],
        aspect: TextureAspects::COLOR,
    }
}

fn texture_barrier(
    texture: &Texture<Dx12>,
    from: TextureUses,
    to: TextureUses,
    from_layout: ImageLayout,
    to_layout: ImageLayout,
) -> ResourceTransition<'_, Dx12> {
    ResourceTransition::Texture(TextureBarrier {
        target: Subresources {
            texture,
            aspects: TextureAspects::COLOR,
            mips: 0..1,
            layers: 0..1,
        },
        usage: StateTransition { from, to },
        layout: Some((from_layout, to_layout)),
        ownership: None,
    })
}

fn distinct_pixels() -> Vec<u8> {
    (0..HEIGHT)
        .flat_map(|y| {
            (0..WIDTH).flat_map(move |x| {
                [
                    (x + y * WIDTH) as u8,
                    64 + x as u8,
                    128 + y as u8,
                    255 - (x + y * WIDTH) as u8,
                ]
            })
        })
        .collect()
}
