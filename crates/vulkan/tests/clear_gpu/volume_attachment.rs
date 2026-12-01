//! A 3D slice attachment only writes its selected depth slice.

use super::*;

#[test]
fn color_attachment_at_nonzero_volume_mip_preserves_neighbor_slices() {
    let device = block_on(VulkanInstance::new().unwrap().open_default()).unwrap();
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let format = TextureFormat::Rgba8UnormSrgb;
    let texture = device
        .create_texture(&TextureDesc {
            label: None,
            dimension: TextureDimension::D3,
            extent: [8, 8, 8],
            array_layers: 1,
            format: TextureFormat::Rgba8Unorm,
            mip_levels: 2,
            samples: 1,
            usage: TextureUsage::RENDER_ATTACHMENT
                | TextureUsage::COPY_DST
                | TextureUsage::COPY_SRC,
            view_formats: vec![format],
        })
        .unwrap();
    device
        .texture_3d_attachment_slice_support(&texture, format, 1, 2)
        .unwrap();
    assert!(matches!(
        device.texture_3d_attachment_slice_support(&texture, format, 1, 4),
        Err(Error::InvalidRange)
    ));
    assert!(matches!(
        device.create_texture_3d_attachment_slice(&texture, format, 1, 4),
        Err(Error::InvalidRange)
    ));
    assert!(matches!(
        device.texture_3d_attachment_slice_support(&texture, TextureFormat::Rgba8Uint, 1, 2),
        Err(Error::Unsupported(_))
    ));
    let view = device
        .create_texture_3d_attachment_slice(&texture, format, 1, 2)
        .unwrap();
    assert_eq!(view.usage(), Some(TextureUsage::RENDER_ATTACHMENT));
    let output = device
        .create_buffer(&BufferDesc {
            label: None,
            size: 4096,
            usage: BufferUsage::COPY_DST | BufferUsage::MAP_READ,
            memory: MemoryClass::Readback,
        })
        .unwrap();

    let region = || TextureRegion {
        texture: &texture,
        mip: 1,
        origin: [0, 0, 0],
        extent: [4, 4, 4],
        aspect: TextureAspects::COLOR,
    };
    let seed = (0..4u8)
        .flat_map(|slice| [11, 23, 71 + slice, 133].repeat(16))
        .collect::<Vec<_>>();
    let scope = |stages, accesses| TextureUses { stages, accesses };
    let render = scope(StageMask::COLOR_OUTPUT, AccessMask::COLOR_WRITE);
    let barrier = |from, to, layouts| {
        ResourceTransition::Texture(TextureBarrier {
            target: Subresources {
                texture: &texture,
                aspects: TextureAspects::COLOR,
                mips: 1..2,
                layers: 0..1,
            },
            usage: StateTransition { from, to },
            layout: Some(layouts),
            ownership: None,
        })
    };
    let mut encoder = device.encoder(lane).unwrap();
    encoder
        .write_texture(
            region(),
            TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: 16,
                rows_per_image: 4,
            },
            &seed,
        )
        .unwrap();
    encoder
        .transition_resources(&[barrier(
            scope(StageMask::COPY, AccessMask::COPY_WRITE),
            render,
            (ImageLayout::Common, ImageLayout::ColorAttachment),
        )])
        .unwrap();
    let colors = [Some(ColorAttachment {
        view: AttachmentView::Texture(&view),
        resolve_target: None,
        load: LoadOp::Clear(ClearColor::Float([0.25, 0.0, 1.0, 1.0])),
        store: StoreOp::Store,
    })];
    encoder
        .begin_raster(&RasterPassDesc {
            label: None,
            colors: &colors,
            depth_stencil: None,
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
    encoder
        .transition_resources(&[barrier(
            render,
            scope(StageMask::COPY, AccessMask::COPY_READ),
            (ImageLayout::ColorAttachment, ImageLayout::CopySrc),
        )])
        .unwrap();
    encoder
        .texture_to_buffer(
            region(),
            &output,
            TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: 256,
                rows_per_image: 4,
            },
        )
        .unwrap();
    let ticket = encoder.readback_buffer(&output, 0..4096).unwrap();
    let id = PlanId {
        device: device.id(),
        ordinal: 755321,
    };
    // SAFETY: all work is recorded for this device's graphics lane.
    let plan = unsafe {
        SubmissionPlan::from_compiled(
            id,
            Arc::from([StepDesc {
                lane,
                kind: StepKind::Commands,
                waits: vec![],
            }]),
        )
    };
    let step = plan.step(0);
    // SAFETY: the one-shot work is bound to its recording lane.
    let result = unsafe {
        device.queue().submit(SubmitPacket {
            plan,
            steps: vec![BoundStep {
                step,
                payload: StepPayload::Commands(vec![encoder.finish().unwrap()]),
            }],
            completion: CompletionRequest::End,
        })
    };
    let SubmitOutcome::Accepted(receipt) = result else {
        panic!("submission rejected")
    };
    let point = &receipt.checkpoints[0].point;
    block_on(device.wait_completion(point)).unwrap();
    // SAFETY: this checkpoint covers the requested readback.
    let bytes = unsafe { block_on(device.read_after(ticket, point)).unwrap().bytes };
    for slice in 0..4 {
        let expected = if slice == 2 {
            [137, 0, 255, 255]
        } else {
            [11, 23, 71 + slice as u8, 133]
        };
        for row in 0..4 {
            let start = (slice * 4 + row) * 256;
            for pixel in bytes[start..start + 16].chunks_exact(4) {
                assert_eq!(pixel, expected, "slice {slice}, row {row}");
            }
        }
    }
}
