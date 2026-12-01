//! Rate qualification against multisampled raster attachments with GPU readback.

use super::*;

#[path = "../support/single_submission.rs"]
mod single_submission;

#[test]
fn per_draw_vrs_uses_attachment_sample_count() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let Some(caps) = device.capabilities().shading_rate else {
        eprintln!("SKIP: VRS unavailable");
        return;
    };
    for samples in [2, 4, 8] {
        let source_desc = attachment_desc(samples, 1);
        if let Support::Unsupported(reason) = device.texture_support(&source_desc) {
            eprintln!("SKIP: {samples}x R32Float attachment: {reason}");
            continue;
        }
        let mut rates = vec![ShadingRate::X1Y1];
        if samples <= 4 {
            rates.push(ShadingRate::X2Y2);
        }
        if caps.additional_rates && samples == 2 {
            rates.push(ShadingRate::X2Y4);
        }
        check_readback(&device, &source_desc, &rates);
    }
}

fn attachment_desc(samples: u32, layers: u32) -> TextureDesc {
    TextureDesc {
        label: None,
        dimension: TextureDimension::D2,
        extent: [WIDTH, HEIGHT, 1],
        array_layers: layers,
        format: TextureFormat::R32Float,
        mip_levels: 1,
        samples,
        usage: TextureUsage::RENDER_ATTACHMENT,
        view_formats: vec![],
    }
}

pub(super) fn check_additional_rate(device: &Device<Dx12>) {
    let source_desc = attachment_desc(2, 1);
    if let Support::Unsupported(reason) = device.texture_support(&source_desc) {
        eprintln!("SKIP: software adapter 2x R32Float attachment: {reason}");
        return;
    }
    check_readback(device, &source_desc, &[ShadingRate::X2Y4]);
}

fn check_readback(device: &Device<Dx12>, source_desc: &TextureDesc, rates: &[ShadingRate]) {
    let samples = source_desc.samples;
    let layers = rates.len() as u32;
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let domain = device.shading_rate().unwrap();
    let pipeline = block(device.raster_pipeline(pipeline_desc(device, samples))).unwrap();
    let multisampled = device.create_texture(source_desc).unwrap();
    let resolved = device
        .create_texture(&TextureDesc {
            usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::COPY_SRC,
            ..attachment_desc(1, layers)
        })
        .unwrap();
    let size = u64::from(layers) * LAYER_BYTES;
    let readback = device
        .create_buffer(&BufferDesc {
            label: None,
            size,
            usage: BufferUsage::COPY_DST | BufferUsage::MAP_READ,
            memory: MemoryClass::Readback,
        })
        .unwrap();
    let view = |texture, dimension, layer| {
        device
            .create_view(
                texture,
                &TextureViewDesc {
                    format: TextureFormat::R32Float,
                    dimension,
                    aspects: TextureAspects::COLOR,
                    mips: 0..1,
                    layers: layer..layer + 1,
                },
            )
            .unwrap()
    };
    let source_view = view(&multisampled, TextureViewDimension::D2, 0);
    let empty = TextureUses {
        stages: StageMask::EMPTY,
        accesses: AccessMask::EMPTY,
    };
    let color_write = TextureUses {
        stages: StageMask::COLOR_OUTPUT,
        accesses: AccessMask::COLOR_WRITE,
    };
    let copy_read = TextureUses {
        stages: StageMask::COPY,
        accesses: AccessMask::COPY_READ,
    };
    let mut encoder = device.encoder(lane).unwrap();
    encoder
        .transition_resources(&[
            tex_barrier(
                &multisampled,
                0..1,
                empty,
                color_write,
                ImageLayout::Undefined,
                ImageLayout::ColorAttachment,
            ),
            tex_barrier(
                &resolved,
                0..layers,
                empty,
                color_write,
                ImageLayout::Undefined,
                ImageLayout::ResolveDst,
            ),
        ])
        .unwrap();

    for (layer, &rate) in rates.iter().enumerate() {
        let dimension = if layers == 1 {
            TextureViewDimension::D2
        } else {
            TextureViewDimension::D2Array
        };
        let resolve_view = view(&resolved, dimension, layer as u32);
        let colors = [Some(ColorAttachment {
            view: AttachmentView::Texture(&source_view),
            resolve_target: Some(AttachmentView::Texture(&resolve_view)),
            load: LoadOp::Clear(ClearColor::Float([0.; 4])),
            store: StoreOp::Store,
        })];
        let mut pass = encoder
            .begin_raster(&RasterPassDesc {
                label: None,
                colors: &colors,
                depth_stencil: None,
                render_area: Rect {
                    x: 0,
                    y: 0,
                    width: WIDTH,
                    height: HEIGHT,
                },
                multiview_mask: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                secondary_inheritance: None,
            })
            .unwrap();
        pass.set_pipeline(&pipeline).unwrap();
        domain.set_rate(&mut pass, rate).unwrap();
        let rejected_rates: &[ShadingRate] = match samples {
            2 => &[ShadingRate::X4Y2, ShadingRate::X4Y4],
            4 => &[ShadingRate::X2Y4, ShadingRate::X4Y2, ShadingRate::X4Y4],
            8 => &[ShadingRate::X2Y2],
            _ => unreachable!("fixture sample count"),
        };
        for &rejected_rate in rejected_rates {
            assert_eq!(
                domain.set_rate(&mut pass, rejected_rate),
                Err(Error::Unsupported(
                    "DX12 shading rate for the pass sample count"
                ))
            );
        }
        pass.draw(0..3, 0..1).unwrap();
        pass.finish().unwrap();
    }

    encoder
        .transition_resources(&[tex_barrier(
            &resolved,
            0..layers,
            color_write,
            copy_read,
            ImageLayout::ResolveDst,
            ImageLayout::CopySrc,
        )])
        .unwrap();
    for layer in 0..layers {
        encoder
            .texture_to_buffer(
                TextureRegion {
                    texture: &resolved,
                    mip: 0,
                    origin: [0, 0, layer],
                    extent: [WIDTH, HEIGHT, 1],
                    aspect: TextureAspects::COLOR,
                },
                &readback,
                TexelCopyBufferLayout {
                    offset: u64::from(layer) * LAYER_BYTES,
                    bytes_per_row: ROW_PITCH,
                    rows_per_image: HEIGHT,
                },
            )
            .unwrap();
    }
    let ticket = encoder.readback_buffer(&readback, 0..size).unwrap();
    let point = single_submission::submit(device, lane, encoder.finish().unwrap());
    block(device.wait_completion(&point)).unwrap();
    // SAFETY: the waited point covers every private layer and its only writes.
    let bytes = unsafe { block(device.read_after(ticket, &point)) }
        .unwrap()
        .bytes;
    for (layer, &rate) in rates.iter().enumerate() {
        let pixel = |x: usize, y: usize| {
            let offset = layer * LAYER_BYTES as usize + y * ROW_PITCH as usize + x * 4;
            f32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
        };
        let values = [pixel(4, 4), pixel(5, 4), pixel(4, 5), pixel(5, 5)];
        match rate {
            ShadingRate::X1Y1 => assert_eq!(values, [76.5, 77.5, 92.5, 93.5]),
            ShadingRate::X2Y2 | ShadingRate::X2Y4 => {
                let coarse_value = values[0];
                let coarse_height = if rate == ShadingRate::X2Y4 { 4 } else { 2 };
                assert_ne!(coarse_value, 0.0);
                for y in 4..4 + coarse_height {
                    assert_eq!([pixel(4, y), pixel(5, y)], [coarse_value; 2]);
                }
                assert_ne!(pixel(6, 4), coarse_value);
                assert_ne!(pixel(4, 4 + coarse_height), coarse_value);
            }
            _ => unreachable!("only MSAA-qualified rates are tested"),
        }
        println!("{samples}x MSAA {rate:?}: resolved block {values:?}");
    }
}
