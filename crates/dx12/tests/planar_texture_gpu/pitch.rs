//! Tight and legacy-pitch buffer copies for the original chroma storage words.

use super::*;
use std::time::Duration;

#[test]
fn planar_chroma_exact_end_obeys_native_copy_alignment() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let caps = device.capabilities();
    let packed = caps.texel_aligned_color_copies;
    println!("Planar copy adapter unrestricted pitch = {packed}");
    for (format, enabled, texel_bytes) in [
        (TextureFormat::Nv12, caps.planar_nv12, 2_u32),
        (TextureFormat::P010, caps.planar_p010, 4_u32),
    ] {
        if !enabled {
            continue;
        }
        check_chroma_copy(&device, format, texel_bytes, 512, 256, true);
        check_chroma_copy(
            &device,
            format,
            texel_bytes,
            u64::from(texel_bytes),
            2 * texel_bytes,
            packed,
        );
    }
}

fn check_chroma_copy(
    device: &Device<Dx12>,
    format: TextureFormat,
    texel_bytes: u32,
    offset: u64,
    pitch: u32,
    admitted: bool,
) {
    let row_bytes = 2 * texel_bytes;
    let size = offset + u64::from(pitch + row_bytes);
    let size_usize = usize::try_from(size).unwrap();
    let layout = TexelCopyBufferLayout {
        offset,
        bytes_per_row: pitch,
        rows_per_image: 2,
    };
    let texture = device
        .create_texture(&TextureDesc {
            label: Some(format!("{format:?}-chroma-pitch-{pitch}")),
            dimension: TextureDimension::D2,
            extent: [8, 8, 1],
            array_layers: 1,
            format,
            mip_levels: 1,
            samples: 1,
            usage: TextureUsage::COPY_SRC | TextureUsage::COPY_DST,
            view_formats: vec![],
        })
        .unwrap();
    let plane = TextureAspects::PLANE_1;
    let region = || TextureRegion {
        texture: &texture,
        mip: 0,
        origin: [1, 1, 0],
        extent: [2, 2, 1],
        aspect: plane,
    };
    let create_buffer = |memory, usage, size| {
        device
            .create_buffer(&BufferDesc {
                label: None,
                size,
                memory,
                usage,
            })
            .unwrap()
    };
    let upload_usage = BufferUsage::COPY_SRC | BufferUsage::MAP_WRITE;
    let download_usage = BufferUsage::COPY_DST | BufferUsage::MAP_READ;
    let upload = create_buffer(MemoryClass::Upload, upload_usage, size);
    let download = create_buffer(MemoryClass::Readback, download_usage, size);
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let mut encoder = device.encoder(lane).unwrap();
    let upload_support = encoder.buffer_to_texture_support(&upload, layout, &region());
    let read_support = encoder.texture_to_buffer_support(&region(), &download, layout);
    println!(
        "{format:?} chroma upload/readback pitch {pitch}, offset {offset}, exact end {size}: {upload_support:?}/{read_support:?}"
    );
    if !admitted {
        assert_eq!(upload_support, Err(Error::InvalidRange));
        assert_eq!(read_support, Err(Error::InvalidRange));
        assert_eq!(
            device
                .encoder(lane)
                .unwrap()
                .buffer_to_texture(&upload, layout, region()),
            Err(Error::InvalidRange)
        );
        assert_eq!(
            device
                .encoder(lane)
                .unwrap()
                .texture_to_buffer(region(), &download, layout),
            Err(Error::InvalidRange)
        );
        return;
    }
    upload_support.unwrap();
    read_support.unwrap();
    let short_upload = create_buffer(MemoryClass::Upload, upload_usage, size - 1);
    let short_download = create_buffer(MemoryClass::Readback, download_usage, size - 1);
    assert_eq!(
        encoder.buffer_to_texture_support(&short_upload, layout, &region()),
        Err(Error::InvalidRange)
    );
    assert_eq!(
        encoder.texture_to_buffer_support(&region(), &short_download, layout),
        Err(Error::InvalidRange)
    );
    assert_eq!(
        device
            .encoder(lane)
            .unwrap()
            .buffer_to_texture(&short_upload, layout, region()),
        Err(Error::InvalidRange)
    );
    assert_eq!(
        device
            .encoder(lane)
            .unwrap()
            .texture_to_buffer(region(), &short_download, layout),
        Err(Error::InvalidRange)
    );

    let row_range = |row: u32| {
        let start = usize::try_from(offset + u64::from(row * pitch)).unwrap();
        start..start + row_bytes as usize
    };
    let expected = (0..2 * row_bytes)
        .map(|index| (index as u8).wrapping_mul(19).wrapping_add(0x31))
        .collect::<Vec<_>>();
    // SAFETY: owned fresh upload buffer, with no outstanding GPU work.
    let mut mapped = unsafe { block(device.map_buffer(&upload, 0..size, MapMode::Write)) }.unwrap();
    {
        let bytes = mapped.bytes_mut().unwrap();
        assert_eq!(bytes.len(), size_usize);
        for row in 0..2 {
            let start = (row * row_bytes) as usize;
            bytes[row_range(row)].copy_from_slice(&expected[start..start + row_bytes as usize]);
        }
    }
    mapped.flush(0..size).unwrap();
    mapped.unmap();

    let barrier = |from, to, before, after| {
        ResourceTransition::Texture(TextureBarrier {
            target: Subresources {
                texture: &texture,
                aspects: plane,
                mips: 0..1,
                layers: 0..1,
            },
            usage: StateTransition { from, to },
            layout: Some((before, after)),
            ownership: None,
        })
    };
    let unused = TextureUses {
        stages: StageMask::EMPTY,
        accesses: AccessMask::EMPTY,
    };
    let write = TextureUses {
        stages: StageMask::COPY,
        accesses: AccessMask::COPY_WRITE,
    };
    let read = TextureUses {
        stages: StageMask::COPY,
        accesses: AccessMask::COPY_READ,
    };
    encoder
        .transition_resources(&[barrier(
            unused,
            write,
            ImageLayout::Undefined,
            ImageLayout::CopyDst,
        )])
        .unwrap();
    encoder
        .buffer_to_texture(&upload, layout, region())
        .unwrap();
    encoder
        .transition_resources(&[barrier(
            write,
            read,
            ImageLayout::CopyDst,
            ImageLayout::CopySrc,
        )])
        .unwrap();
    encoder
        .texture_to_buffer(region(), &download, layout)
        .unwrap();
    let point = submit(device, lane, encoder.finish().unwrap());
    block(device.wait_completion_timeout(&point, Duration::from_secs(5))).unwrap();
    // SAFETY: the waited fence covers the only GPU access, and the buffer is private.
    let mut mapped =
        unsafe { block(device.map_buffer(&download, 0..size, MapMode::Read)) }.unwrap();
    mapped.invalidate(0..size).unwrap();
    for row in 0..2 {
        let start = (row * row_bytes) as usize;
        assert_eq!(
            &mapped.bytes()[row_range(row)],
            &expected[start..start + row_bytes as usize],
            "{format:?} chroma row {row}, pitch {pitch}, offset {offset}"
        );
    }
}
