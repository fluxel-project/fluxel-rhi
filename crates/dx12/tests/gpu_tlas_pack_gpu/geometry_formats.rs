//! Real DXR geometry decoding for tightly packed and interleaved positions.

use super::*;
use refit::{AT_ORIGIN, BUILD_READ, BUILD_WRITE, TRACE, barrier, instance, scratch};

#[derive(Clone, Copy)]
enum Encoding {
    F32,
    F16,
    Snorm16,
    Unorm16,
    Snorm8,
    Unorm8,
    Rgb10a2,
}

impl Encoding {
    fn positions(self, components: usize) -> (Vec<u8>, u64, f32, u32) {
        let (points, translation) = match self {
            Self::Snorm16 | Self::Snorm8 => ([[-1, -1], [0, -1], [-1, 0]], 0.75),
            _ => ([[0, 0], [1, 0], [0, 1]], -0.25),
        };
        let alignment = match self {
            Self::F32 | Self::Rgb10a2 => 4,
            Self::F16 | Self::Snorm16 | Self::Unorm16 => 2,
            Self::Snorm8 | Self::Unorm8 => 1,
        };
        let stride = if matches!(self, Self::Rgb10a2) {
            4
        } else {
            components as u64 * u64::from(alignment)
        };
        let mut data = vec![0; alignment as usize];
        for [x, y] in points {
            if matches!(self, Self::Rgb10a2) {
                let word = x as u32 * 1023 | (y as u32 * 1023) << 10 | 3 << 30;
                data.extend(word.to_le_bytes());
                continue;
            }
            for v in [x, y, 0, 1].into_iter().take(components) {
                match self {
                    Self::F32 => data.extend((v as f32).to_le_bytes()),
                    Self::F16 => data.extend((if v == 0 { 0u16 } else { 0x3c00 }).to_le_bytes()),
                    Self::Snorm16 => data.extend((v as i16 * i16::MAX).to_le_bytes()),
                    Self::Unorm16 => data.extend((v as u16 * u16::MAX).to_le_bytes()),
                    Self::Snorm8 => data.push((v as i8 * i8::MAX) as u8),
                    Self::Unorm8 => data.push(v as u8 * u8::MAX),
                    Self::Rgb10a2 => unreachable!(),
                }
            }
        }
        (data, stride, translation, alignment)
    }
}

#[test]
fn dxr_triangle_vertex_layouts_match_traversal() {
    use Encoding::*;
    use VertexFormat as V;
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    if !device.capabilities().ray_query {
        eprintln!("SKIP: DXR 1.1 inline traversal unavailable");
        return;
    }
    let ray = device.ray().unwrap();
    let lane = graphics_lane(&device);
    let mut e = device.encoder(lane).unwrap();
    let formats = [
        (V::Float32(2), F32, 2),
        (V::Float32(3), F32, 3),
        (V::Float16(2), F16, 2),
        (V::Float16(3), F16, 3),
        (V::Float16(4), F16, 4),
        (V::Snorm16(2), Snorm16, 2),
        (V::Snorm16(3), Snorm16, 3),
        (V::Snorm16(4), Snorm16, 4),
        (V::Unorm16(2), Unorm16, 2),
        (V::Unorm16(3), Unorm16, 3),
        (V::Unorm16(4), Unorm16, 4),
        (V::Snorm8(2), Snorm8, 2),
        (V::Snorm8(3), Snorm8, 3),
        (V::Snorm8(4), Snorm8, 4),
        (V::Unorm8(2), Unorm8, 2),
        (V::Unorm8(3), Unorm8, 3),
        (V::Unorm8(4), Unorm8, 4),
        (V::Rgb10a2Unorm, Rgb10a2, 4),
    ];
    let mut tickets = Vec::new();
    for (format, encoding, components) in formats {
        let (data, stride, shift, alignment) = encoding.positions(components);
        let packed = matches!(encoding, Rgb10a2);
        let layout = ray.triangle_vertex_layout(format).unwrap();
        let bytes = if packed {
            4
        } else {
            components.min(3) as u32 * alignment
        };
        assert_eq!(layout.position_bytes, bytes, "{format:?}");
        assert_eq!(
            (layout.offset_alignment, layout.stride_alignment),
            (alignment, alignment),
            "{format:?}"
        );
        assert_eq!(layout.required_stride, packed.then_some(4), "{format:?}");
        let size = data.len() as u64;
        let vertices = buffer(
            &device,
            size,
            BufferUsage::COPY_DST | BufferUsage::ACCEL_BUILD_INPUT,
        );
        e.write_buffer(&vertices, 0, &data).unwrap();
        to_accel_read(&mut e, &vertices, size, NO_BUFFER_ACCESS);
        let make_blas = |vertices: &Buffer<Dx12>, stride| AccelerationDesc {
            input: AccelerationInput::Blas(vec![AccelerationGeometry::Triangles {
                vertices: vertices.clone(),
                vertex_offset: u64::from(alignment),
                vertex_count: 3,
                vertex_format: format,
                stride,
                indices: None,
                opaque: true,
            }]),
            fast_trace: true,
            allow_update: false,
        };
        if packed {
            let padded = buffer(&device, 28, BufferUsage::ACCEL_BUILD_INPUT);
            assert_eq!(
                ray.sizes(&make_blas(&padded, 8)).unwrap_err(),
                Error::InvalidRange
            );
        }
        let desc = make_blas(&vertices, stride);
        let blas = ray.create_acceleration(&desc).unwrap();
        let storage = scratch(&device, &ray, &mut e, &desc);
        ray.build(&mut e, &blas, &storage, &desc).unwrap();
        barrier(&mut e, &blas, BUILD_WRITE, BUILD_READ);

        let mut desc = instance(&blas, shift);
        desc.allow_update = false;
        let AccelerationInput::Tlas(instances) = &mut desc.input else {
            unreachable!()
        };
        instances[0].transform[1][3] = shift;
        let tlas = ray.create_acceleration(&desc).unwrap();
        let storage = scratch(&device, &ray, &mut e, &desc);
        ray.build(&mut e, &tlas, &storage, &desc).unwrap();
        barrier(&mut e, &tlas, BUILD_WRITE, TRACE);
        let ticket = traversal::record_query(&device, &mut e, &tlas, 6);
        tickets.push((format, stride, ticket));
    }
    let point = submission::submit(&device, lane, e.finish().unwrap());
    block(device.wait_completion(&point)).unwrap();
    for (format, stride, ticket) in tickets {
        println!("DXR vertex {format:?}, stride {stride}");
        traversal::check_query(&device, &point, ticket, &AT_ORIGIN);
    }
}
