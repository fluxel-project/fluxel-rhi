//! Query and bound raster recording refusal parity for counted indirect draws.

use super::*;
use fluxel_rhi_dx12::Dx12;

pub(super) fn assert_rejections(
    device: &Device<Dx12>,
    lane: LaneId,
    pipeline: &RasterPipeline<Dx12>,
    view: &TextureView<Dx12>,
    indexed: bool,
) {
    let size = 80;
    let buffer = |device: &Device<Dx12>, usage| {
        device
            .create_buffer(&BufferDesc {
                label: None,
                size,
                usage,
                memory: MemoryClass::Device,
            })
            .unwrap()
    };
    let shared = buffer(device, BufferUsage::INDIRECT);
    let copy_only = buffer(device, BufferUsage::COPY_DST);
    let foreign_device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let foreign = buffer(&foreign_device, BufferUsage::INDIRECT);
    let stride = if indexed { 20 } else { 16 };
    let args = (&shared, 12);
    let count = (&shared, 64);
    let color = [Some(ColorAttachment {
        view: AttachmentView::Texture(view),
        resolve_target: None,
        load: LoadOp::Load,
        store: StoreOp::Store,
    })];
    let descriptor = RasterPassDesc {
        label: None,
        colors: &color,
        depth_stencil: None,
        render_area: Rect {
            x: 0,
            y: 0,
            width: 16,
            height: 16,
        },
        multiview_mask: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        secondary_inheritance: None,
    };
    let extras = device.raster_extras().unwrap();

    for (label, args, count, maximum, stride, error) in [
        (
            "unaligned argument offset",
            (&shared, 2),
            count,
            2,
            stride,
            Error::InvalidRange,
        ),
        (
            "unaligned count offset",
            args,
            (&shared, 66),
            2,
            stride,
            Error::InvalidRange,
        ),
        (
            "argument range beyond buffer",
            (&shared, size - 4),
            count,
            2,
            stride,
            Error::InvalidRange,
        ),
        (
            "argument offset plus length overflows",
            (&shared, u64::MAX - 3),
            count,
            2,
            stride,
            Error::InvalidRange,
        ),
        (
            "count range beyond buffer with zero maximum",
            args,
            (&shared, size),
            0,
            0,
            Error::InvalidRange,
        ),
        (
            "count offset plus length overflows",
            args,
            (&shared, u64::MAX - 3),
            2,
            stride,
            Error::InvalidRange,
        ),
        (
            "argument buffer lacks INDIRECT",
            (&copy_only, 12),
            count,
            2,
            stride,
            Error::InvalidRange,
        ),
        (
            "count buffer lacks INDIRECT",
            args,
            (&copy_only, 64),
            2,
            stride,
            Error::InvalidRange,
        ),
        (
            "argument stride below indexed/nonindexed record minimum",
            args,
            count,
            2,
            stride - 4,
            Error::InvalidRange,
        ),
        (
            "unaligned argument stride",
            args,
            count,
            2,
            stride + 2,
            Error::InvalidRange,
        ),
        (
            "foreign argument buffer",
            (&foreign, 12),
            count,
            2,
            stride,
            Error::WrongDevice,
        ),
        (
            "foreign count buffer",
            args,
            (&foreign, 64),
            2,
            stride,
            Error::WrongDevice,
        ),
    ] {
        let query =
            device.multi_draw_count_support(pipeline, args, count, maximum, stride, indexed);
        assert_eq!(query, Err(error), "{label}: query");
        // Backend recording errors can poison a pass, so each refusal is isolated.
        let mut encoder = device.encoder(lane).unwrap();
        let mut pass = encoder.begin_raster(&descriptor).unwrap();
        pass.set_pipeline(pipeline).unwrap();
        assert_eq!(
            extras.multi_draw_count(
                &mut pass, args.0, args.1, count.0, count.1, maximum, stride, indexed
            ),
            query.map(drop),
            "{label}: recording",
        );
    }
    println!("counted draw query and recording matched 12 refusal cases, indexed={indexed}");
}
