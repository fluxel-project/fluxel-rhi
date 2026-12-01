//! Secondary-bundle witnesses for WGSL vertex and instance index lowering.

use super::*;
use fluxel_rhi_dx12::Dx12;

pub(super) fn signature() -> SecondaryRasterDesc {
    SecondaryRasterDesc {
        color_formats: vec![Some(TextureFormat::Rgba8Unorm)],
        depth_stencil_format: None,
        samples: 1,
        multiview_mask: None,
    }
}

pub(super) fn record<'a>(
    device: &'a Device<Dx12>,
    pipeline: &RasterPipeline<Dx12>,
    indices: &Buffer<Dx12>,
    indexed: bool,
    base_vertex: i32,
    signature: &SecondaryRasterDesc,
) -> (SecondaryDomain<'a, Dx12>, SecondaryRasterWork<Dx12>) {
    let domain = device.secondary().unwrap();
    let mut bundle = domain.begin(signature).unwrap();
    bundle.set_pipeline(pipeline).unwrap();
    bundle
        .viewport(Viewport {
            x: 0.0,
            y: 0.0,
            width: 16.0,
            height: 16.0,
            min_depth: 0.0,
            max_depth: 1.0,
        })
        .unwrap();
    bundle
        .scissor(Rect {
            x: 0,
            y: 0,
            width: 16,
            height: 16,
        })
        .unwrap();
    if indexed {
        bundle
            .set_index_buffer(indices, 0..8, IndexFormat::Uint16)
            .unwrap();
        bundle.draw_indexed(1..4, base_vertex, 9..10).unwrap();
    } else {
        bundle.draw(5..8, 9..10).unwrap();
    }
    let work = domain.finish(bundle).unwrap();
    (domain, work)
}

/// Compares the device-selected WGSL profile with the test-only legacy
/// root-constant profile. The indexed bundle uses a nonzero index start,
/// negative base vertex, and nonzero first instance.
#[test]
fn wgsl_vertex_instance_aggregate_helper_secondary_matches_legacy_profile() {
    let run_profile = || {
        for indexed in [false, true] {
            super::run(indexed, 0, false, indexed);
            super::run_inner_mode(indexed, 0, false, indexed, None, true);
        }
    };
    if std::env::var_os("FLUXEL_DX12_TEST_VERTEX_OFFSET_ROOT").is_none() {
        run_profile();
    }
    counted::with_legacy_offset_root(
        "secondary::wgsl_vertex_instance_aggregate_helper_secondary_matches_legacy_profile",
        run_profile,
    );
}
