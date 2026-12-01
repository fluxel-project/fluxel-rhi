//! Counted-indirect route facts and GPU witnesses for the vertex-index fixture.

use super::*;
use fluxel_rhi_dx12::Dx12;
use std::process::Command;

const LEGACY_VERTEX_OFFSET_ROOT: &str = "FLUXEL_DX12_TEST_VERTEX_OFFSET_ROOT";

#[derive(Clone, Copy)]
pub(super) struct Batch {
    pub(super) count: u32,
    pub(super) stride: u32,
    pub(super) offset: u64,
    pub(super) counted: bool,
    pub(super) gpu_count: bool,
    pub(super) upload: bool,
    pub(super) count_offset: u64,
}

#[test]
fn wgsl_multi_draw_large_count_readback() {
    run_batch(Batch {
        count: 10_000,
        stride: 16,
        offset: 0,
        counted: false,
        gpu_count: false,
        upload: false,
        count_offset: 0,
    });
}

#[test]
fn wgsl_packing_offset_stride_and_gpu_count_chunk_boundary() {
    with_legacy_offset_root(
        "counted::wgsl_packing_offset_stride_and_gpu_count_chunk_boundary",
        || {
            for indexed in [false, true] {
                for stride in [if indexed { 20 } else { 16 }, 32] {
                    super::run_inner(
                        indexed,
                        4,
                        false,
                        indexed,
                        Some(Batch {
                            count: 257,
                            stride,
                            offset: 12,
                            counted: false,
                            gpu_count: false,
                            upload: false,
                            count_offset: 0,
                        }),
                    );
                }
            }
            for (indexed, negative) in [(false, false), (true, true)] {
                super::run_inner(
                    indexed,
                    4,
                    false,
                    negative,
                    Some(Batch {
                        count: 257,
                        stride: 32,
                        offset: 28,
                        counted: true,
                        gpu_count: true,
                        upload: false,
                        count_offset: 20,
                    }),
                );
            }
            // One record beyond the native dispatch-x limit. The GPU writes count=1;
            // the last record has a different color, catching an unclamped second chunk.
            super::run_inner(
                false,
                4,
                false,
                false,
                Some(Batch {
                    count: 65_535 * 64 + 1,
                    stride: 16,
                    offset: 12,
                    counted: true,
                    gpu_count: true,
                    upload: false,
                    count_offset: 0,
                }),
            );
        },
    );
}

#[test]
fn wgsl_counted_indirect_upload_arguments_copy() {
    with_legacy_offset_root(
        "counted::wgsl_counted_indirect_upload_arguments_copy",
        || {
            for indexed in [false, true] {
                run_upload_counted(3, indexed);
                super::run_inner(indexed, 3, false, indexed, None);
            }
        },
    );
}

#[test]
fn wgsl_counted_indirect_upload_arguments_pack() {
    with_legacy_offset_root(
        "counted::wgsl_counted_indirect_upload_arguments_pack",
        || run_upload_counted(257, false),
    );
}

pub(super) fn with_legacy_offset_root(name: &str, run: impl FnOnce()) {
    if std::env::var_os(LEGACY_VERTEX_OFFSET_ROOT).is_some() {
        run();
        return;
    }
    let output = Command::new(std::env::current_exe().unwrap())
        .arg("--exact")
        .arg(name)
        .arg("--nocapture")
        .env(LEGACY_VERTEX_OFFSET_ROOT, "1")
        .output()
        .unwrap();
    print!("{}", String::from_utf8_lossy(&output.stdout));
    eprint!("{}", String::from_utf8_lossy(&output.stderr));
    assert!(
        output.status.success(),
        "legacy vertex-offset child test failed"
    );
    assert!(
        String::from_utf8_lossy(&output.stdout).contains("running 1 test"),
        "legacy vertex-offset child test did not run exactly one test"
    );
}

fn run_upload_counted(count: u32, indexed: bool) {
    super::run_inner(
        indexed,
        4,
        false,
        indexed,
        Some(Batch {
            count,
            stride: if indexed { 20 } else { 16 },
            offset: 16,
            counted: true,
            gpu_count: false,
            upload: true,
            count_offset: 0,
        }),
    );
}

pub(super) fn assert_contract(
    device: &Device<Dx12>,
    pipeline: &RasterPipeline<Dx12>,
    args: &Buffer<Dx12>,
    args_offset: u64,
    count_offset: u64,
    maximum: u32,
    stride: u32,
    indexed: bool,
    native: bool,
    upload: bool,
) {
    let route = device
        .multi_draw_count_support(
            pipeline,
            (args, args_offset),
            (args, count_offset),
            maximum,
            stride,
            indexed,
        )
        .unwrap()
        .unwrap();
    let plan = device
        .multi_draw_count_plan(pipeline, maximum, stride, indexed)
        .unwrap()
        .unwrap();
    println!(
        "counted indirect route {route:?}, native batches {} (maximum {maximum}, stride {stride}, indexed {indexed}, upload {upload})",
        plan.native_batches,
    );
    assert_eq!(route, plan.route);
    assert!(route.native_count);
    assert!(!route.splits_raster_pass);
    let adjusts_indices = !native
        && (std::env::var_os(LEGACY_VERTEX_OFFSET_ROOT).is_some()
            || route.preprocess != IndirectCountPreprocess::None);
    if !adjusts_indices {
        assert_eq!(route.preprocess, IndirectCountPreprocess::None);
        assert!(!route.uses_temporary_resources);
        assert_eq!(route.recording, IndirectCountRecording::Fixed);
    } else if maximum <= 3 {
        assert_eq!(route.preprocess, IndirectCountPreprocess::CopyArguments);
        assert!(route.uses_temporary_resources);
        assert_eq!(route.recording, IndirectCountRecording::PerRecord);
    } else {
        assert_eq!(route.preprocess, IndirectCountPreprocess::ComputeArguments);
        assert!(route.uses_temporary_resources);
        assert_eq!(route.recording, IndirectCountRecording::PerBatch);
    }
    assert_eq!(
        plan.native_batches,
        if adjusts_indices && maximum == 65_535 * 64 + 1 {
            2
        } else {
            1
        }
    );
}

fn run_batch(batch: Batch) {
    super::run_inner(false, 4, false, false, Some(batch));
}

/// Records the GPU argument and count writer before its indirect consumer.
pub(super) fn write_gpu_arguments(
    d: &Device<Dx12>,
    e: &mut CommandEncoder<Dx12>,
    args: &Buffer<Dx12>,
    args_size: u64,
    batch: Option<Batch>,
    indexed: bool,
    indirect: u8,
) {
    let gl = d
        .create_bind_group_layout(&BindGroupLayoutDesc {
            label: None,
            entries: vec![BindGroupLayoutEntry {
                binding: 0,
                visibility: vec![ShaderStage::Compute],
                ty: BindingType::StorageBuffer {
                    dynamic_offset: false,
                    min_size: 52,
                    access: StorageAccess::ReadWrite,
                },
                count: BindingCount::One,
                partially_bound: false,
                nonuniform_indexing: false,
            }],
        })
        .unwrap();
    let group = d
        .create_bind_group(&BindGroupDesc {
            label: None,
            layout: &gl,
            entries: &[BindGroupEntry {
                binding: 0,
                resource: BindingResource::StorageBufferView {
                    buffer: args,
                    range: 0..52,
                    view: StorageBufferView::Raw,
                },
            }],
        })
        .unwrap();
    let layout = d
        .create_pipeline_layout(&PipelineLayoutDesc {
            label: None,
            groups: &[&gl],
            push_constants: &[],
        })
        .unwrap();
    let code = if let Some(batch) = batch.filter(|batch| batch.gpu_count) {
        format!("a[{}]=1u;", batch.count_offset / 4)
    } else if indexed {
        "a[0]=3u; a[1]=1u; a[2]=0u; a[3]=4294967295u; a[4]=9u; a[6]=3u; a[7]=1u; a[8]=0u; a[9]=4294967295u; a[10]=10u;".to_owned()
    } else {
        "a[0]=3u; a[1]=1u; a[2]=5u; a[3]=9u; a[5]=3u; a[6]=1u; a[7]=5u; a[8]=10u;".to_owned()
    };
    let count_write = if indirect == 3 { "a[12]=2u;" } else { "" };
    let source = format!(
        "@group(0) @binding(0) var<storage, read_write> a: array<u32>; @compute @workgroup_size(1) fn main() {{ {code} {count_write} }}"
    );
    let shader = block_on(d.shader(ShaderDesc {
        label: None,
        format: ShaderFormat::Wgsl,
        bytes: Arc::from(source.into_bytes()),
        entries: vec![ShaderEntryPoint {
            name: "main".into(),
            stage: ShaderStage::Compute,
            workgroup_size: Some([1, 1, 1]),
        }],
        required_features: vec![],
    }))
    .unwrap();
    let compute = block_on(d.compute().unwrap().create_pipeline(ComputePipelineDesc {
        label: None,
        layout,
        compute: PipelineStage {
            module: shader,
            entry: "main".into(),
            constants: vec![],
        },
        cache: None,
        required_subgroup_size: None,
    }))
    .unwrap();
    e.transition_resources(&[ResourceTransition::Buffer(BufferBarrier {
        target: BufferSlice {
            buffer: args,
            range: 0..args_size,
        },
        usage: StateTransition {
            from: BufferUses {
                stages: StageMask::EMPTY,
                accesses: AccessMask::EMPTY,
            },
            to: BufferUses {
                stages: StageMask::COMPUTE,
                accesses: AccessMask::SHADER_WRITE,
            },
        },
        ownership: None,
    })])
    .unwrap();
    let mut pass = d.compute().unwrap().begin(e).unwrap();
    pass.set_pipeline(&compute).unwrap();
    pass.set_bind_group(0, &group, &[]).unwrap();
    pass.dispatch([1, 1, 1]).unwrap();
    pass.finish().unwrap();
}
