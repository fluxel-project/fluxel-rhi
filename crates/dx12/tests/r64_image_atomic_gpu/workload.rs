//! Compare native HLSL and stripped DXIL execution and artifact guards.

use super::*;
use std::sync::Arc;

const IMAGE_HLSL: &[u8] = include_bytes!("../assets/r64_image/image64.hlsl");
const IMAGE_DXIL: &[u8] = include_bytes!("../assets/r64_image/image64.dxil");
const NO_ATOMIC_DXIL: &[u8] = include_bytes!("../assets/r64_image/no_atomic.dxil");
const WRONG_SLOT_DXIL: &[u8] = include_bytes!("../assets/r64_image/wrong_slot.dxil");
const INITIAL: [u64; 3] = [u64::MAX - 2, (1 << 63) + 33, 3];
const EXPECTED: [u64; 3] = [2, 17, 1 << 63];
const ROW: u64 = 24;
const FOOTPRINT: u64 = 512;
const READBACK: u64 = FOOTPRINT + 256;
const MISMATCHED_UAV: Error =
    Error::Unsupported("DX12 R64Uint requires a declared 2D Int64 atomic UAV binding");

pub(super) fn check_shader_routes(device: &Device<Dx12>, supported: bool) {
    for (format, source) in native_sources() {
        for feature in FEATURES {
            let desc = shader_desc(format, source, [3, 1, 1], &[feature]);
            assert_eq!(
                !matches!(device.shader_route(&desc), ShaderRoute::Unsupported),
                supported,
                "{format:?} {feature}"
            );
            let mut wrong_stage = desc.clone();
            wrong_stage.entries[0].stage = ShaderStage::Fragment;
            wrong_stage.entries[0].workgroup_size = None;
            assert!(matches!(
                device.shader_route(&wrong_stage),
                ShaderRoute::Unsupported
            ));
            if !supported {
                assert!(matches!(
                    block(device.shader(desc)),
                    Err(Error::Unsupported(_))
                ));
            }
        }
    }
    for (format, source) in [
        (
            ShaderFormat::Wgsl,
            b"@compute @workgroup_size(1) fn main() {}".as_slice(),
        ),
        (
            ShaderFormat::Hlsl(65),
            b"[numthreads(1,1,1)] void main() {}".as_slice(),
        ),
    ] {
        let desc = shader_desc(format, source, [1, 1, 1], &FEATURES);
        assert!(matches!(
            device.shader_route(&desc),
            ShaderRoute::Unsupported
        ));
        assert!(matches!(
            block(device.shader(desc)),
            Err(Error::Unsupported(_))
        ));
    }
}

fn native_sources() -> [(ShaderFormat, &'static [u8]); 2] {
    [
        (ShaderFormat::Hlsl(66), IMAGE_HLSL),
        (ShaderFormat::Dxil, IMAGE_DXIL),
    ]
}

fn shader_desc(
    format: ShaderFormat,
    source: &'static [u8],
    group_size: [u32; 3],
    features: &[&str],
) -> ShaderDesc {
    ShaderDesc {
        label: None,
        format,
        bytes: Arc::from(source),
        entries: vec![ShaderEntryPoint {
            name: "main".into(),
            stage: ShaderStage::Compute,
            workgroup_size: Some(group_size),
        }],
        required_features: features.iter().map(|&name| name.to_owned()).collect(),
    }
}

fn layout_for(
    device: &Device<Dx12>,
    images: &[(u32, TextureFormat, StorageAccess)],
) -> BindGroupLayout<Dx12> {
    let mut entries: Vec<_> = images
        .iter()
        .map(|&(binding, format, access)| {
            storage_entry(
                binding,
                format,
                TextureViewDimension::D2,
                access,
                ShaderStage::Compute,
            )
        })
        .collect();
    entries.push(BindGroupLayoutEntry {
        binding: 1,
        visibility: vec![ShaderStage::Compute],
        ty: BindingType::StorageBuffer {
            dynamic_offset: false,
            min_size: ROW,
            access: StorageAccess::ReadWrite,
        },
        count: BindingCount::One,
        partially_bound: false,
        nonuniform_indexing: false,
    });
    entries.sort_by_key(|entry| entry.binding);
    device
        .create_bind_group_layout(&BindGroupLayoutDesc {
            label: None,
            entries,
        })
        .unwrap()
}

fn pipeline(
    device: &Device<Dx12>,
    layout: &BindGroupLayout<Dx12>,
    desc: ShaderDesc,
) -> Result<ComputePipeline<Dx12>> {
    let module = block(device.shader(desc))?;
    let layout = device.create_pipeline_layout(&PipelineLayoutDesc {
        label: None,
        groups: &[layout],
        push_constants: &[],
    })?;
    block(
        device
            .compute()
            .unwrap()
            .create_pipeline(ComputePipelineDesc {
                label: None,
                layout,
                compute: PipelineStage {
                    module,
                    entry: "main".into(),
                    constants: vec![],
                },
                required_subgroup_size: None,
                cache: None,
            }),
    )
}

#[test]
fn native_r64_image_operations_read_back_full_width() {
    use StorageAccess::{Atomic, ReadWrite};
    use TextureFormat::{R64Uint, Rg32Uint};
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    if !device.capabilities().shader_int64_atomic_image_r64uint_add {
        eprintln!("SKIP: default adapter lacks the R64Uint typed Int64 image ABI");
        return;
    }
    let layout = layout_for(&device, &[(0, R64Uint, Atomic)]);
    let wrong_format = layout_for(&device, &[(0, Rg32Uint, ReadWrite)]);
    let wrong_register = layout_for(&device, &[(0, Rg32Uint, ReadWrite), (2, R64Uint, Atomic)]);
    let both_slots = layout_for(&device, &[(0, R64Uint, Atomic), (2, R64Uint, Atomic)]);

    for (index, (format, source)) in native_sources().into_iter().enumerate() {
        let declared = shader_desc(format, source, [3, 1, 1], &FEATURES);
        let undeclared = shader_desc(format, source, [3, 1, 1], &[]);
        assert_eq!(
            pipeline(&device, &layout, undeclared).err(),
            Some(MISMATCHED_UAV)
        );
        for invalid in [&wrong_format, &wrong_register] {
            assert_eq!(
                pipeline(&device, invalid, declared.clone()).err(),
                Some(MISMATCHED_UAV)
            );
        }
        let pipeline = pipeline(&device, &layout, declared).unwrap();
        let (old, new) = execute(&device, &layout, &pipeline, index as u64);
        println!("R64Uint {format:?}: old={old:016x?}, new={new:016x?}");
        assert_eq!(old, INITIAL, "{format:?} returned values");
        assert_eq!(new, EXPECTED, "{format:?} texture values");
    }
    let ordinary = shader_desc(ShaderFormat::Dxil, NO_ATOMIC_DXIL, [1, 1, 1], &FEATURES);
    assert_eq!(
        pipeline(&device, &layout, ordinary).err(),
        Some(Error::Unsupported(
            "DX12 artifact does not use typed Int64 atomics"
        )),
    );
    let partly_atomic = shader_desc(
        ShaderFormat::Dxil,
        WRONG_SLOT_DXIL,
        [1, 1, 1],
        &FEATURES[..1],
    );
    assert_eq!(
        pipeline(&device, &both_slots, partly_atomic).err(),
        Some(MISMATCHED_UAV)
    );
    println!(
        "R64Uint refusals: undeclared use, wrong format/register, missing global or per-UAV atomic flag"
    );
}

fn execute(
    device: &Device<Dx12>,
    layout: &BindGroupLayout<Dx12>,
    pipeline: &ComputePipeline<Dx12>,
    case: u64,
) -> ([u64; 3], [u64; 3]) {
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let texture = device.create_texture(&texture_desc()).unwrap();
    let desc = TextureViewDesc {
        format: TextureFormat::R64Uint,
        dimension: TextureViewDimension::D2,
        aspects: TextureAspects::COLOR,
        mips: 0..1,
        layers: 0..1,
    };
    let usage = TextureUsage::STORAGE_BINDING;
    assert_eq!(
        device.texture_view_usage_support(&texture, &desc, usage),
        Ok(())
    );
    let view = device
        .create_texture_view_with_usage(&texture, &desc, usage)
        .unwrap();
    let invalid = TextureViewDesc {
        format: TextureFormat::Rg32Uint,
        ..desc
    };
    let reason = device
        .texture_view_usage_support(&texture, &invalid, usage)
        .unwrap_err();
    assert_eq!(
        device
            .create_texture_view_with_usage(&texture, &invalid, usage)
            .err(),
        Some(reason)
    );
    let output = device
        .create_buffer(&BufferDesc {
            label: None,
            size: ROW,
            usage: BufferUsage::STORAGE | BufferUsage::COPY_SRC,
            memory: MemoryClass::Device,
        })
        .unwrap();
    let readback = device
        .create_buffer(&BufferDesc {
            label: None,
            size: READBACK,
            usage: BufferUsage::MAP_READ | BufferUsage::COPY_DST,
            memory: MemoryClass::Readback,
        })
        .unwrap();
    let group = device
        .create_bind_group(&BindGroupDesc {
            label: None,
            layout,
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::TextureView(&view),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::StorageBufferView {
                        buffer: &output,
                        range: 0..ROW,
                        view: StorageBufferView::Raw,
                    },
                },
            ],
        })
        .unwrap();
    let region = || TextureRegion {
        texture: &texture,
        mip: 0,
        origin: [0, 0, 0],
        extent: [3, 1, 1],
        aspect: TextureAspects::COLOR,
    };
    let mut encoder = device.encoder(lane).unwrap();
    let data: Vec<_> = INITIAL.into_iter().flat_map(u64::to_le_bytes).collect();
    encoder
        .write_texture(
            region(),
            TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: ROW as u32,
                rows_per_image: 1,
            },
            &data,
        )
        .unwrap();
    let buffer_barrier = |from, to| {
        ResourceTransition::Buffer(BufferBarrier {
            target: BufferSlice {
                buffer: &output,
                range: 0..ROW,
            },
            usage: StateTransition { from, to },
            ownership: None,
        })
    };
    let texture_barrier = |from, to, old, new| {
        ResourceTransition::Texture(TextureBarrier {
            target: Subresources {
                texture: &texture,
                aspects: TextureAspects::COLOR,
                mips: 0..1,
                layers: 0..1,
            },
            usage: StateTransition { from, to },
            layout: Some((old, new)),
            ownership: None,
        })
    };
    let atomic = TextureUses {
        stages: StageMask::COMPUTE,
        accesses: AccessMask::SHADER_READ | AccessMask::SHADER_WRITE,
    };
    let write = BufferUses {
        stages: StageMask::COMPUTE,
        accesses: AccessMask::SHADER_WRITE,
    };
    encoder
        .transition_resources(&[
            texture_barrier(
                TextureUses {
                    stages: StageMask::EMPTY,
                    accesses: AccessMask::EMPTY,
                },
                atomic,
                ImageLayout::Common,
                ImageLayout::General,
            ),
            buffer_barrier(
                BufferUses {
                    stages: StageMask::EMPTY,
                    accesses: AccessMask::EMPTY,
                },
                write,
            ),
        ])
        .unwrap();
    {
        let mut pass = device.compute().unwrap().begin(&mut encoder).unwrap();
        pass.set_pipeline(pipeline).unwrap();
        pass.set_bind_group(0, &group, &[]).unwrap();
        pass.dispatch([1, 1, 1]).unwrap();
        pass.finish().unwrap();
    }
    encoder
        .transition_resources(&[
            texture_barrier(
                atomic,
                TextureUses {
                    stages: StageMask::COPY,
                    accesses: AccessMask::COPY_READ,
                },
                ImageLayout::General,
                ImageLayout::CopySrc,
            ),
            buffer_barrier(
                write,
                BufferUses {
                    stages: StageMask::COPY,
                    accesses: AccessMask::COPY_READ,
                },
            ),
        ])
        .unwrap();
    encoder.copy_buffer(&output, 0, &readback, 0, ROW).unwrap();
    let layout = TexelCopyBufferLayout {
        offset: FOOTPRINT,
        bytes_per_row: 256,
        rows_per_image: 1,
    };
    assert_eq!(
        encoder.texture_to_buffer_support(&region(), &readback, layout),
        Ok(())
    );
    encoder
        .texture_to_buffer(region(), &readback, layout)
        .unwrap();
    let ticket = encoder.readback_buffer(&readback, 0..READBACK).unwrap();
    // SAFETY: the step uses the same graphics lane as the encoder.
    let plan = unsafe {
        SubmissionPlan::from_compiled(
            PlanId {
                device: device.id(),
                ordinal: 182_020 + case,
            },
            Arc::from([StepDesc {
                lane,
                kind: StepKind::Commands,
                waits: vec![],
            }]),
        )
    };
    let step = plan.step(0);
    // SAFETY: submit the finished encoder once through its declared command step.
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
        panic!("R64Uint atomic dispatch submission rejected")
    };
    let point = receipt.checkpoints.into_iter().next().unwrap().point;
    block(device.wait_completion(&point)).unwrap();
    // SAFETY: the accepted completion point covers both copies.
    let bytes = unsafe { block(device.read_after(ticket, &point)).unwrap().bytes };
    let words = |offset: usize| {
        std::array::from_fn(|index| {
            let start = offset + index * 8;
            u64::from_le_bytes(bytes[start..start + 8].try_into().unwrap())
        })
    };
    (words(0), words(FOOTPRINT as usize))
}
