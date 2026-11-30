//! Verify DX12 compute wave operations against the lane membership read back from the GPU.
#![cfg(all(windows, feature = "hardware-tests"))]

use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::{Dx12, Dx12Instance};
use std::sync::Arc;

#[path = "support/mod.rs"]
mod support;
use support::block;

const WORDS: usize = 23;
type Record = [u32; WORDS];

const WGSL: &str = r#"
enable subgroups;

@group(0) @binding(0) var<storage, read_write> output: array<u32>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn main(
    @builtin(local_invocation_index) local: u32,
    @builtin(subgroup_invocation_id) lane: u32,
    @builtin(subgroup_size) width: u32,
) {
    let index = local * 23u;
    let value = local + 1u;
    let predicate = (local & 1u) == 0u;
    let first_lane = subgroupBroadcastFirst(lane);
    let bits = subgroupBallot(predicate);
    let factor = select(1u, 2u, local == 0u);
    output[index] = width;
    output[index+1u] = lane;
    output[index+2u] = subgroupBroadcastFirst(local);
    output[index+3u] = bits.x;
    output[index+4u] = bits.y;
    output[index+5u] = bits.z;
    output[index+6u] = bits.w;
    output[index+7u] = u32(subgroupAny(predicate));
    output[index+8u] = u32(subgroupAll(predicate));
    output[index+9u] = subgroupAdd(value);
    output[index+10u] = subgroupMin(value);
    output[index+11u] = subgroupMax(value);
    output[index+12u] = subgroupInclusiveAdd(value);
    output[index+13u] = subgroupExclusiveAdd(value);
    output[index+14u] = SHUFFLE_RESULT;
    output[index+15u] = subgroupXor(value);
    output[index+16u] = subgroupMul(factor);
    output[index+17u] = subgroupOr(value);
    output[index+22u] = first_lane;
    QUAD_WRITES
}
"#;

const QUAD_WRITES: &str = r#"
    output[index+18u] = quadBroadcast(value, 0u);
    output[index+19u] = quadSwapX(value);
    output[index+20u] = quadSwapY(value);
    output[index+21u] = quadSwapDiagonal(value);
"#;

#[test]
fn compute_subgroups_read_back_full_and_partial_waves_and_fixed_widths() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let Some(widths) = device.capabilities().subgroup_widths else {
        println!("SKIP: DX12 adapter reports no wave operations");
        return;
    };
    assert!(widths.min.is_power_of_two() && widths.max.is_power_of_two());
    assert!((4..=128).contains(&widths.min) && widths.max <= 128);

    let base = execute(&device, widths.max, None, true, 8130).unwrap();
    let full = check_wave_records(&base, widths, None, true);
    assert!(
        full,
        "the default compute workload must observe a full wave"
    );

    let partial = execute(&device, widths.min - 1, None, false, 8131).unwrap();
    assert!(!check_wave_records(&partial, widths, None, false));
    println!(
        "default compute observes full waves and partial waves below width {}",
        widths.min
    );

    let mut endpoints = vec![widths.min, widths.max];
    endpoints.dedup();
    for (ordinal, width) in endpoints.into_iter().enumerate() {
        match execute(&device, width, Some(width), true, 8132 + ordinal as u64) {
            Ok(records) => {
                assert!(check_wave_records(&records, widths, Some(width), true));
                println!("fixed wave width {width}: verified operations and quad readback");
            }
            Err(Error::Unsupported("DX12 required subgroup size needs shader model 6.6")) => {
                println!("Fixed subgroup size unavailable below Shader Model 6.6");
                break;
            }
            Err(error) => panic!("subgroup width {width} failed: {error:?}"),
        }
    }
}

fn check_wave_records(
    records: &[Record],
    widths: SubgroupWidths,
    fixed: Option<u32>,
    check_quads: bool,
) -> bool {
    let mut complete_wave = false;
    for (local, observed) in records.iter().enumerate() {
        let [width, lane, first, ..] = *observed;
        assert!((widths.min..=widths.max).contains(&width));
        assert!(width.is_power_of_two() && lane < width);
        if let Some(fixed) = fixed {
            assert_eq!(width, fixed);
        }

        // Recover membership by broadcast of the first active invocation.
        // Local invocation IDs need not match wave lane order.
        let mut members: Vec<_> = records
            .iter()
            .enumerate()
            .filter(|(_, row)| row[2] == first)
            .map(|(id, row)| (row[1], id as u32))
            .collect();
        members.sort_unstable();
        assert_eq!(members[0].1, first);
        assert!(members.windows(2).all(|pair| pair[0].0 != pair[1].0));
        complete_wave |= members.len() as u32 == width;
        let values: Vec<_> = members.iter().map(|&(_, id)| id + 1).collect();
        let prefix = members
            .iter()
            .take_while(|&&(member_lane, _)| member_lane < lane)
            .map(|&(_, id)| id + 1)
            .sum::<u32>();
        let mut ballot = [0u32; 4];
        for &(member_lane, id) in &members {
            if id % 2 == 0 {
                ballot[member_lane as usize / 32] |= 1 << (member_lane % 32);
            }
        }
        let any = members.iter().any(|&(_, id)| id % 2 == 0);
        let all = members.iter().all(|&(_, id)| id % 2 == 0);
        assert_eq!(
            &observed[3..7],
            &ballot,
            "ballot at local invocation {local}"
        );
        let expected = [
            u32::from(any),
            u32::from(all),
            values.iter().sum(),
            *values.iter().min().unwrap(),
            *values.iter().max().unwrap(),
            prefix + local as u32 + 1,
            prefix,
            if check_quads {
                members
                    .iter()
                    .find(|&&(index, _)| index == lane ^ 1)
                    .unwrap()
                    .1
                    + 1
            } else {
                first + 1
            },
            values.iter().fold(0, |value, lane| value ^ lane),
            if members.iter().any(|&(_, id)| id == 0) {
                2
            } else {
                1
            },
            values.iter().fold(0, |value, lane| value | lane),
        ];
        assert_eq!(
            observed[22], members[0].0,
            "first broadcast lane at {local}"
        );
        assert_eq!(
            &observed[7..18],
            &expected,
            "wave outputs at local invocation {local}"
        );
        if check_quads {
            let quad = [lane & !3, lane ^ 1, lane ^ 2, lane ^ 3];
            let expected = quad.map(|member| {
                members
                    .iter()
                    .find(|&&(index, _)| index == member)
                    .unwrap()
                    .1
                    + 1
            });
            assert_eq!(
                &observed[18..22],
                &expected,
                "quad at local invocation {local}"
            );
        }
    }
    complete_wave
}

fn execute(
    device: &Device<Dx12>,
    count: u32,
    fixed: Option<u32>,
    quads: bool,
    ordinal: u64,
) -> Result<Vec<Record>> {
    let source = WGSL
        .replace("WORKGROUP_SIZE", &count.to_string())
        .replace(
            "SHUFFLE_RESULT",
            if quads {
                "subgroupShuffle(value, lane ^ 1u)"
            } else {
                "subgroupBroadcastFirst(value)"
            },
        )
        .replace("QUAD_WRITES", if quads { QUAD_WRITES } else { "" });
    dispatch(
        device,
        ShaderDesc {
            label: None,
            format: ShaderFormat::Wgsl,
            bytes: Arc::from(source.into_bytes()),
            entries: vec![ShaderEntryPoint {
                name: "main".into(),
                stage: ShaderStage::Compute,
                workgroup_size: Some([count, 1, 1]),
            }],
            required_features: vec!["subgroups".into()],
        },
        count,
        fixed,
        ordinal,
    )
}

fn dispatch(
    device: &Device<Dx12>,
    desc: ShaderDesc,
    count: u32,
    fixed: Option<u32>,
    ordinal: u64,
) -> Result<Vec<Record>> {
    let module = block(device.shader(desc))?;
    let stage = PipelineStage {
        module,
        entry: "main".into(),
        constants: vec![],
    };
    let layout = device.infer_pipeline_layout(&[(ShaderStage::Compute, &stage)], &[], &[])?;
    let group_layout = layout.bind_group_layout(0).unwrap().clone();
    let compute = device.compute().unwrap();
    let desc = ComputePipelineDesc {
        label: None,
        layout,
        compute: stage,
        required_subgroup_size: fixed,
        cache: None,
    };
    compute.pipeline_support(&desc)?;
    let pipeline = block(compute.create_pipeline(desc))?;
    let size = u64::from(count + 1) * WORDS as u64 * 4;
    let data = device
        .create_buffer(&BufferDesc {
            label: None,
            size,
            usage: BufferUsage::STORAGE | BufferUsage::COPY_SRC | BufferUsage::COPY_DST,
            memory: MemoryClass::Device,
        })
        .unwrap();
    let output = device
        .create_buffer(&BufferDesc {
            label: None,
            size,
            usage: BufferUsage::COPY_DST | BufferUsage::MAP_READ,
            memory: MemoryClass::Readback,
        })
        .unwrap();
    let group = device
        .create_bind_group(&BindGroupDesc {
            label: None,
            layout: &group_layout,
            entries: &[BindGroupEntry {
                binding: 0,
                resource: BindingResource::StorageBufferView {
                    buffer: &data,
                    range: 0..size,
                    view: StorageBufferView::Raw,
                },
            }],
        })
        .unwrap();
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let transition = |from, to| {
        ResourceTransition::Buffer(BufferBarrier {
            target: BufferSlice {
                buffer: &data,
                range: 0..size,
            },
            usage: StateTransition { from, to },
            ownership: None,
        })
    };
    let shader_write = BufferUses {
        stages: StageMask::COMPUTE,
        accesses: AccessMask::SHADER_WRITE,
    };
    let mut encoder = device.encoder(lane).unwrap();
    encoder
        .write_buffer(&data, 0, &vec![0xff; size as usize])
        .unwrap();
    encoder
        .transition_resources(&[transition(
            BufferUses {
                stages: StageMask::COPY,
                accesses: AccessMask::COPY_WRITE,
            },
            shader_write,
        )])
        .unwrap();
    let mut pass = compute.begin(&mut encoder).unwrap();
    pass.set_pipeline(&pipeline).unwrap();
    pass.set_bind_group(0, &group, &[]).unwrap();
    pass.dispatch([1, 1, 1]).unwrap();
    pass.finish().unwrap();
    encoder
        .transition_resources(&[transition(
            shader_write,
            BufferUses {
                stages: StageMask::COPY,
                accesses: AccessMask::COPY_READ,
            },
        )])
        .unwrap();
    encoder.copy_buffer(&data, 0, &output, 0, size).unwrap();
    let ticket = encoder.readback_buffer(&output, 0..size).unwrap();
    let work = encoder.finish().unwrap();
    // SAFETY: The single commands step uses the graphics lane that recorded the work.
    let plan = unsafe {
        SubmissionPlan::from_compiled(
            PlanId {
                device: device.id(),
                ordinal,
            },
            Arc::from([StepDesc {
                lane,
                kind: StepKind::Commands,
                waits: vec![],
            }]),
        )
    };
    let step = plan.step(0);
    // SAFETY: The work is submitted once on the device and lane that own it.
    let outcome = unsafe {
        device.queue().submit(SubmitPacket {
            plan,
            steps: vec![BoundStep {
                step,
                payload: StepPayload::Commands(vec![work]),
            }],
            completion: CompletionRequest::End,
        })
    };
    let SubmitOutcome::Accepted(receipt) = outcome else {
        panic!("subgroup dispatch submission rejected");
    };
    let point = &receipt.checkpoints[0].point;
    block(device.wait_completion(point)).unwrap();
    // SAFETY: The completion point covers the buffer copy and readback.
    let bytes = unsafe { block(device.read_after(ticket, point)).unwrap().bytes };
    let mut records: Vec<Record> = bytes
        .chunks_exact(WORDS * 4)
        .map(|record| {
            std::array::from_fn(|i| {
                u32::from_le_bytes(record[4 * i..4 * i + 4].try_into().unwrap())
            })
        })
        .collect();
    assert_eq!(
        records.pop(),
        Some([u32::MAX; WORDS]),
        "guard record was overwritten"
    );
    Ok(records)
}
