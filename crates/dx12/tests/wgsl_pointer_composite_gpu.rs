//! Direct DX12 WGSL composite pointer admission and storage readback.
#![cfg(all(windows, feature = "hardware-tests"))]

use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::Dx12Instance;
use std::sync::Arc;

#[path = "support/mod.rs"]
mod support;
use support::block;

const WORDS_PER_TABLE: usize = 16;
const TABLES: usize = 2;
const SIZE: u64 = (TABLES * WORDS_PER_TABLE * 4) as u64;
const REQUIREMENT: &str = SHADER_FEATURE_POINTER_COMPOSITE_ACCESS;

const WGSL: &[u8] = br#"
requires pointer_composite_access;

struct Record {
    head: u32,
    values: array<u32, 3>,
    tail: u32,
}
struct Table {
    selector: u32,
    records: array<Record, 2>,
    result: array<u32, 4>,
    guard: u32,
}
struct Local {
    scratch: array<u32, 2>,
}

@group(0) @binding(0) var<storage, read_write> tables: array<Table, 2>;

fn store_sum(local_pointer: ptr<function, Local>, head: u32, tail: u32) {
    local_pointer.scratch[1] = head + tail;
}

@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let table = &tables[id.x];
    let records = &table.records;
    let selected = &records[table.selector];
    let values = &selected.values;
    let index = table.selector + 1u;
    let previous = values[index];

    var local: Local;
    let local_pointer = &local;
    store_sum(local_pointer, selected.head, selected.tail);

    values[index] = previous + local_pointer.scratch[1];
    table.result[0] = previous;
    table.result[1] = values[index];
    table.result[2] = selected.head;
    table.result[3] = local_pointer.scratch[1];
}
"#;

fn shader(format: ShaderFormat, bytes: &[u8], features: &[&str]) -> ShaderDesc {
    ShaderDesc {
        label: None,
        format,
        bytes: Arc::from(bytes),
        entries: vec![ShaderEntryPoint {
            name: "main".into(),
            stage: ShaderStage::Compute,
            workgroup_size: Some([1, 1, 1]),
        }],
        required_features: features.iter().map(|feature| (*feature).into()).collect(),
    }
}

#[test]
fn composite_pointer_reads_and_writes_the_selected_storage_members() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let desc = shader(ShaderFormat::Wgsl, WGSL, &[REQUIREMENT]);
    assert!(matches!(device.shader_route(&desc), ShaderRoute::Naga(_)));
    let shader = block(device.shader(desc)).unwrap();
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let storage = device
        .create_buffer(&BufferDesc {
            label: None,
            size: SIZE,
            usage: BufferUsage::STORAGE | BufferUsage::COPY_SRC | BufferUsage::COPY_DST,
            memory: MemoryClass::Device,
        })
        .unwrap();
    let readback = device
        .create_buffer(&BufferDesc {
            label: None,
            size: SIZE,
            usage: BufferUsage::COPY_DST | BufferUsage::MAP_READ,
            memory: MemoryClass::Readback,
        })
        .unwrap();
    let bindings = device
        .create_bind_group_layout(&BindGroupLayoutDesc {
            label: None,
            entries: vec![BindGroupLayoutEntry {
                binding: 0,
                visibility: vec![ShaderStage::Compute],
                ty: BindingType::StorageBuffer {
                    dynamic_offset: false,
                    min_size: SIZE,
                    access: StorageAccess::ReadWrite,
                },
                count: BindingCount::One,
                partially_bound: false,
                nonuniform_indexing: false,
            }],
        })
        .unwrap();
    let group = device
        .create_bind_group(&BindGroupDesc {
            label: None,
            layout: &bindings,
            entries: &[BindGroupEntry {
                binding: 0,
                resource: BindingResource::StorageBufferView {
                    buffer: &storage,
                    range: 0..SIZE,
                    view: StorageBufferView::Raw,
                },
            }],
        })
        .unwrap();
    let layout = device
        .create_pipeline_layout(&PipelineLayoutDesc {
            label: None,
            groups: &[&bindings],
            push_constants: &[],
        })
        .unwrap();
    let compute = device.compute().unwrap();
    let pipeline_desc = ComputePipelineDesc {
        label: None,
        layout,
        compute: PipelineStage {
            module: shader,
            entry: "main".into(),
            constants: vec![],
        },
        cache: None,
        required_subgroup_size: None,
    };
    compute.pipeline_support(&pipeline_desc).unwrap();
    let pipeline = block(compute.create_pipeline(pipeline_desc)).unwrap();

    // The tables select different records and different array element offsets.
    // Compare the entire buffer so writes to unselected fields are observable.
    let input: [[u32; WORDS_PER_TABLE]; TABLES] = [
        [
            1,
            11,
            12,
            13,
            14,
            15,
            21,
            22,
            23,
            24,
            25,
            0,
            0,
            0,
            0,
            0x1122_3344,
        ],
        [
            0,
            31,
            32,
            33,
            34,
            35,
            41,
            42,
            43,
            44,
            45,
            0,
            0,
            0,
            0,
            0x5566_7788,
        ],
    ];
    let expected: [[u32; WORDS_PER_TABLE]; TABLES] = [
        [
            1,
            11,
            12,
            13,
            14,
            15,
            21,
            22,
            23,
            70,
            25,
            24,
            70,
            21,
            46,
            0x1122_3344,
        ],
        [
            0,
            31,
            32,
            99,
            34,
            35,
            41,
            42,
            43,
            44,
            45,
            33,
            99,
            31,
            66,
            0x5566_7788,
        ],
    ];
    let input_bytes: Vec<_> = input
        .into_iter()
        .flatten()
        .flat_map(u32::to_le_bytes)
        .collect();
    let shader_access = BufferUses {
        stages: StageMask::COMPUTE,
        accesses: AccessMask::SHADER_READ | AccessMask::SHADER_WRITE,
    };
    let transition = |from, to| {
        ResourceTransition::Buffer(BufferBarrier {
            target: BufferSlice {
                buffer: &storage,
                range: 0..SIZE,
            },
            usage: StateTransition { from, to },
            ownership: None,
        })
    };
    let mut encoder = device.encoder(lane).unwrap();
    encoder.write_buffer(&storage, 0, &input_bytes).unwrap();
    encoder
        .transition_resources(&[transition(
            BufferUses {
                stages: StageMask::COPY,
                accesses: AccessMask::COPY_WRITE,
            },
            shader_access,
        )])
        .unwrap();
    let mut pass = compute.begin(&mut encoder).unwrap();
    pass.set_pipeline(&pipeline).unwrap();
    pass.set_bind_group(0, &group, &[]).unwrap();
    pass.dispatch([TABLES as u32, 1, 1]).unwrap();
    pass.finish().unwrap();
    encoder
        .transition_resources(&[transition(
            shader_access,
            BufferUses {
                stages: StageMask::COPY,
                accesses: AccessMask::COPY_READ,
            },
        )])
        .unwrap();
    encoder
        .copy_buffer(&storage, 0, &readback, 0, SIZE)
        .unwrap();
    let ticket = encoder.readback_buffer(&readback, 0..SIZE).unwrap();
    let work = encoder.finish().unwrap();
    // SAFETY: One commands step uses the originating graphics lane.
    let plan = unsafe {
        SubmissionPlan::from_compiled(
            PlanId {
                device: device.id(),
                ordinal: 67_013,
            },
            Arc::from([StepDesc {
                lane,
                kind: StepKind::Commands,
                waits: vec![],
            }]),
        )
    };
    let step = plan.step(0);
    // SAFETY: The completed command recording belongs to this device and is submitted once.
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
        panic!("composite pointer submission rejected");
    };
    let point = &receipt.checkpoints[0].point;
    block(device.wait_completion(point)).unwrap();
    // SAFETY: The readback ticket is covered by the completed submission.
    let bytes = unsafe { block(device.read_after(ticket, point)).unwrap().bytes };
    let actual: Vec<_> = bytes
        .chunks_exact(4)
        .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
        .collect();
    assert_eq!(actual, expected.into_iter().flatten().collect::<Vec<_>>());
    println!("WGSL composite pointer readback: {:?}", actual);
}

#[test]
fn composite_pointer_requirement_has_a_wgsl_only_boundary() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    // WGSL language extensions are available on supporting implementations.
    // The optional requires directive documents that the module uses one.
    let implicit = WGSL
        .strip_prefix(b"\nrequires pointer_composite_access;\n")
        .unwrap();
    block(device.shader(shader(ShaderFormat::Wgsl, implicit, &[]))).unwrap();
    for (format, bytes) in [
        (
            ShaderFormat::Hlsl(60),
            include_bytes!("assets/compute_indirect/consumer.hlsl").as_slice(),
        ),
        (
            ShaderFormat::Dxil,
            include_bytes!("assets/compute_indirect/consumer.dxil").as_slice(),
        ),
    ] {
        let mut desc = shader(format, bytes, &[]);
        assert!(matches!(device.shader_route(&desc), ShaderRoute::Direct(_)));
        desc.required_features.push(REQUIREMENT.into());
        assert!(matches!(
            device.shader_route(&desc),
            ShaderRoute::Unsupported
        ));
        assert!(matches!(
            block(device.shader(desc)),
            Err(Error::Unsupported(_))
        ));
    }
    let unrestricted = br#"
requires unrestricted_pointer_parameters;
@group(0) @binding(0) var<storage, read_write> value: u32;
fn write(p: ptr<storage, u32, read_write>) { *p = 42u; }
@compute @workgroup_size(1) fn main() { write(&value); }
"#;
    let Err(Error::ShaderCompilation(report)) =
        block(device.shader(shader(ShaderFormat::Wgsl, unrestricted, &[])))
    else {
        panic!("unrestricted pointer parameters must fail WGSL compilation");
    };
    assert_eq!(report.source, ShaderDiagnosticSource::Wgsl);
    assert!(report.rendered.contains("unrestricted_pointer_parameters"));
    let storage_argument = unrestricted
        .strip_prefix(b"\nrequires unrestricted_pointer_parameters;\n")
        .unwrap();
    assert!(matches!(
        block(device.shader(shader(ShaderFormat::Wgsl, storage_argument, &[]))),
        Err(Error::ShaderCompilation(_))
    ));
}
