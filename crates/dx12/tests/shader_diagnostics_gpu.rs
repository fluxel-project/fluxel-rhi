//! Successful DXC diagnostics retained through native compute PSO caching.
#![cfg(all(windows, feature = "hardware-tests"))]

use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::Dx12Instance;
use std::sync::Arc;

#[path = "support/mod.rs"]
mod support;
use support::block;

const WARNING_SHADER: &[u8] = br#"RWByteAddressBuffer result : register(u0);
[numthreads(1, 1, 1)]
void main() {
    uint marker = uint2(42, 99);
    result.Store(0, marker);
}
"#;

#[test]
fn rewritten_hlsl_pipeline_failure_retains_generated_source_origin() {
    const SOURCE: &[u8] = br#"#define VALUE missing_after_preprocess
[numthreads(32, 1, 1)]
void main() {
    uint value = VALUE;
}
"#;
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let shader = match block(device.shader(ShaderDesc {
        label: None,
        format: ShaderFormat::Hlsl(66),
        bytes: Arc::from(SOURCE),
        entries: vec![ShaderEntryPoint {
            name: "main".into(),
            stage: ShaderStage::Compute,
            workgroup_size: Some([32, 1, 1]),
        }],
        required_features: vec![],
    })) {
        Ok(shader) => shader,
        Err(Error::Unsupported(reason)) => {
            eprintln!("SKIP: DX12 SM 6.6 HLSL unavailable: {reason}");
            return;
        }
        Err(error) => panic!("failed to create direct HLSL source module: {error:?}"),
    };
    let layout = device
        .create_pipeline_layout(&PipelineLayoutDesc {
            label: None,
            groups: &[],
            push_constants: &[],
        })
        .unwrap();
    let compute = device.compute().unwrap();
    let desc = ComputePipelineDesc {
        label: None,
        layout,
        compute: PipelineStage {
            module: shader,
            entry: "main".into(),
            constants: vec![],
        },
        required_subgroup_size: Some(32),
        cache: None,
    };
    if let Err(Error::Unsupported(reason)) = compute.pipeline_support(&desc) {
        eprintln!("SKIP: DX12 wave size 32 unavailable: {reason}");
        return;
    }
    let result = block(compute.create_pipeline(desc));
    let Err(Error::ShaderCompilation(report)) = result else {
        panic!(
            "expected a structured compiler failure after HLSL rewriting, got {:?}",
            result.err()
        );
    };
    assert_eq!(report.source, ShaderDiagnosticSource::GeneratedHlsl);
    let error = report
        .diagnostics
        .iter()
        .find(|diagnostic| {
            diagnostic.severity == ShaderDiagnosticSeverity::Error
                && diagnostic.message.contains("missing_after_preprocess")
        })
        .expect("expected the expanded HLSL identifier in DXC's report");
    let location = error.location.as_ref().unwrap();
    assert_eq!(location.line, 4);
    assert!(location.column.is_some());
    assert_eq!(location.byte_range, None);
    assert!(
        report
            .rendered
            .contains("uint value = missing_after_preprocess;")
    );
    println!("Rewritten HLSL diagnostic:\n{}", report.rendered);
}

#[test]
fn dxc_warning_survives_compute_pipeline_cache_roundtrip() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let bind_layout = device
        .create_bind_group_layout(&BindGroupLayoutDesc {
            label: None,
            entries: vec![BindGroupLayoutEntry {
                binding: 0,
                visibility: vec![ShaderStage::Compute],
                ty: BindingType::StorageBuffer {
                    dynamic_offset: false,
                    min_size: 4,
                    access: StorageAccess::ReadWrite,
                },
                count: BindingCount::One,
                partially_bound: false,
                nonuniform_indexing: false,
            }],
        })
        .unwrap();
    let layout = device
        .create_pipeline_layout(&PipelineLayoutDesc {
            label: None,
            groups: &[&bind_layout],
            push_constants: &[],
        })
        .unwrap();
    let shader = block(device.shader(ShaderDesc {
        label: None,
        format: ShaderFormat::Hlsl(60),
        bytes: Arc::from(WARNING_SHADER),
        entries: vec![ShaderEntryPoint {
            name: "main".into(),
            stage: ShaderStage::Compute,
            workgroup_size: Some([1, 1, 1]),
        }],
        required_features: vec![],
    }))
    .unwrap();
    let compute = device.compute().unwrap();
    let create_pipeline = |cache| {
        block(compute.create_pipeline(ComputePipelineDesc {
            label: None,
            layout: layout.clone(),
            compute: PipelineStage {
                module: shader.clone(),
                entry: "main".into(),
                constants: vec![],
            },
            required_subgroup_size: None,
            cache,
        }))
        .unwrap()
    };
    let uncached = create_pipeline(None);
    let [diagnostics] = uncached.compilation_diagnostics() else {
        panic!(
            "expected one compute entry diagnostic: {:?}",
            uncached.compilation_diagnostics()
        );
    };
    assert_eq!(diagnostics.stage, ShaderStage::Compute);
    assert_eq!(diagnostics.entry, "main");
    assert_eq!(diagnostics.report.source, ShaderDiagnosticSource::Hlsl);
    let warning = diagnostics
        .report
        .diagnostics
        .iter()
        .find(|diagnostic| {
            diagnostic.severity == ShaderDiagnosticSeverity::Warning
                && diagnostic
                    .message
                    .contains("implicit truncation of vector type")
        })
        .expect("expected a structured DXC vector truncation warning");
    let location = warning.location.as_ref().unwrap();
    assert_eq!(location.line, 4);
    assert_eq!(location.column, Some(10));
    assert_eq!(location.byte_range, None);
    assert!(
        diagnostics
            .report
            .rendered
            .contains("warning: implicit truncation of vector type")
    );
    assert!(
        diagnostics
            .report
            .rendered
            .contains("uint marker = uint2(42, 99);")
    );
    assert!(diagnostics.report.rendered.contains('^'));

    let cache = device.create_pipeline_cache(None).unwrap();
    let empty_cache = device.serialize_pipeline_cache(&cache).unwrap();
    let populated = create_pipeline(Some(cache.clone()));
    assert_eq!(
        populated.compilation_diagnostics(),
        uncached.compilation_diagnostics()
    );
    let serialized = device.serialize_pipeline_cache(&cache).unwrap();
    assert!(
        serialized.len() > empty_cache.len(),
        "native PSO blob missing"
    );
    let restored = device.create_pipeline_cache(Some(&serialized)).unwrap();
    assert_eq!(
        device.serialize_pipeline_cache(&restored).unwrap(),
        serialized
    );
    let pipeline = create_pipeline(Some(restored));
    assert_eq!(
        pipeline.compilation_diagnostics(),
        uncached.compilation_diagnostics()
    );
    println!(
        "DXC report retained across {}-byte PSO cache:\n{}",
        serialized.len(),
        diagnostics.report.rendered
    );

    let output = device
        .create_buffer(&BufferDesc {
            label: None,
            size: 4,
            usage: BufferUsage::STORAGE | BufferUsage::COPY_SRC | BufferUsage::COPY_DST,
            memory: MemoryClass::Device,
        })
        .unwrap();
    let readback = device
        .create_buffer(&BufferDesc {
            label: None,
            size: 4,
            usage: BufferUsage::MAP_READ | BufferUsage::COPY_DST,
            memory: MemoryClass::Readback,
        })
        .unwrap();
    let group = device
        .create_bind_group(&BindGroupDesc {
            label: None,
            layout: &bind_layout,
            entries: &[BindGroupEntry {
                binding: 0,
                resource: BindingResource::StorageBufferView {
                    buffer: &output,
                    range: 0..4,
                    view: StorageBufferView::Raw,
                },
            }],
        })
        .unwrap();
    let barrier = |from, to| {
        ResourceTransition::Buffer(BufferBarrier {
            target: BufferSlice {
                buffer: &output,
                range: 0..4,
            },
            usage: StateTransition { from, to },
            ownership: None,
        })
    };
    let write = BufferUses {
        stages: StageMask::COMPUTE,
        accesses: AccessMask::SHADER_WRITE,
    };
    let mut encoder = device.encoder(lane).unwrap();
    encoder.write_buffer(&output, 0, &[0; 4]).unwrap();
    encoder
        .transition_resources(&[barrier(
            BufferUses {
                stages: StageMask::EMPTY,
                accesses: AccessMask::EMPTY,
            },
            write,
        )])
        .unwrap();
    {
        let mut pass = compute.begin(&mut encoder).unwrap();
        pass.set_pipeline(&pipeline).unwrap();
        pass.set_bind_group(0, &group, &[]).unwrap();
        pass.dispatch([1, 1, 1]).unwrap();
        pass.finish().unwrap();
    }
    encoder
        .transition_resources(&[barrier(
            write,
            BufferUses {
                stages: StageMask::COPY,
                accesses: AccessMask::COPY_READ,
            },
        )])
        .unwrap();
    encoder.copy_buffer(&output, 0, &readback, 0, 4).unwrap();
    let ticket = encoder.readback_buffer(&readback, 0..4).unwrap();
    // SAFETY: the single step uses the encoder's graphics lane.
    let plan = unsafe {
        SubmissionPlan::from_compiled(
            PlanId {
                device: device.id(),
                ordinal: 182_070,
            },
            Arc::from([StepDesc {
                lane,
                kind: StepKind::Commands,
                waits: vec![],
            }]),
        )
    };
    let step = plan.step(0);
    // SAFETY: the finished encoder is consumed once in its planned command step.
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
        panic!("restored compute pipeline submission rejected")
    };
    let point = receipt.checkpoints.into_iter().next().unwrap().point;
    block(device.wait_completion(&point)).unwrap();
    // SAFETY: the accepted completion covers the readback ticket.
    let bytes = unsafe { block(device.read_after(ticket, &point)).unwrap().bytes };
    assert_eq!(bytes, 42u32.to_le_bytes());
    println!("restored compute pipeline read back 42");
}
