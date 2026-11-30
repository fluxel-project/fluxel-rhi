//! Run or skip a GPU copy based on an explicit 64-bit DX12 predicate.

#[cfg(windows)]
#[path = "../utils/mod.rs"]
mod utils;

#[cfg(windows)]
fn run() -> fluxel_rhi::api::Result<()> {
    use fluxel_rhi::api::*;
    use fluxel_rhi::dx12::Dx12Instance;
    use std::sync::Arc;

    let device = utils::block_on(Dx12Instance::new()?.open_default())?;
    let predication = device
        .predication()
        .ok_or(Error::Unsupported("DX12 predication"))?;
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .ok_or(Error::WrongLane)?
        .id;
    let make_buffer = |label: &str, size, usage| {
        device.create_buffer(&BufferDesc {
            label: Some(label.into()),
            size,
            memory: MemoryClass::Device,
            usage,
        })
    };
    let predicates = make_buffer(
        "condition words",
        16,
        BufferUsage::INDIRECT | BufferUsage::COPY_DST,
    )?;
    let source = make_buffer(
        "copy payload",
        8,
        BufferUsage::COPY_SRC | BufferUsage::COPY_DST,
    )?;
    let target = make_buffer(
        "conditional output",
        16,
        BufferUsage::COPY_SRC | BufferUsage::COPY_DST,
    )?;
    let mut encoder = device.encoder(lane)?;
    encoder.write_buffer(&predicates, 0, &[0u64, 1].map(u64::to_le_bytes).concat())?;
    encoder.write_buffer(&source, 0, &42u64.to_le_bytes())?;
    encoder.write_buffer(&target, 0, &[0; 16])?;

    let common = BufferUses {
        stages: StageMask::EMPTY,
        accesses: AccessMask::EMPTY,
    };
    let copy_read = BufferUses {
        stages: StageMask::COPY,
        accesses: AccessMask::COPY_READ,
    };
    let copy_write = BufferUses {
        stages: StageMask::COPY,
        accesses: AccessMask::COPY_WRITE,
    };
    let indirect_read = BufferUses {
        stages: StageMask::INDIRECT,
        accesses: AccessMask::INDIRECT_READ,
    };
    let transition = |buffer, bytes, from, to| {
        ResourceTransition::Buffer(BufferBarrier {
            target: BufferSlice {
                buffer,
                range: 0..bytes,
            },
            usage: StateTransition { from, to },
            ownership: None,
        })
    };
    encoder.transition_resources(&[
        transition(&predicates, 16, common, indirect_read),
        transition(&source, 8, common, copy_read),
        transition(&target, 16, common, copy_write),
    ])?;

    // The GPU snapshots each condition when it executes SetPredication.
    for offset in [0, 8] {
        predication.set(
            &mut encoder,
            Some(Predicate {
                buffer: &predicates,
                offset,
                op: PredicateOp::SkipIfZero,
            }),
        )?;
        encoder.copy_buffer(&source, 0, &target, offset, 8)?;
    }
    // Readback must run unconditionally even if the last predicate skipped work.
    predication.set(&mut encoder, None)?;
    encoder.transition_resources(&[transition(&target, 16, copy_write, copy_read)])?;
    let ticket = encoder.readback_buffer(&target, 0..16)?;
    let work = encoder.finish()?;
    // SAFETY: this plan describes a single command step on the recording lane.
    let plan = unsafe {
        SubmissionPlan::from_compiled(
            PlanId {
                device: device.id(),
                ordinal: 1,
            },
            Arc::from([StepDesc {
                lane,
                kind: StepKind::Commands,
                waits: vec![],
            }]),
        )
    };
    let step = plan.step(0);
    // SAFETY: the work belongs to this device and is consumed once on its lane.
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
        // Any native work accepted before failure must retire before the
        // owning outcome and example resources are dropped.
        if let Err(error) = utils::block_on(device.wait_idle()) {
            eprintln!("24_predication: could not drain submitted work: {error}");
            std::process::exit(1);
        }
        return Err(Error::InvalidState);
    };
    let point = &receipt
        .checkpoints
        .first()
        .ok_or(Error::InvalidState)?
        .point;
    utils::block_on(device.wait_completion(point))?;
    // SAFETY: this completion covers the command list that records the ticket.
    let result = unsafe { utils::block_on(device.read_after(ticket, point))? };
    let values = [0, 8].map(|offset| {
        u64::from_le_bytes(
            result.bytes[offset..offset + 8]
                .try_into()
                .expect("one 64-bit word"),
        )
    });
    if values != [0, 42] {
        return Err(Error::Backend(format!(
            "unexpected predication output: {values:?}"
        )));
    }
    println!(
        "Zero condition left the first word at {}; nonzero condition copied {}.",
        values[0], values[1]
    );
    Ok(())
}

#[cfg(windows)]
fn main() {
    if let Err(error) = run() {
        eprintln!("24_predication: {error}");
        std::process::exit(1);
    }
}

#[cfg(not(windows))]
fn main() {
    eprintln!("24_predication requires DX12 on Windows");
    std::process::exit(1);
}
