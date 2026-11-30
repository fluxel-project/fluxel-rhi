//! Ordered texture readback for the per-face stencil fixture.

use super::*;

pub(super) fn read_color(
    d: &Device<Dx12>,
    lane: LaneId,
    initialize: RecordedWork<Dx12>,
    mut e: CommandEncoder<Dx12>,
    color: &Texture<Dx12>,
    render: TextureUses,
    layers: u32,
) -> Vec<u8> {
    e.transition_resources(&[transition(
        color,
        (TextureAspects::COLOR, layers),
        render,
        TextureUses {
            stages: StageMask::COPY,
            accesses: AccessMask::COPY_READ,
        },
        ImageLayout::ColorAttachment,
        ImageLayout::CopySrc,
    )])
    .unwrap();
    let size = SIZE * u64::from(layers);
    let dst = d
        .create_buffer(&BufferDesc {
            label: None,
            size,
            usage: BufferUsage::COPY_DST | BufferUsage::MAP_READ,
            memory: MemoryClass::Readback,
        })
        .unwrap();
    for layer in 0..layers {
        e.texture_to_buffer(
            TextureRegion {
                texture: color,
                mip: 0,
                origin: [0, 0, layer],
                extent: [WIDTH, HEIGHT, 1],
                aspect: TextureAspects::COLOR,
            },
            &dst,
            TexelCopyBufferLayout {
                offset: SIZE * u64::from(layer),
                bytes_per_row: PITCH,
                rows_per_image: HEIGHT,
            },
        )
        .unwrap();
    }
    let ticket = e.readback_buffer(&dst, 0..size).unwrap();
    let work = e.finish().unwrap();
    // SAFETY: the step submits initialization followed by testing on their shared lane.
    let plan = unsafe {
        SubmissionPlan::from_compiled(
            PlanId {
                device: d.id(),
                ordinal: 0x5fe,
            },
            Arc::from([StepDesc {
                lane,
                kind: StepKind::Commands,
                waits: vec![],
            }]),
        )
    };
    let step = plan.step(0);
    // SAFETY: the recorded work is submitted once and all input objects stay live.
    let outcome = unsafe {
        d.queue().submit(SubmitPacket {
            plan,
            steps: vec![BoundStep {
                step,
                payload: StepPayload::Commands(vec![initialize, work]),
            }],
            completion: CompletionRequest::End,
        })
    };
    let SubmitOutcome::Accepted(receipt) = outcome else {
        panic!("stencil submission rejected")
    };
    let point = &receipt.checkpoints[0].point;
    block(d.wait_completion(point)).unwrap();
    // SAFETY: this completion point covers the only copy into the ticket.
    unsafe { block(d.read_after(ticket, point)).unwrap().bytes }
}
