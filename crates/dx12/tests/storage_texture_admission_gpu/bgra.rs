//! Real-GPU typed BGRA UAV store with raw-byte readback.

use super::*;
use std::sync::Arc;

const RAW_BGRA: [u8; 4] = [201, 113, 17, 255];
const SOURCE: &[u8] = br#"
RWTexture2D<unorm float4> target : register(u0);
[numthreads(1, 1, 1)] void main() {
  target[uint2(0, 0)] = float4(17.0 / 255.0, 113.0 / 255.0, 201.0 / 255.0, 1.0);
}
"#;

#[test]
fn bgra8_storage_write_preserves_raw_bgra_order() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let Some(layout) = check_layout(
        &device,
        TextureFormat::Bgra8Unorm,
        TextureViewDimension::D2,
        StorageAccess::Write,
        &[ShaderStage::Compute],
    ) else {
        eprintln!("SKIP: BGRA8 typed UAV store unavailable on this DX12 adapter");
        return;
    };
    let desc = TextureDesc {
        usage: TextureUsage::STORAGE_BINDING | TextureUsage::COPY_SRC,
        ..texture_desc(TextureFormat::Bgra8Unorm, 1)
    };
    if let Support::Unsupported(reason) = device.texture_support(&desc) {
        eprintln!("SKIP: BGRA8 storage/copy allocation unavailable: {reason}");
        return;
    }
    let texture = device.create_texture(&desc).unwrap();
    let view = device
        .create_view(
            &texture,
            &view_desc(TextureFormat::Bgra8Unorm, TextureViewDimension::D2, 0..1),
        )
        .unwrap();
    let group = device
        .create_bind_group(&BindGroupDesc {
            label: None,
            layout: &layout,
            entries: &[BindGroupEntry {
                binding: 0,
                resource: BindingResource::TextureView(&view),
            }],
        })
        .unwrap();
    let pipeline_layout = device
        .create_pipeline_layout(&PipelineLayoutDesc {
            label: None,
            groups: &[&layout],
            push_constants: &[],
        })
        .unwrap();
    let shader = block(device.shader(ShaderDesc {
        label: None,
        format: ShaderFormat::Hlsl(60),
        bytes: Arc::from(SOURCE),
        entries: vec![ShaderEntryPoint {
            name: "main".into(),
            stage: ShaderStage::Compute,
            workgroup_size: Some([1, 1, 1]),
        }],
        required_features: vec![],
    }))
    .unwrap();
    let pipeline = block(
        device
            .compute()
            .unwrap()
            .create_pipeline(ComputePipelineDesc {
                label: None,
                layout: pipeline_layout,
                compute: PipelineStage {
                    module: shader,
                    entry: "main".into(),
                    constants: vec![],
                },
                cache: None,
                required_subgroup_size: None,
            }),
    )
    .unwrap();
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let readback = device
        .create_buffer(&BufferDesc {
            label: None,
            size: 256,
            usage: BufferUsage::COPY_DST | BufferUsage::MAP_READ,
            memory: MemoryClass::Readback,
        })
        .unwrap();
    let mut encoder = device.encoder(lane).unwrap();
    let empty = TextureUses {
        stages: StageMask::EMPTY,
        accesses: AccessMask::EMPTY,
    };
    let write = TextureUses {
        stages: StageMask::COMPUTE,
        accesses: AccessMask::SHADER_WRITE,
    };
    let copy = TextureUses {
        stages: StageMask::COPY,
        accesses: AccessMask::COPY_READ,
    };
    let transition = |from, to, old, new| {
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
    encoder
        .transition_resources(&[transition(
            empty,
            write,
            ImageLayout::Undefined,
            ImageLayout::General,
        )])
        .unwrap();
    let mut pass = device.compute().unwrap().begin(&mut encoder).unwrap();
    pass.set_pipeline(&pipeline).unwrap();
    pass.set_bind_group(0, &group, &[]).unwrap();
    pass.dispatch([1, 1, 1]).unwrap();
    pass.finish().unwrap();
    encoder
        .transition_resources(&[transition(
            write,
            copy,
            ImageLayout::General,
            ImageLayout::CopySrc,
        )])
        .unwrap();
    encoder
        .texture_to_buffer(
            TextureRegion {
                texture: &texture,
                mip: 0,
                origin: [0, 0, 0],
                extent: [1, 1, 1],
                aspect: TextureAspects::COLOR,
            },
            &readback,
            TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: 256,
                rows_per_image: 1,
            },
        )
        .unwrap();
    let ticket = encoder.readback_buffer(&readback, 0..256).unwrap();
    let work = encoder.finish().unwrap();
    let plan = unsafe {
        SubmissionPlan::from_compiled(
            PlanId {
                device: device.id(),
                ordinal: 181_973,
            },
            Arc::from([StepDesc {
                lane,
                kind: StepKind::Commands,
                waits: vec![],
            }]),
        )
    };
    let step = plan.step(0);
    let SubmitOutcome::Accepted(receipt) = (unsafe {
        device.queue().submit(SubmitPacket {
            plan,
            steps: vec![BoundStep {
                step,
                payload: StepPayload::Commands(vec![work]),
            }],
            completion: CompletionRequest::End,
        })
    }) else {
        panic!("BGRA storage submission rejected")
    };
    let point = receipt.checkpoints.into_iter().next().unwrap().point;
    block(device.wait_completion(&point)).unwrap();
    let bytes = unsafe { block(device.read_after(ticket, &point)).unwrap().bytes };
    println!("BGRA8 typed-UAV raw bytes={:?}", &bytes[..4]);
    assert_eq!(&bytes[..4], &RAW_BGRA);
}
