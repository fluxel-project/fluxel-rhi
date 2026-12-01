//! Native feature discovery and explicit queue boundaries under predication.

use super::*;
use windows::{
    Win32::{Foundation::E_NOTIMPL, Graphics::Direct3D12::*},
    core::Interface,
};

#[test]
fn predicate_domain_matches_native_adapter_support() {
    let host = Dx12Instance::new().unwrap();
    let instance = host.instance().unwrap();
    let mut adapters = instance.enumerate().unwrap();
    if let Ok(software) = instance.request_adapter(AdapterPreference::Software) {
        if !adapters.iter().any(|adapter| adapter.id == software.id) {
            adapters.push(software);
        }
    }
    assert!(!adapters.is_empty());
    let mut unsupported = 0;
    for adapter in adapters {
        let device = block(instance.open(DeviceRequest {
            adapter: adapter.id,
            required_features: vec![],
        }))
        .unwrap();
        let interop = device.native_interop().unwrap();
        // SAFETY: the guarded native device outlives the synchronous query.
        let (expected, route) = unsafe {
            let guard = interop.acquire(NativeInteropRequest::Device).unwrap();
            let pointer = guard.raw_pointer();
            let native = ID3D12Device::from_raw_borrowed(&pointer).unwrap();
            let mut facts = D3D12_FEATURE_DATA_PREDICATION::default();
            match native.CheckFeatureSupport(
                D3D12_FEATURE_PREDICATION,
                std::ptr::from_mut(&mut facts).cast(),
                std::mem::size_of_val(&facts) as u32,
            ) {
                Ok(()) => (facts.Supported.as_bool(), "explicit".to_string()),
                Err(error) if error.code() == E_NOTIMPL => (true, "legacy E_NOTIMPL".to_string()),
                Err(error) => (false, format!("unavailable {:?}", error.code())),
            }
        };
        assert_eq!(device.capabilities().predication, expected);
        assert_eq!(device.predication().is_some(), expected);
        unsupported += usize::from(!expected);
        println!("{}: predication={expected}, probe={route}", adapter.name);
    }
    println!("predication unavailable on {unsupported} enumerated adapter entries");
}

#[test]
fn active_predication_refuses_native_queue_split() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let Some(domain) = device.predication() else {
        eprintln!("SKIP: predication unavailable");
        return;
    };
    if !device.capabilities().residency_queue_waits
        || !device.capabilities().committed_resource_residency
    {
        eprintln!("SKIP: committed residency wait unavailable");
        return;
    }
    let memory = device.memory().unwrap();
    let predicate = memory
        .committed_buffer(&BufferDesc {
            label: None,
            size: 8,
            usage: BufferUsage::COPY_DST | BufferUsage::COPY_SRC | BufferUsage::INDIRECT,
            memory: MemoryClass::Device,
        })
        .unwrap();
    let residency = memory
        .enqueue_committed_residency_for_queue(
            ResidencyResource::Buffer(&predicate),
            ResidencyBudget::AllowOverBudget,
        )
        .unwrap();
    for lane in device
        .lanes()
        .iter()
        .filter(|lane| matches!(lane.class, LaneClass::Graphics | LaneClass::Compute))
    {
        let record = || {
            let mut encoder = device.encoder(lane.id).unwrap();
            encoder
                .write_buffer(&predicate, 0, &1u64.to_le_bytes())
                .unwrap();
            encoder
                .transition_resources(&[ResourceTransition::Buffer(BufferBarrier {
                    target: BufferSlice {
                        buffer: &predicate,
                        range: 0..8,
                    },
                    usage: StateTransition {
                        from: BufferUses {
                            stages: StageMask::EMPTY,
                            accesses: AccessMask::EMPTY,
                        },
                        to: BufferUses {
                            stages: StageMask::INDIRECT,
                            accesses: AccessMask::INDIRECT_READ,
                        },
                    },
                    ownership: None,
                })])
                .unwrap();
            domain
                .set(
                    &mut encoder,
                    Some(Predicate {
                        buffer: &predicate,
                        offset: 0,
                        op: PredicateOp::SkipIfZero,
                    }),
                )
                .unwrap();
            encoder
        };
        let mut refused = record();
        assert!(matches!(
            refused.wait_for_residency(&residency),
            Err(Error::InvalidState)
        ));
        assert!(matches!(refused.finish(), Err(Error::InvalidState)));

        let mut accepted = record();
        domain.set(&mut accepted, None).unwrap();
        accepted.wait_for_residency(&residency).unwrap();
        accepted
            .transition_resources(&[ResourceTransition::Buffer(BufferBarrier {
                target: BufferSlice {
                    buffer: &predicate,
                    range: 0..8,
                },
                usage: StateTransition {
                    from: BufferUses {
                        stages: StageMask::INDIRECT,
                        accesses: AccessMask::INDIRECT_READ,
                    },
                    to: BufferUses {
                        stages: StageMask::COPY,
                        accesses: AccessMask::COPY_READ,
                    },
                },
                ownership: None,
            })])
            .unwrap();
        let ticket = accepted.readback_buffer(&predicate, 0..8).unwrap();
        let point = submit(
            &device,
            lane.id,
            84_030 + u64::from(lane.id.ordinal),
            accepted.finish().unwrap(),
        );
        block(device.wait_completion(&point)).unwrap();
        // SAFETY: the completion point includes the suffix copy into the ticket.
        let read = unsafe { block(device.read_after(ticket, &point)) }.unwrap();
        assert_eq!(read.bytes, 1u64.to_le_bytes());
        println!(
            "{:?}: active predicate refuses split; clear permits explicit wait",
            lane.class
        );
    }
    // SAFETY: all queue uses have completed and the loop never evicted the initial reference.
    unsafe { memory.evict_committed(ResidencyResource::Buffer(&predicate)) }.unwrap();
}
