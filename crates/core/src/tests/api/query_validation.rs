//! Query domain and bounds validation before native calls.
use super::{type_contract_tests::NativeShared, *};
use std::cell::Cell;

thread_local! {
    static CALLS: Cell<u32> = const { Cell::new(0) };
    static QUERY_SUPPORTED_CALLS: Cell<u32> = const { Cell::new(0) };
    static PASS_STATISTICS_FIELDS_CALLS: Cell<u32> = const { Cell::new(0) };
    static INVALID_TIMESTAMP: Cell<Option<u64>> = const { Cell::new(None) };
}
fn called() {
    CALLS.with(|c| c.set(c.get() + 1));
}
fn calls() -> u32 {
    CALLS.with(Cell::get)
}

impl QueryBackend for NativeShared {
    fn timestamp_result_format(_: &Arc<()>) -> TimestampResultFormat {
        TimestampResultFormat {
            invalid_value: INVALID_TIMESTAMP.with(Cell::get),
        }
    }
    fn query_supported(_: &Arc<()>, _: QueryKind) -> bool {
        QUERY_SUPPORTED_CALLS.with(|calls| calls.set(calls.get() + 1));
        true
    }
    fn create_query_set(_: &Arc<()>, _: &QueryDesc) -> Result<Arc<()>> {
        called();
        Ok(Arc::new(()))
    }
    fn write_timestamp(_: &mut (), _: &Arc<()>, _: u32) -> Result<()> {
        called();
        Ok(())
    }
    fn begin_occlusion(_: &mut (), _: &Arc<()>, _: u32) -> Result<()> {
        called();
        Ok(())
    }
    fn reset_queries(_: &mut (), _: &Arc<()>, _: Range<u32>) -> Result<()> {
        called();
        Ok(())
    }
    fn end_occlusion(_: &mut ()) -> Result<()> {
        called();
        Ok(())
    }
    fn begin_statistics(_: &mut (), _: &Arc<()>, _: u32) -> Result<()> {
        called();
        Ok(())
    }
    fn end_statistics(_: &mut ()) -> Result<()> {
        called();
        Ok(())
    }
    fn resolve_queries(_: &mut (), _: &Arc<()>, _: Range<u32>, _: &Arc<()>, _: u64) -> Result<()> {
        called();
        Ok(())
    }
}
impl PassStatisticsBackend for NativeShared {
    fn pass_statistics_fields(_: &Arc<()>) -> StatisticsFields {
        PASS_STATISTICS_FIELDS_CALLS.with(|calls| calls.set(calls.get() + 1));
        StatisticsFields::VERTEX_INVOCATIONS
    }
    fn pass_statistics_invalid_value(_: &Arc<()>) -> Option<u64> {
        Some(u64::MAX)
    }
    fn create_pass_statistics(_: &Arc<()>, _: StatisticsPass, _: u32) -> Result<Arc<()>> {
        called();
        Ok(Arc::new(()))
    }
    fn prepare_pass_statistics(_: &mut (), _: &Arc<()>, _: u32, _: StatisticsPass) -> Result<()> {
        called();
        Ok(())
    }
    fn resolve_pass_statistics(
        _: &mut (),
        _: &Arc<()>,
        _: Range<u32>,
        _: &Arc<()>,
        _: u64,
    ) -> Result<()> {
        called();
        Ok(())
    }
}

#[test]
fn pass_statistics_validate_before_preparing_a_native_pass() {
    CALLS.with(|c| c.set(0));
    let device = device();
    let domain = device.pass_statistics().unwrap();
    assert_eq!(std::mem::size_of::<StatisticsSample>(), 64);
    assert_eq!(StatisticsPass::Raster.result_stride(), 256);
    assert_eq!(StatisticsPass::Compute.result_stride(), 128);
    assert!(
        domain
            .fields()
            .contains(StatisticsFields::VERTEX_INVOCATIONS)
    );
    assert!(
        !domain
            .fields()
            .contains(StatisticsFields::FRAGMENT_INVOCATIONS)
    );
    assert_eq!(domain.invalid_value(), Some(u64::MAX));
    assert!(matches!(
        domain.create(StatisticsPass::Raster, 0),
        Err(Error::InvalidRange)
    ));
    let set = domain.create(StatisticsPass::Raster, 1).unwrap();
    let mut enc = encoder(&device);
    let other = self::device();
    let foreign = other
        .queries(QueryKind::Timestamp)
        .unwrap()
        .create(&QueryDesc {
            kind: QueryKind::Timestamp,
            count: 1,
        })
        .unwrap();
    let desc = RasterPassDesc {
        label: None,
        colors: &[],
        depth_stencil: None,
        render_area: Rect {
            x: 0,
            y: 0,
            width: 1,
            height: 1,
        },
        multiview_mask: None,
        timestamp_writes: Some(PassTimestampWrites {
            set: &foreign,
            begin: Some(0),
            end: None,
        }),
        occlusion_query_set: None,
        secondary_inheritance: None,
    };
    let before = calls();
    assert!(matches!(
        domain.begin_raster(&mut enc, &set, 0, &desc),
        Err(Error::WrongDevice)
    ));
    assert_eq!(calls(), before);
    assert!(matches!(
        domain.begin_raster(&mut enc, &set, 1, &desc),
        Err(Error::InvalidRange)
    ));
    assert_eq!(calls(), before);
    assert!(matches!(
        domain.begin_compute(&mut enc, &set, 0),
        Err(Error::InvalidState)
    ));
    assert_eq!(calls(), before);
    let compute_set = domain.create(StatisticsPass::Compute, 1).unwrap();
    let mut foreign_encoder = encoder(&other);
    let before = calls();
    assert!(matches!(
        domain.begin_compute(&mut foreign_encoder, &compute_set, 0),
        Err(Error::WrongDevice)
    ));
    assert_eq!(calls(), before);
    assert!(matches!(
        domain.begin_compute(&mut enc, &compute_set, 0),
        Err(Error::Unsupported("compute"))
    ));
    assert_eq!(calls(), before);
}
fn device() -> Device<NativeShared> {
    let id = DeviceId::allocate().unwrap();
    let mut caps = DeviceCapabilities::default();
    caps.timestamp = true;
    caps.occlusion = true;
    caps.pipeline_statistics = true;
    // SAFETY: the mock native device belongs to this newly allocated ID.
    unsafe { Device::from_native(id, Arc::new(()), caps) }
}
#[test]
fn query_domains_require_advertised_capabilities_before_backend_probe() {
    QUERY_SUPPORTED_CALLS.with(|calls| calls.set(0));
    PASS_STATISTICS_FIELDS_CALLS.with(|calls| calls.set(0));
    let id = DeviceId::allocate().unwrap();
    let unavailable = unsafe {
        Device::<NativeShared>::from_native(id, Arc::new(()), DeviceCapabilities::default())
    };

    assert!(unavailable.queries(QueryKind::Timestamp).is_none());
    assert!(unavailable.queries(QueryKind::Occlusion).is_none());
    assert!(unavailable.queries(QueryKind::PipelineStatistics).is_none());
    assert!(unavailable.pass_statistics().is_none());
    QUERY_SUPPORTED_CALLS.with(|calls| assert_eq!(calls.get(), 0));
    PASS_STATISTICS_FIELDS_CALLS.with(|calls| assert_eq!(calls.get(), 0));

    let available = device();
    assert!(available.queries(QueryKind::Timestamp).is_some());
    assert!(available.queries(QueryKind::Occlusion).is_some());
    assert!(available.queries(QueryKind::PipelineStatistics).is_some());
    assert!(available.pass_statistics().is_some());
    QUERY_SUPPORTED_CALLS.with(|calls| assert_eq!(calls.get(), 3));
    PASS_STATISTICS_FIELDS_CALLS.with(|calls| assert_eq!(calls.get(), 1));
}
fn encoder(device: &Device<NativeShared>) -> CommandEncoder<NativeShared> {
    CommandEncoder::new(
        device,
        LaneId {
            device: device.id(),
            ordinal: 0,
        },
    )
    .unwrap()
}
#[test]
fn query_result_layout_and_frequency_are_explicit() {
    assert_eq!(QueryKind::Timestamp.result_stride(), 8);
    assert_eq!(QueryKind::Occlusion.result_stride(), 8);
    assert_eq!(QueryKind::PipelineStatistics.result_stride(), 88);
    assert_eq!(std::mem::size_of::<PipelineStatistics>(), 88);
    let device = device();
    let lane = LaneId {
        device: device.id(),
        ordinal: 0,
    };
    assert_eq!(
        device.queries(QueryKind::Timestamp).unwrap().resolve_mode(),
        QueryResolveMode::Ordered
    );
    assert_eq!(
        device
            .queries(QueryKind::Timestamp)
            .unwrap()
            .timestamp_frequency(lane),
        None
    );
}
#[test]
fn timestamp_result_format_preserves_zero_and_detects_reserved_slot() {
    let device = device();
    let timestamps = device.queries(QueryKind::Timestamp).unwrap();
    let default = timestamps.timestamp_result_format().unwrap();
    assert_eq!(default.invalid_value, None);
    assert_eq!(default.decode(0), Ok(0));
    assert_eq!(default.decode(u64::MAX), Ok(u64::MAX));
    let reserved = TimestampResultFormat {
        invalid_value: Some(u64::MAX),
    };
    assert_eq!(reserved.decode(0), Ok(0));
    assert_eq!(reserved.decode(u64::MAX), Err(InvalidTimestampSample));
    assert_eq!(
        device
            .queries(QueryKind::Occlusion)
            .unwrap()
            .timestamp_result_format(),
        None
    );
}

#[test]
fn timestamp_elapsed_uses_valid_bits_and_rejects_reserved_samples_before_arithmetic() {
    let clock = TimestampClock {
        period_ns: 2.5,
        valid_bits: 8,
    };
    assert_eq!(clock.elapsed_ns(0x72fe, 0x1103), Some(12.5));
    assert_eq!(clock.elapsed_ns(0x0120, 0xab22), Some(5.0));
    assert_eq!(
        TimestampClock {
            valid_bits: 64,
            ..clock
        }
        .elapsed_ns(u64::MAX, 1),
        Some(5.0)
    );

    let id = DeviceId::allocate().unwrap();
    let lane = LaneId {
        device: id,
        ordinal: 0,
    };
    let caps = DeviceCapabilities {
        timestamp: true,
        lanes: Arc::from([LaneInfo {
            id: lane,
            class: LaneClass::Graphics,
            routes: vec![],
        }]),
        ..Default::default()
    };
    // SAFETY: the mock device and its lane belong to this freshly allocated ID.
    let device = unsafe { Device::<NativeShared>::from_native(id, Arc::new(()), caps) };
    let timestamps = device.queries(QueryKind::Timestamp).unwrap();
    INVALID_TIMESTAMP.with(|sentinel| sentinel.set(Some(u64::MAX)));
    assert_eq!(
        timestamps.elapsed_timestamp_ns(lane, u64::MAX, 1),
        Err(Error::InvalidState)
    );
    assert_eq!(
        timestamps.elapsed_timestamp_ns(lane, 1, u64::MAX),
        Err(Error::InvalidState)
    );
    INVALID_TIMESTAMP.with(|sentinel| sentinel.set(None));
    assert_eq!(
        timestamps.elapsed_timestamp_ns(lane, 0, 1),
        Err(Error::Unsupported("timestamp clock"))
    );
}

#[test]
fn query_domain_and_bounds_are_checked_before_backend() {
    CALLS.with(|c| c.set(0));
    let device = device();
    let other = self::device();
    let timestamps = device.queries(QueryKind::Timestamp).unwrap();
    let occlusions = device.queries(QueryKind::Occlusion).unwrap();
    let stats = device.queries(QueryKind::PipelineStatistics).unwrap();
    assert!(matches!(
        timestamps.create(&QueryDesc {
            kind: QueryKind::Occlusion,
            count: 1
        }),
        Err(Error::InvalidState)
    ));
    assert!(matches!(
        timestamps.create(&QueryDesc {
            kind: QueryKind::Timestamp,
            count: 0
        }),
        Err(Error::InvalidRange)
    ));
    assert_eq!(calls(), 0);
    let ts = timestamps
        .create(&QueryDesc {
            kind: QueryKind::Timestamp,
            count: 2,
        })
        .unwrap();
    let occ = occlusions
        .create(&QueryDesc {
            kind: QueryKind::Occlusion,
            count: 1,
        })
        .unwrap();
    let foreign = other
        .queries(QueryKind::Timestamp)
        .unwrap()
        .create(&QueryDesc {
            kind: QueryKind::Timestamp,
            count: 1,
        })
        .unwrap();
    assert_eq!((ts.kind(), ts.count()), (QueryKind::Timestamp, 2));
    let mut enc = encoder(&device);
    let foreign_enc = &mut encoder(&other);
    // SAFETY: the mock buffer is owned by the corresponding mock device.
    let dst = unsafe { Buffer::from_native(device.id(), Arc::new(())) };
    let before = calls();
    assert!(matches!(
        timestamps.timestamp(&mut enc, &occ, 0),
        Err(Error::InvalidState)
    ));
    assert!(matches!(
        occlusions.timestamp(&mut enc, &occ, 0),
        Err(Error::InvalidState)
    ));
    assert!(matches!(
        timestamps.timestamp(&mut enc, &ts, 2),
        Err(Error::InvalidRange)
    ));
    assert!(matches!(
        timestamps.timestamp(&mut enc, &foreign, 0),
        Err(Error::WrongDevice)
    ));
    assert!(matches!(
        timestamps.timestamp(foreign_enc, &ts, 0),
        Err(Error::WrongDevice)
    ));
    assert!(matches!(stats.end_statistics(&mut enc), Ok(())));
    let before = before + 1;
    assert!(matches!(
        timestamps.end_statistics(&mut enc),
        Err(Error::InvalidState)
    ));
    assert!(matches!(
        timestamps.reset(&mut enc, &ts, 0..0),
        Err(Error::InvalidRange)
    ));
    assert!(matches!(
        timestamps.reset(&mut enc, &ts, 1..3),
        Err(Error::InvalidRange)
    ));
    assert!(matches!(
        timestamps.resolve(&mut enc, &ts, Range { start: 2, end: 1 }, &dst, 0),
        Err(Error::InvalidRange)
    ));
    assert!(matches!(
        occlusions.resolve(&mut enc, &ts, 0..1, &dst, 0),
        Err(Error::InvalidState)
    ));
    assert_eq!(calls(), before);
    timestamps.timestamp(&mut enc, &ts, 1).unwrap();
    timestamps.reset(&mut enc, &ts, 0..2).unwrap();
    timestamps.resolve(&mut enc, &ts, 0..2, &dst, 0).unwrap();
    assert_eq!(calls(), before + 3);
}

#[test]
fn raster_pass_rejects_invalid_query_metadata_before_backend() {
    let device = device();
    let other = self::device();
    let ts = device
        .queries(QueryKind::Timestamp)
        .unwrap()
        .create(&QueryDesc {
            kind: QueryKind::Timestamp,
            count: 2,
        })
        .unwrap();
    let occ = device
        .queries(QueryKind::Occlusion)
        .unwrap()
        .create(&QueryDesc {
            kind: QueryKind::Occlusion,
            count: 1,
        })
        .unwrap();
    let foreign = other
        .queries(QueryKind::Timestamp)
        .unwrap()
        .create(&QueryDesc {
            kind: QueryKind::Timestamp,
            count: 1,
        })
        .unwrap();
    let mut enc = encoder(&device);
    let mut desc = RasterPassDesc {
        label: None,
        colors: &[],
        depth_stencil: None,
        render_area: Rect {
            x: 0,
            y: 0,
            width: 1,
            height: 1,
        },
        multiview_mask: None,
        timestamp_writes: None,
        occlusion_query_set: Some(&ts),
        secondary_inheritance: None,
    };
    assert!(matches!(enc.begin_raster(&desc), Err(Error::InvalidState)));
    desc.occlusion_query_set = Some(&occ);
    desc.timestamp_writes = Some(PassTimestampWrites {
        set: &occ,
        begin: Some(0),
        end: None,
    });
    assert!(matches!(enc.begin_raster(&desc), Err(Error::InvalidState)));
    desc.timestamp_writes = Some(PassTimestampWrites {
        set: &ts,
        begin: Some(2),
        end: None,
    });
    assert!(matches!(enc.begin_raster(&desc), Err(Error::InvalidRange)));
    desc.timestamp_writes = Some(PassTimestampWrites {
        set: &ts,
        begin: None,
        end: Some(2),
    });
    assert!(matches!(enc.begin_raster(&desc), Err(Error::InvalidRange)));
    desc.timestamp_writes = Some(PassTimestampWrites {
        set: &foreign,
        begin: Some(0),
        end: None,
    });
    assert!(matches!(enc.begin_raster(&desc), Err(Error::WrongDevice)));
    desc.timestamp_writes = Some(PassTimestampWrites {
        set: &ts,
        begin: Some(0),
        end: Some(1),
    });
    enc.begin_raster(&desc).unwrap().finish().unwrap();
}
