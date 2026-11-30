
DX12 exposes direct-list interval totals through
[`QueryKind::PipelineStatistics`](fluxel_rhi_core::api::QueryKind::PipelineStatistics).

```rust,no_run
use fluxel_rhi_core::api::{Device, QueryKind};
use fluxel_rhi_dx12::Dx12;

fn has_interval_queries(device: &Device<Dx12>) -> bool {
    device.queries(QueryKind::PipelineStatistics).is_some()
}
```

The stage-boundary sampling accessor is available only for backends that
implement the separate Core SPI.

```compile_fail
use fluxel_rhi_core::api::Device;
use fluxel_rhi_dx12::Dx12;

fn has_boundary_samples(device: &Device<Dx12>) -> bool {
    device.pass_statistics().is_some()
}
```
