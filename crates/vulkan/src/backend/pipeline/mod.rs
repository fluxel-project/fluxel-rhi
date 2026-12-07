//! Focused Vulkan pipeline lowering modules.
//!
//! These modules turn already validated Core descriptions into Vulkan layouts,
//! descriptor sets, and pipelines. Their RAII wrappers retain every native
//! dependency until command recording and fence-owned submission retention no
//! longer reference it; they do not schedule work or infer resource hazards.

pub(super) mod attachments;
mod binding;
pub(crate) mod cache;
mod compute;
pub(crate) mod descriptor_pool;
pub(crate) mod fixed;
mod vertex_format;
pub(super) use vertex_format::checked_format as checked_vertex_format;
pub(crate) use vertex_format::vformat as native_vertex_format;
mod layout;
mod raster;
pub(crate) mod specialization;

pub use binding::{VulkanBindGroup, VulkanBindGroupLayout};
pub use cache::VulkanPipelineCache;
pub use compute::VulkanComputePipeline;
pub(crate) use layout::PushConstants;
pub use layout::VulkanPipelineLayout;
pub use raster::VulkanRasterPipeline;

pub(crate) use binding::{create_group, create_group_layout, group_layout_support};
pub(crate) use compute::{compute_pipeline_support, create_compute};
pub(crate) use layout::{create_layout, pipeline_layout_support};
pub(crate) use raster::{create_raster, raster_pipeline_support};
