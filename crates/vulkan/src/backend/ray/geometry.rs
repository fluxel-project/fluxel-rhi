//! Vulkan acceleration-structure geometry and backing input validation.

use super::super::{Vulkan, VulkanBuffer};
use super::prepared_input::PreparedInputId;
use ash::vk;
use fluxel_rhi_core::api::{self, Error, Result};

pub(super) struct Inputs {
    pub(super) geometries: Vec<vk::AccelerationStructureGeometryKHR<'static>>,
    pub(super) counts: Vec<u32>,
    pub(super) buffers: Vec<VulkanBuffer>,
    pub(super) prepared: Vec<PreparedInputId>,
    pub(super) top: bool,
    flags: vk::BuildAccelerationStructureFlagsKHR,
}
fn checked_address(
    buffer: &VulkanBuffer,
    offset: u64,
    count: u32,
    stride: u64,
    item: u64,
    align: u64,
) -> Result<u64> {
    if !buffer.0.usage.contains(api::BufferUsage::ACCEL_BUILD_INPUT)
        || count == 0
        || stride < item
        || stride % align != 0
    {
        return Err(Error::InvalidRange);
    }
    let end = u64::from(count - 1)
        .checked_mul(stride)
        .and_then(|x| x.checked_add(item))
        .and_then(|x| x.checked_add(offset))
        .ok_or(Error::InvalidRange)?;
    let address = buffer
        .device_address()?
        .checked_add(offset)
        .ok_or(Error::InvalidRange)?;
    if end > buffer.0.size || address % align != 0 {
        return Err(Error::InvalidRange);
    }
    Ok(address)
}
impl Inputs {
    pub(super) fn tlas(layout: api::GpuTlasLayout, address: u64) -> Result<Self> {
        if layout.count == 0 {
            return Err(Error::InvalidRange);
        }
        let data = vk::AccelerationStructureGeometryInstancesDataKHR::default()
            .array_of_pointers(false)
            .data(vk::DeviceOrHostAddressConstKHR {
                device_address: address,
            });
        Ok(Self {
            geometries: vec![
                vk::AccelerationStructureGeometryKHR::default()
                    .geometry_type(vk::GeometryTypeKHR::INSTANCES)
                    .geometry(vk::AccelerationStructureGeometryDataKHR { instances: data }),
            ],
            counts: vec![layout.count],
            buffers: Vec::new(),
            prepared: Vec::new(),
            top: true,
            flags: build_flags(layout.fast_trace, layout.allow_update),
        })
    }

    pub(super) fn new(desc: &api::AccelerationDesc<Vulkan>, instance_address: u64) -> Result<Self> {
        let mut geometries = Vec::new();
        let mut counts = Vec::new();
        let mut buffers = Vec::new();
        let mut prepared = Vec::new();
        match &desc.input {
            api::AccelerationInput::Tlas(instances) => {
                return Self::tlas(
                    api::GpuTlasLayout {
                        count: u32::try_from(instances.len()).map_err(|_| Error::InvalidRange)?,
                        fast_trace: desc.fast_trace,
                        allow_update: desc.allow_update,
                    },
                    instance_address,
                );
            }
            api::AccelerationInput::PackedTlas(instances) => {
                return Self::tlas(
                    api::GpuTlasLayout {
                        count: instances.count(),
                        fast_trace: desc.fast_trace,
                        allow_update: desc.allow_update,
                    },
                    instance_address,
                );
            }
            api::AccelerationInput::Blas(items) => {
                if items.is_empty() {
                    return Err(Error::InvalidRange);
                }
                for item in items {
                    match item {
                        api::AccelerationGeometry::Triangles {
                            vertices,
                            vertex_offset,
                            vertex_count,
                            vertex_format,
                            stride,
                            opaque,
                            ..
                        }
                        | api::AccelerationGeometry::TransformedTriangles {
                            vertices,
                            vertex_offset,
                            vertex_count,
                            vertex_format,
                            stride,
                            opaque,
                            ..
                        }
                        | api::AccelerationGeometry::SnapshotTriangles {
                            vertices,
                            vertex_offset,
                            vertex_count,
                            vertex_format,
                            stride,
                            opaque,
                            ..
                        } => {
                            let format =
                                super::super::pipeline::native_vertex_format(*vertex_format)
                                    .ok_or(Error::Unsupported("Vulkan ray vertex format"))?;
                            let (components, alignment) = match *vertex_format {
                                api::VertexFormat::Float64(n) | api::VertexFormat::Uint64(n) => {
                                    (n, 8)
                                }
                                api::VertexFormat::Float32(n)
                                | api::VertexFormat::Uint32(n)
                                | api::VertexFormat::Sint32(n) => (n, 4),
                                api::VertexFormat::Float16(n)
                                | api::VertexFormat::Uint16(n)
                                | api::VertexFormat::Sint16(n)
                                | api::VertexFormat::Unorm16(n)
                                | api::VertexFormat::Snorm16(n) => (n, 2),
                                api::VertexFormat::Uint8(n)
                                | api::VertexFormat::Sint8(n)
                                | api::VertexFormat::Unorm8(n)
                                | api::VertexFormat::Snorm8(n) => (n, 1),
                                api::VertexFormat::Rgb10a2Unorm | api::VertexFormat::Bgra8Unorm => {
                                    return Err(Error::Unsupported(
                                        "Vulkan packed ray vertex format",
                                    ));
                                }
                            };
                            let size = u64::from(components) * alignment;
                            // SAFETY: Core checked all geometry resource device identities.
                            let vb = unsafe { vertices.native_ref() };
                            // SAFETY: the instance and physical device are retained by the buffer.
                            let properties = unsafe {
                                vb.0.device
                                    .instance
                                    .instance
                                    .get_physical_device_format_properties(
                                        vb.0.device.physical,
                                        format,
                                    )
                            };
                            if !properties.buffer_features.contains(
                                vk::FormatFeatureFlags::ACCELERATION_STRUCTURE_VERTEX_BUFFER_KHR,
                            ) {
                                return Err(Error::Unsupported("Vulkan ray vertex format"));
                            }
                            let vertex_address = checked_address(
                                vb,
                                *vertex_offset,
                                *vertex_count,
                                *stride,
                                size,
                                alignment,
                            )?;
                            buffers.push(vb.clone());
                            let indices = match item {
                                api::AccelerationGeometry::Triangles { indices, .. }
                                | api::AccelerationGeometry::TransformedTriangles {
                                    indices, ..
                                } => {
                                    indices.as_ref().map(|indices| {
                                        // SAFETY: Core checked the index buffer device identity.
                                        (
                                            unsafe { indices.buffer.native_ref() },
                                            indices.offset,
                                            indices.count,
                                            indices.format,
                                        )
                                    })
                                }
                                api::AccelerationGeometry::SnapshotTriangles {
                                    indices, ..
                                } => {
                                    // SAFETY: Core checked snapshot provenance. Builds only read its storage.
                                    let snapshot = unsafe { indices.native_ref() };
                                    prepared.push(snapshot.id.clone());
                                    Some((&snapshot.storage, 0, indices.count(), indices.format()))
                                }
                                _ => unreachable!("triangle geometry"),
                            };
                            let (itype, index_address, n) =
                                if let Some((ib, offset, count, format)) = indices {
                                    let (itype, width) = match format {
                                        api::IndexFormat::Uint16 => (vk::IndexType::UINT16, 2),
                                        api::IndexFormat::Uint32 => (vk::IndexType::UINT32, 4),
                                    };
                                    let address =
                                        checked_address(ib, offset, count, width, width, width)?;
                                    buffers.push(ib.clone());
                                    (itype, address, count)
                                } else {
                                    (vk::IndexType::NONE_KHR, 0, *vertex_count)
                                };
                            if n % 3 != 0 {
                                return Err(Error::InvalidRange);
                            }
                            let transform = match item {
                                api::AccelerationGeometry::TransformedTriangles {
                                    transform,
                                    transform_offset,
                                    ..
                                } => Some((transform, *transform_offset)),
                                api::AccelerationGeometry::SnapshotTriangles {
                                    transform, ..
                                } => transform.as_ref().map(|(buffer, offset)| (buffer, *offset)),
                                _ => None,
                            };
                            let transform_address = if let Some((buffer, offset)) = transform {
                                // SAFETY: Core checked the transform buffer's device identity.
                                let buffer = unsafe { buffer.native_ref() };
                                let bytes = std::mem::size_of::<vk::TransformMatrixKHR>() as u64;
                                let address = checked_address(buffer, offset, 1, bytes, bytes, 16)?;
                                buffers.push(buffer.clone());
                                address
                            } else {
                                0
                            };
                            counts.push(n / 3);
                            let triangles =
                                vk::AccelerationStructureGeometryTrianglesDataKHR::default()
                                    .vertex_format(format)
                                    .vertex_data(vk::DeviceOrHostAddressConstKHR {
                                        device_address: vertex_address,
                                    })
                                    .vertex_stride(*stride)
                                    .max_vertex(vertex_count - 1)
                                    .index_type(itype)
                                    .index_data(vk::DeviceOrHostAddressConstKHR {
                                        device_address: index_address,
                                    })
                                    .transform_data(vk::DeviceOrHostAddressConstKHR {
                                        device_address: transform_address,
                                    });
                            geometries.push(
                                vk::AccelerationStructureGeometryKHR::default()
                                    .geometry_type(vk::GeometryTypeKHR::TRIANGLES)
                                    .geometry(vk::AccelerationStructureGeometryDataKHR {
                                        triangles,
                                    })
                                    .flags(if *opaque {
                                        vk::GeometryFlagsKHR::OPAQUE
                                    } else {
                                        vk::GeometryFlagsKHR::empty()
                                    }),
                            );
                        }
                        api::AccelerationGeometry::Aabbs {
                            data,
                            offset,
                            stride,
                            count,
                            opaque,
                        } => {
                            // SAFETY: Core checked this buffer's device identity.
                            let buffer = unsafe { data.native_ref() };
                            let address = checked_address(buffer, *offset, *count, *stride, 24, 8)?;
                            buffers.push(buffer.clone());
                            counts.push(*count);
                            let aabbs = vk::AccelerationStructureGeometryAabbsDataKHR::default()
                                .data(vk::DeviceOrHostAddressConstKHR {
                                    device_address: address,
                                })
                                .stride(*stride);
                            geometries.push(
                                vk::AccelerationStructureGeometryKHR::default()
                                    .geometry_type(vk::GeometryTypeKHR::AABBS)
                                    .geometry(vk::AccelerationStructureGeometryDataKHR { aabbs })
                                    .flags(if *opaque {
                                        vk::GeometryFlagsKHR::OPAQUE
                                    } else {
                                        vk::GeometryFlagsKHR::empty()
                                    }),
                            );
                        }
                    }
                }
            }
        }
        Ok(Self {
            geometries,
            counts,
            buffers,
            prepared,
            top: false,
            flags: build_flags(desc.fast_trace, desc.allow_update),
        })
    }
    pub(super) fn info(&self) -> vk::AccelerationStructureBuildGeometryInfoKHR<'_> {
        vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(if self.top {
                vk::AccelerationStructureTypeKHR::TOP_LEVEL
            } else {
                vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL
            })
            .flags(self.flags)
            .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
            .geometries(&self.geometries)
    }
}

fn build_flags(fast_trace: bool, allow_update: bool) -> vk::BuildAccelerationStructureFlagsKHR {
    let mut flags = if fast_trace {
        vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE
    } else {
        vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_BUILD
    };
    if allow_update {
        flags |= vk::BuildAccelerationStructureFlagsKHR::ALLOW_UPDATE;
    }
    flags
}
