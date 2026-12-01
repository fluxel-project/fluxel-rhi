//! Immutable input shapes for native in-place acceleration updates.

use super::super::Vulkan;
use fluxel_rhi_core::api;

#[derive(Eq, PartialEq)]
pub(super) struct RefitSignature {
    fast_trace: bool,
    shape: Shape,
}

#[derive(Eq, PartialEq)]
enum Shape {
    Tlas(usize),
    Blas(Vec<Geometry>),
}

#[derive(Eq, PartialEq)]
enum Geometry {
    Triangles {
        vertices: u32,
        format: api::VertexFormat,
        stride: u64,
        opaque: bool,
    },
    Aabbs {
        count: u32,
        stride: u64,
        opaque: bool,
    },
}

impl RefitSignature {
    pub(super) fn from_desc(desc: &api::AccelerationDesc<Vulkan>) -> Option<Self> {
        if !desc.allow_update {
            return None;
        }
        let shape = match &desc.input {
            api::AccelerationInput::Tlas(instances) => Shape::Tlas(instances.len()),
            api::AccelerationInput::Blas(geometries) => Shape::Blas(
                geometries
                    .iter()
                    .map(Geometry::from_geometry)
                    .collect::<Option<_>>()?,
            ),
            api::AccelerationInput::PackedTlas(_) => return None,
        };
        Some(Self {
            fast_trace: desc.fast_trace,
            shape,
        })
    }
}

impl Geometry {
    fn from_geometry(geometry: &api::AccelerationGeometry<Vulkan>) -> Option<Self> {
        match geometry {
            api::AccelerationGeometry::Triangles {
                vertex_count,
                vertex_format,
                stride,
                opaque,
                indices: None,
                ..
            } => Some(Self::Triangles {
                vertices: *vertex_count,
                format: *vertex_format,
                stride: *stride,
                opaque: *opaque,
            }),
            api::AccelerationGeometry::Aabbs {
                count,
                stride,
                opaque,
                ..
            } => Some(Self::Aabbs {
                count: *count,
                stride: *stride,
                opaque: *opaque,
            }),
            // Vulkan requires unchanged index values. The ordinary indexed
            // input is mutable and this backend has no index snapshot route.
            _ => None,
        }
    }
}
