//! Portable resource, view, sampler, and bind-group descriptors.
//!
//! Descriptors state intended native objects and bindings. RenderGraph owns
//! usage planning and hazards; backends own allocation and native layout.
#![allow(missing_docs, dead_code, unused_variables, unused_imports)]
use super::*;
use std::{
    future::Future,
    marker::PhantomData,
    ops::Range,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

// Resource creation Usage is immutable; Uses below is per-operation state.
/// Immutable buffer creation uses. Combine flags with `|` or `union`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BufferUsage(pub u64);
impl BufferUsage {
    pub const COPY_SRC: Self = Self(1 << 0);
    pub const COPY_DST: Self = Self(1 << 1);
    pub const VERTEX: Self = Self(1 << 2);
    pub const INDEX: Self = Self(1 << 3);
    pub const UNIFORM: Self = Self(1 << 4);
    pub const STORAGE: Self = Self(1 << 5);
    pub const INDIRECT: Self = Self(1 << 6);
    pub const MAP_READ: Self = Self(1 << 7);
    pub const MAP_WRITE: Self = Self(1 << 8);
    pub const QUERY_RESOLVE: Self = Self(1 << 9);
    pub const ACCEL_BUILD_INPUT: Self = Self(1 << 10);
    pub const ACCEL_SCRATCH: Self = Self(1 << 11);
    pub const SHADER_TABLE: Self = Self(1 << 12);
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }
}
/// Immutable texture creation uses. Combine flags with `|` or `union`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TextureUsage(pub u64);
impl TextureUsage {
    pub const COPY_SRC: Self = Self(1 << 0);
    pub const COPY_DST: Self = Self(1 << 1);
    pub const TEXTURE_BINDING: Self = Self(1 << 2);
    pub const STORAGE_BINDING: Self = Self(1 << 3);
    pub const RENDER_ATTACHMENT: Self = Self(1 << 4);
    /// Attachment-only image whose contents are discarded at the end of each pass.
    pub const TRANSIENT_ATTACHMENT: Self = Self(1 << 5);
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }
}

macro_rules! resource_flag_ops {
    ($t:ty) => {
        impl std::ops::BitOr for $t {
            type Output = Self;
            fn bitor(self, rhs: Self) -> Self {
                Self(self.0 | rhs.0)
            }
        }
        impl std::ops::BitOrAssign for $t {
            fn bitor_assign(&mut self, rhs: Self) {
                self.0 |= rhs.0;
            }
        }
    };
}
resource_flag_ops!(BufferUsage);
resource_flag_ops!(TextureUsage);

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum TextureFormat {
    R8Unorm,
    R8Snorm,
    R8Uint,
    R8Sint,
    Rg8Unorm,
    Rg8Snorm,
    Rg8Uint,
    Rg8Sint,
    Rgba8Unorm,
    Rgba8UnormSrgb,
    Rgba8Snorm,
    Rgba8Uint,
    Rgba8Sint,
    Bgra8Unorm,
    Bgra8UnormSrgb,
    R16Unorm,
    R16Snorm,
    R16Uint,
    R16Sint,
    R16Float,
    Rg16Unorm,
    Rg16Snorm,
    Rg16Uint,
    Rg16Sint,
    Rg16Float,
    Rgba16Unorm,
    Rgba16Snorm,
    Rgba16Uint,
    Rgba16Sint,
    Rgba16Float,
    R32Uint,
    R32Sint,
    R32Float,
    Rg32Uint,
    Rg32Sint,
    Rg32Float,
    Rgba32Uint,
    Rgba32Sint,
    Rgba32Float,
    Rgb10a2Unorm,
    Rgb10a2Uint,
    Rg11b10Ufloat,
    Rgb9e5Ufloat,
    Depth16Unorm,
    Depth24Plus,
    Depth24PlusStencil8,
    Depth32Float,
    Depth32FloatStencil8,
    Stencil8,
    Bc1RgbaUnorm,
    Bc1RgbaUnormSrgb,
    Bc2RgbaUnorm,
    Bc2RgbaUnormSrgb,
    Bc3RgbaUnorm,
    Bc3RgbaUnormSrgb,
    Bc4RUnorm,
    Bc4RSnorm,
    Bc5RgUnorm,
    Bc5RgSnorm,
    Bc6hRgbUfloat,
    Bc6hRgbFloat,
    Bc7RgbaUnorm,
    Bc7RgbaUnormSrgb,
    Etc2Rgb8Unorm,
    Etc2Rgb8UnormSrgb,
    Etc2Rgba8Unorm,
    Etc2Rgba8UnormSrgb,
    Etc2Rgb8A1Unorm,
    Etc2Rgb8A1UnormSrgb,
    EacR11Unorm,
    EacR11Snorm,
    EacRg11Unorm,
    EacRg11Snorm,
    Astc {
        block: [u8; 2],
        srgb: bool,
        hdr: bool,
    },
    R64Uint,
    Rg64Uint,
    /// Two-plane 8-bit 4:2:0 texture. Plane 0 is Y and plane 1 is interleaved UV.
    Nv12,
    /// Two-plane 10-bit 4:2:0 texture in 16-bit storage words, with Y then UV.
    P010,
}

impl TextureFormat {
    /// Returns the required sampled view format for one Y or UV plane.
    pub fn planar_view_format(self, aspect: TextureAspects) -> Option<Self> {
        match (self, aspect) {
            (Self::Nv12, TextureAspects::PLANE_0) => Some(Self::R8Unorm),
            (Self::Nv12, TextureAspects::PLANE_1) => Some(Self::Rg8Unorm),
            (Self::P010, TextureAspects::PLANE_0) => Some(Self::R16Unorm),
            (Self::P010, TextureAspects::PLANE_1) => Some(Self::Rg16Unorm),
            _ => None,
        }
    }
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TextureDimension {
    D1,
    D2,
    D3,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TextureViewDimension {
    D1,
    D2,
    D2Array,
    Cube,
    CubeArray,
    D3,
}
/// Texture aspects; combine aspects with `|` for operations over multiple planes.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TextureAspects(pub u8);
impl TextureAspects {
    pub const COLOR: Self = Self(1);
    pub const DEPTH: Self = Self(2);
    pub const STENCIL: Self = Self(4);
    /// Full-resolution luminance plane of a planar texture.
    pub const PLANE_0: Self = Self(8);
    /// Interleaved chrominance plane at half the width and height.
    pub const PLANE_1: Self = Self(16);
}
resource_flag_ops!(TextureAspects);
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MemoryClass {
    Device,
    Upload,
    Readback,
}

/// Requested allocation route for a host-visible buffer. The buffer descriptor
/// still specifies its upload or readback access contract.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CpuVisibleBufferPlacement {
    /// Uses the backend's ordinary upload or readback allocation.
    Standard,
    /// Uses a GPU upload heap for host writes and GPU reads. This selects an
    /// allocation class and does not guarantee physical residency.
    GpuUpload,
    /// Requests an exact cache policy and pool for upload or readback access.
    Custom {
        cache: CpuVisibleBufferCache,
        pool: CpuVisibleBufferPool,
    },
}

/// CPU page policy required by a custom host-visible allocation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CpuVisibleBufferCache {
    WriteCombined,
    WriteBack,
}

/// Memory pool requested for a custom host-visible allocation. Both choices
/// can refer to the same physical pool on a unified-memory device.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CpuVisibleBufferPool {
    System,
    DeviceLocal,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FilterMode {
    Nearest,
    Linear,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AddressMode {
    ClampToEdge,
    Repeat,
    MirrorRepeat,
    ClampToBorder,
    ClampToZero,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CompareFunction {
    Never,
    Less,
    Equal,
    LessEqual,
    Greater,
    NotEqual,
    GreaterEqual,
    Always,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BorderColor {
    TransparentBlack,
    OpaqueBlack,
    OpaqueWhite,
    ZeroInteger,
}

#[derive(Clone, Debug)]
pub struct BufferDesc {
    pub label: Option<String>,
    pub size: u64,
    pub usage: BufferUsage,
    pub memory: MemoryClass,
}
/// Immutable properties of a buffer. `size` is the usable byte extent,
/// excluding backend allocation padding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BufferProperties {
    pub size: u64,
    pub usage: BufferUsage,
    pub memory: MemoryClass,
}
#[derive(Clone, Debug)]
pub struct TextureDesc {
    pub label: Option<String>,
    pub dimension: TextureDimension,
    /// Width, height, and depth. D1/D2 textures use depth 1; array layers are
    /// described separately so D2 arrays are not mistaken for D3 textures.
    pub extent: [u32; 3],
    pub array_layers: u32,
    pub format: TextureFormat,
    pub mip_levels: u32,
    pub samples: u32,
    pub usage: TextureUsage,
    pub view_formats: Vec<TextureFormat>,
}

pub(crate) fn validate_transient_texture_desc(desc: &TextureDesc) -> Result<()> {
    if desc.usage.contains(TextureUsage::TRANSIENT_ATTACHMENT)
        && (desc.usage.0
            != (TextureUsage::TRANSIENT_ATTACHMENT.0 | TextureUsage::RENDER_ATTACHMENT.0)
            || desc.dimension != TextureDimension::D2
            || desc.mip_levels != 1
            || desc.array_layers != 1
            || !desc.view_formats.is_empty())
    {
        return Err(Error::InvalidState);
    }
    Ok(())
}
#[derive(Clone, Debug)]
pub struct TextureViewDesc {
    pub format: TextureFormat,
    pub dimension: TextureViewDimension,
    pub aspects: TextureAspects,
    pub mips: Range<u32>,
    pub layers: Range<u32>,
}
/// Source for one shader-visible component of a sampled color texture.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TextureComponent {
    Red,
    Green,
    Blue,
    Alpha,
    Zero,
    One,
}

/// The four shader-visible components in red, green, blue, alpha order.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TextureComponentMapping(pub [TextureComponent; 4]);

impl TextureComponentMapping {
    pub const IDENTITY: Self = Self([
        TextureComponent::Red,
        TextureComponent::Green,
        TextureComponent::Blue,
        TextureComponent::Alpha,
    ]);
}

#[derive(Clone, Debug)]
pub struct SamplerDesc {
    pub label: Option<String>,
    pub address: [AddressMode; 3],
    pub mag_filter: FilterMode,
    pub min_filter: FilterMode,
    pub mip_filter: FilterMode,
    pub lod: Range<f32>,
    pub anisotropy: u16,
    pub compare: Option<CompareFunction>,
    pub border: Option<BorderColor>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ShaderStage {
    Vertex,
    TessellationControl,
    TessellationEvaluation,
    Geometry,
    Fragment,
    Compute,
    Task,
    Mesh,
    RayGeneration,
    AnyHit,
    ClosestHit,
    Miss,
    Intersection,
    Callable,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StorageAccess {
    Read,
    Write,
    ReadWrite,
    /// Atomic image access. This is admitted only for explicitly supported
    /// texture format, shader stage, operation and route combinations.
    Atomic,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TextureSampleType {
    Float,
    UnfilterableFloat,
    Sint,
    Uint,
    Depth,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BindingType {
    UniformBuffer {
        /// When true, each bind operation consumes one dynamic offset for this
        /// binding, ordered by ascending binding number within its group.
        dynamic_offset: bool,
        min_size: u64,
    },
    StorageBuffer {
        /// When true, each bind operation consumes one dynamic offset for this
        /// binding, ordered by ascending binding number within its group.
        dynamic_offset: bool,
        min_size: u64,
        access: StorageAccess,
    },
    SampledTexture {
        sample: TextureSampleType,
        dimension: TextureViewDimension,
        multisampled: bool,
    },
    StorageTexture {
        format: TextureFormat,
        dimension: TextureViewDimension,
        access: StorageAccess,
    },
    Sampler {
        filtering: bool,
        comparison: bool,
    },
    AccelerationStructure,
    /// A native sampler-feedback UAV, separate from ordinary storage textures.
    SamplerFeedback {
        mode: SamplerFeedbackMode,
        dimension: TextureViewDimension,
    },
    /// A backend-imported, immutable video-frame snapshot. It is not an
    /// ordinary texture view and is supported only by backends with an
    /// external-video sampling route.
    VideoFrame,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BindingCount {
    One,
    Fixed(u32),
    /// A nonempty array whose length is chosen when the bind group is created.
    /// `max_count` is the nonzero layout capacity, not the shader's array length.
    /// Shaders may access only the supplied elements; backends use this explicit
    /// bound instead of reserving the physical device's largest possible layout.
    RuntimeSized {
        max_count: u32,
    },
}
#[derive(Clone, Debug)]
pub struct BindGroupLayoutEntry {
    pub binding: u32,
    pub visibility: Vec<ShaderStage>,
    pub ty: BindingType,
    pub count: BindingCount,
    pub partially_bound: bool,
    pub nonuniform_indexing: bool,
}
#[derive(Clone, Debug)]
pub struct BindGroupLayoutDesc {
    pub label: Option<String>,
    pub entries: Vec<BindGroupLayoutEntry>,
}
#[derive(Clone)]
pub enum BindingResource<'a, B: Backend> {
    Buffer {
        buffer: &'a Buffer<B>,
        range: Range<u64>,
    },
    /// A storage buffer with an explicit shader view ABI.
    /// The backend validates the range against the native buffer allocation.
    StorageBufferView {
        buffer: &'a Buffer<B>,
        range: Range<u64>,
        view: StorageBufferView,
    },
    TextureView(&'a TextureView<B>),
    SamplerFeedback(SamplerFeedbackBinding<'a, B>),
    /// A backend-imported video frame, usable only with `BindingType::VideoFrame`.
    VideoFrame(&'a VideoFrame<B>),
    Sampler(&'a Sampler<B>),
    Acceleration(&'a AccelerationStructure<B>),
    /// A single descriptor-array dimension. Present elements must be concrete
    /// resources, never another `Array`; holes require a partially bound layout.
    Array(Vec<Option<BindingResource<'a, B>>>),
}
/// Element interpretation used by a storage-buffer shader declaration.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StorageBufferView {
    /// Byte-addressed storage, with four-byte aligned offsets and length.
    Raw,
    /// An array of elements of the given byte stride.
    Structured { stride: u32 },
}
impl StorageBufferView {
    pub(crate) fn accepts_range(self, range: &Range<u64>) -> bool {
        let alignment = match self {
            Self::Raw => 4,
            Self::Structured { stride } if stride != 0 && stride % 4 == 0 => u64::from(stride),
            Self::Structured { .. } => return false,
        };
        range.start < range.end
            && range.start % alignment == 0
            && (range.end - range.start) % alignment == 0
    }
}
pub struct BindGroupEntry<'a, B: Backend> {
    pub binding: u32,
    pub resource: BindingResource<'a, B>,
}
pub struct BindGroupDesc<'a, B: Backend> {
    pub label: Option<&'a str>,
    pub layout: &'a BindGroupLayout<B>,
    pub entries: &'a [BindGroupEntry<'a, B>],
}
#[derive(Clone, Debug)]
/// Byte ranges visible to the listed shader stages. Offsets are absolute in
/// each stage's push-constant block; a nonzero start does not rebase shader
/// addressing. Overlapping ranges in different stages retain independent
/// values when a write selects only one of those stages.
pub struct PushConstantRange {
    pub stages: Vec<ShaderStage>,
    pub range: Range<u32>,
}
pub struct PipelineLayoutDesc<'a, B: Backend> {
    pub label: Option<&'a str>,
    pub groups: &'a [&'a BindGroupLayout<B>],
    pub push_constants: &'a [PushConstantRange],
}

/// Portable layout metadata retained by successful Core creation.
pub struct PipelineLayoutDescription<B: Backend> {
    pub groups: Vec<BindGroupLayout<B>>,
    pub push_constants: Vec<PushConstantRange>,
    /// Explicit native register assignments supplied during creation.
    pub native_binding_registers: Vec<NativeBindingRegister>,
}

/// Maps a portable binding to a native register. The group is the native
/// register space and the binding's type selects the native register class.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NativeBindingRegister {
    pub group: u32,
    pub binding: u32,
    pub register: u32,
}

/// Descriptor count supplied by the caller for a reflected runtime array.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RuntimeBindingCapacity {
    pub group: u32,
    pub binding: u32,
    pub max_count: u32,
}

pub(crate) fn binding_resource_device<B: Backend>(
    v: &BindingResource<'_, B>,
    device: DeviceId,
) -> bool {
    match v {
        BindingResource::Buffer { buffer, .. }
        | BindingResource::StorageBufferView { buffer, .. } => buffer.device == device,
        BindingResource::TextureView(v) => v.device == device,
        BindingResource::SamplerFeedback(value) => value.map.device == device,
        BindingResource::VideoFrame(v) => v.device == device,
        BindingResource::Sampler(v) => v.device == device,
        BindingResource::Acceleration(v) => v.device == device,
        BindingResource::Array(a) => a
            .iter()
            .flatten()
            // Missing array entries are represented explicitly for optional
            // binding slots; provenance applies to entries that actually exist.
            .all(|v| binding_resource_device(v, device)),
    }
}

pub(crate) fn binding_matches<B: Backend>(
    ty: &BindingType,
    resource: &BindingResource<'_, B>,
) -> bool {
    match resource {
        BindingResource::Array(values) => values
            .iter()
            .flatten()
            // Native descriptor arrays have one dimension. Reject nesting even
            // when the inner array is empty or contains only optional holes.
            .all(|value| !matches!(value, BindingResource::Array(_)) && binding_matches(ty, value)),
        BindingResource::Buffer { .. } => matches!(
            ty,
            BindingType::UniformBuffer { .. } | BindingType::StorageBuffer { .. }
        ),
        BindingResource::StorageBufferView { range, view, .. } => {
            let BindingType::StorageBuffer { min_size, .. } = ty else {
                return false;
            };
            view.accepts_range(range) && range.end - range.start >= *min_size
        }
        BindingResource::TextureView(_) => matches!(
            ty,
            BindingType::SampledTexture { .. } | BindingType::StorageTexture { .. }
        ),
        BindingResource::VideoFrame(_) => matches!(ty, BindingType::VideoFrame),
        BindingResource::SamplerFeedback(value) => {
            matches!(ty, BindingType::SamplerFeedback { mode, dimension }
            if *mode == value.map.descriptor().mode && *dimension == value.map.binding_dimension())
        }
        BindingResource::Sampler(_) => matches!(ty, BindingType::Sampler { .. }),
        BindingResource::Acceleration(_) => matches!(ty, BindingType::AccelerationStructure),
    }
}

pub enum Support<T> {
    Supported(T),
    Unsupported(&'static str),
}
pub struct BufferSupport {
    pub alignment: u64,
    pub max_size: u64,
}
pub struct TextureSupport {
    pub max_extent: [u32; 3],
    pub max_array_layers: u32,
    pub max_mips: u32,
    pub sample_counts: Vec<u32>,
    pub compatible_view_formats: Vec<TextureFormat>,
    pub filterable: bool,
    pub blendable: bool,
    /// Storage views may be created. Qualify a specific shader access through
    /// the binding layout support query.
    pub storage: bool,
}
