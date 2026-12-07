# Vulkan Backend Design

`crates/vulkan` is the deferred, explicit API implementation of Fluxel RHI.
It converts a caller-owned, already ordered Core plan into Vulkan command
buffers, submits the resulting native work, and reports completion facts. It
does not build a render graph, derive barriers, schedule application work, or
decide when a renderer may retire a resource.

The shared contract is designed first for RenderGraph and rendering-pipeline
implementations. This backend keeps execution thin and low-cost by preserving
native Vulkan capabilities and exposing their execution facts to graph
planning; application-level developer convenience is secondary.

The crate supports the native Vulkan surface routes available on the target
platform: Win32 on Windows, Android NDK on Android, and Xlib, XCB, or Wayland
when the matching Unix instance extension is available. A caller owns the
window and display handles for the lifetime of a surface and its image leases.

## Shape of the backend

The public entry points are intentionally small: `VulkanInstance` owns loader
and instance creation; `Vulkan` selects this backend for Core; the typed Core
objects expose a `VulkanDevice`, resources, encoders, surfaces, and completion
receipts. Native Vulkan types stay inside this crate.

```text
Renderer / host adapter
        │  Core typed API and ordered SubmitPlan
        ▼
Core validation and backend SPI
        │
        ▼
Vulkan backend
  instance ── adapter/device selection ── capability facts
  resource ── memory / views / mapping / upload-readback pools
  pipeline ── shaders / layouts / descriptors / raster or compute state
  encoder  ── command-pool lease / primary or secondary command buffers
  submit   ── queue and plan gates / fences / timeline semaphores
  surface  ── WSI swapchain / image lease / acquire-present lifecycle
        │
        ▼
Vulkan loader, logical device, queues, and WSI
```

`backend/mod.rs` is only the owner and composition boundary. Its sibling
modules own narrow native concerns: `resource` and `memory` own allocation,
`pipeline` and `shader` build executable state, `encoder` records commands,
`submit` retains issued work and observes fences, `surface` owns WSI, and
`sparse`, `ray`, `mesh`, `external`, and `interop` isolate optional Vulkan
families. This keeps the public RHI model independent of Vulkan handles while
making native destruction order explicit.

## Instance, adapter, and device creation

`VulkanInstance::new` loads the process Vulkan loader, creates a private Vulkan
1.3 instance, and enables only available instance extensions. The instance
retains its loader dispatch table and outlives every logical device. Adapter
enumeration and opening use the Core instance API; device creation chooses a
graphics queue and, when available and requested, a compatible compute queue.

The pre-device surface probe borrows a window and display pair, creates a
temporary native surface, and checks the selected physical device's swapchain
extension and the graphics queue family used by device opening. The query
destroys that surface before returning. Device-bound creation still checks
presentation support for the live target and its actual graphics family.

The device records the features, extensions, limits, queue families, timestamp
support, shader capabilities, and entry-point availability that it actually
enabled. Capability reporting and shader admission read those recorded facts,
never mere physical-device potential. Descriptor indexing, timeline semaphores,
dynamic rendering, multiview, subgroup size control, ray tracing, mesh shading,
sparse binding, external handles, and shader numeric features each require an
enabled route.

## Resource and memory ownership

Resources are native, reference-counted objects that retain `DeviceState`.
Their destructors run while that device is still alive and destroy child Vulkan
objects before backing allocation. Texture views retain their texture, and
recorded work retains every buffer, texture, view, pipeline, descriptor group,
query, upload slice, readback slice, and surface attachment it references
until completion has a known disposition.

Allocation is split by purpose rather than using one hidden heap policy:

- regular buffers and images select compatible native memory and retain their
  own allocation;
- default resource pools provide reusable allocations for qualifying resources;
- explicit heaps and placed resources follow their own ownership route;
- upload and readback pools own staging slices and their alignment rules;
- sparse resources preserve sparse binding metadata and use separate binding
  submission; and
- ray resources, device addresses, and external imports use the requirements
  of their native feature families.

Core supplies resource state and synchronization intent. The resource module
does not guess state from usage flags or maintain a second hazard graph;
`transition` lowers the caller's specified layouts, access masks, and queue
ownership transfers. A queue wait establishes ordering, while a barrier is
still needed where the caller requires memory visibility.

## Recording and submission flow

One Core encoder owns a leased transient command pool and a primary Vulkan
command buffer. Calls lower directly into that buffer; `VulkanEncoder` does
not hold an interpreted CPU command stream for later replay. Raster work uses
dynamic rendering, compute and copy commands use the same encoder, and
secondary work has a separate native recording/execution path with compatible
rendering inheritance checked before execution.

The normal lifecycle is:

1. Core validates device, lane, and plan preconditions, then creates a typed
   Vulkan encoder for the selected graphics or compute lane.
2. The encoder validates Vulkan-specific capability, format, binding, and
   current-pass conditions while recording commands. It retains the native
   objects needed by those commands.
3. Finishing an encoder ends its primary command buffer. Explicit external
   semaphore boundaries close one native segment and begin another; they do
   not create a CPU replay stream.
4. Submission keeps one Core plan contiguous with `submit_gate`; each Vulkan
   queue operation is serialized by the narrower `queue_gate` required for
   externally synchronized Vulkan queues.
5. Ordinary work takes the single-queue path. Work containing a compute lane,
   explicit cross-queue dependency, or sparse bind takes the multi-queue path.
   Timeline semaphore values carry Core cross-queue dependencies when enabled.
6. Fence-owned completion retains command pools, resources, semaphores, and
   native dependencies until success, device loss, or an indeterminate result.
   Dropping an observer stops observation; it cannot revoke issued work.

The gates are not a renderer scheduler: they preserve native submission safety
and the caller's established order without reordering graph work or inventing
dependencies.

## Surfaces and presentation

`VulkanSurface` owns the `VkSurfaceKHR`, swapchain loader, current swapchain,
image views, and replacement history. A surface image is an exclusive
`VulkanSurfaceImage` lease, not a portable texture view. The lease may become
a raster attachment through the Core surface vocabulary and can be presented
only through its matching surface lifecycle.

Acquire is asynchronous from the caller's perspective: a worker owns bounded
CPU waits while `Future::poll` only registers a waker. Reconfiguration replaces
the swapchain under the surface lock, increments the generation, and retains
old swapchains plus their wait semaphores until acquire evidence proves they
are no longer in use. An unhanded dropped lease marks the chain abandoned;
the backend does not pretend that it safely released an image. These rules
reject stale images after resize or replacement and keep present semaphores
from being reused prematurely.

Creating a replacement can retire the old swapchain even when later native
creation, image enumeration, or view creation fails. Once retirement has
occurred, Vulkan advances the generation and marks the surface abandoned before
returning that error. The previous Core configuration facts are therefore not
usable after such an error; acquisition reports `SurfaceOutdated` until a
successful replacement configuration is published.

## Pipelines, descriptors, and shaders

Pipeline construction is divided into fixed/raster/compute state, layouts,
descriptor-pool allocation, binding variants, specialization, vertex formats,
and optional pipeline-cache persistence. Bind groups lower to Vulkan descriptor
sets; runtime descriptor arrays and variable descriptor counts are admitted
only when the selected device enabled the corresponding indexing route.

The maintained source contract is WGSL, translated through the selected GLSL
or SPIR-V route as appropriate for the operation. Direct SPIR-V is separately
validated and admitted. Shader checks inspect the declared stage, storage
class, operation, extension/capability requirements, and logical-device facts
recorded at creation. Advanced atomics, subgroup controls, barycentrics, early
depth, cooperative matrices, mesh/ray stages, and numeric storage types do not
become available merely because a SPIR-V artifact parses.

Raster lowering uses dynamic rendering and reconciles Vulkan viewport and
front-face conventions with the shared framebuffer contract. It owns render
attachment, resolve, multiview, depth/stencil read-only, and pipeline-signature
checks. This adaptation stays at the backend boundary so examples and renderer
workloads use one cross-backend coordinate contract.
Inline raster passes and inherited secondary work use separate native front
and back stencil-reference commands. Each reference uses its low eight bits.
Secondary work can also set a shared stencil reference and blend constants
for its subsequent draws.
Secondary work records dynamic depth bias for a pipeline that declares it.
Each bind restores the pipeline's initial bias, and nonzero clamp still
requires the corresponding Vulkan device feature.
Raster and mesh pipelines accept independent stencil compare and write masks
for each face. Read-only stencil admission checks whether a face has both a
nonzero write mask and an operation that can modify the attachment.

A 3D color-attachment slice is an attachment-only Vulkan 2D view of one
specified depth slice in one mip. The selected view format must be declared
and support color attachment use. The view retains the image, and explicit
image transitions still address the whole mip.

## Capability model and limits

Core device limits expose the selected Vulkan adapter's image dimensions,
vertex input stride, compute invocation and shared-memory budgets, and uniform
binding range. Image format support and exact pipeline admission still apply.

Dynamic buffer descriptor limits count all declared array elements across
the pipeline layout. Ordinary and dynamic buffers share the per-stage limit
for their descriptor class. Acceleration builds publish the geometry count,
the BLAS-wide primitive count, and the TLAS instance count when enabled.

Mesh devices publish separate task and mesh dispatch axes, workgroup totals,
and shader declaration limits. Direct dispatch selects the native bounds of
the outermost stage in the bound pipeline. Pipeline admission checks literal
SPIR-V workgroup sizes and mesh output counts. Vulkan validates specialized
workgroup sizes and native payload and output layout constraints during
pipeline creation.

The public route includes graphics and compute, multiple render targets,
indirect drawing and dispatch, queries, secondary recording, clears/resolves,
pipeline caches, mapping, placed memory, and native interop. Descriptor
indexing, subgroup operations and size control, native 8/16-bit shader/storage
types, multiview, ray/mesh, sparse textures, graphics/compute queues,
GPU-count multi-draw, and external resources depend on enabled features,
extensions, formats, limits, and queue support.

The `shader-f16`, `shader-i16`, `shader-f64`, and `shader-int64` capabilities
and device requirements reflect enabled Vulkan arithmetic features. Direct
SPIR-V admits those requirements and independently validates the binary's
arithmetic and storage capabilities. Standard WGSL `enable f16;` uses native
half arithmetic with the explicit shader requirement. Lowering targets
SPIR-V 1.3 for this profile and retains 16-bit storage declarations only for
interfaces used by the selected entry. Each such interface requires its
corresponding Vulkan feature. Concrete 16-bit integers and 64-bit numerics
use the direct SPIR-V route.

Standard WGSL immediate data uses `var<immediate>` and the `immediate_address_space`
shader requirement. Its store type is limited to 64 bytes and supports host-shareable
scalars, vectors, matrices, and array-free structures. Each entry uses at most one
immediate variable. The pipeline layout must cover its accessible words for that
entry's stage. Existing explicit push-constant writes use the same logical offsets.
The backend places the native range on a suitably aligned base in a pipeline layout
variant when stage separation requires it. A half-precision immediate requires the
`shader-f16` requirement and Vulkan's `storagePushConstant16` feature for the
selected entry. The compatibility push-constant source profile is selected separately.

Compute-pass timestamps are available on compute-capable lanes with a reported
timestamp clock. The encoder records a native slot reset and timestamp between
commands, outside a Vulkan render pass. Raster descriptor timestamps reset
their slots before native rendering begins.

On compute-capable lanes, a native in-place acceleration update can follow a
compatible build that allowed updates. Vulkan accepts CPU-supplied TLAS
instances and BLAS inputs made of non-indexed triangles, triangles from an
immutable index snapshot, or AABBs. The backend
checks the build flags and ordered geometry shape against the last accepted
build, including earlier builds in the same submission. The caller keeps the
active primitive set stable and supplies GPU execution and visibility
dependencies. An uncertain native handoff clears update eligibility for the
affected structures until a new build is accepted.

Index snapshots copy the exact selected byte range into a private GPU buffer.
The caller transitions the source to copy-read and orders the copy before the
first build. The private buffer uses concurrent sharing when graphics and
compute belong to distinct queue families. Cross-queue dependencies remain
explicit. Submission checks that the initializing copy was accepted or occurs
earlier in the packet. An uncertain handoff of the initializing segment
leaves the snapshot unusable. An indexed update must use the snapshot identity
from the accepted initial build. Mutable index buffers remain valid for ordinary
builds.

The triangle geometry transform uses the standard row-major 3×4 affine
matrix directly from the caller's acceleration build input buffer. Build
and size queries check the 48-byte range and the 16-byte address alignment.
The caller supplies an invertible linear part and orders access to the
buffer. An update may change the matrix contents or input address while
preserving whether the initial geometry used a transform.

Compaction-enabled Vulkan sizing and build recording use
`VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR`. Each measured
build or refit owns a private compacted-size query. The ticket exposes its
64-bit result only after a covering native marker completes. The backend
revalidates the accepted source revision before submission of a compact copy.
The exact-size copy is available for TLAS and retains its referenced BLAS
owners. The caller explicitly orders source reads and makes the copied TLAS
visible to its next use. See [the open compaction items](../../TODO.md#vulkan-acceleration-size-outputs-and-blas-compaction).

Explicit acceleration clones record one native copy into a separate
caller-owned allocation of the same kind and at least the source capacity.
The source must have an accepted build or copy, including one ordered
earlier in the packet. The clone inherits the refit shape and, for TLAS,
retains the same referenced BLAS owners. Refit also requires the flags
of the cloned build to match the destination's build configuration.
The caller supplies write visibility and all queue dependencies.

Devices with distinct graphics and compute families can transfer exclusive
acceleration storage with `ResourceTransition::AccelerationOwnership`.
Both halves address the same entire backing buffer. A release applies its
source access scope on the producing family. An acquire applies its
destination scope on the receiving family after the caller's explicit
queue dependency. For traversal the caller transfers the TLAS and each BLAS
the receiving family may access. Same-family operations use the ordinary
acceleration transition and any required queue waits.

GPU TLAS packing is a single explicit compute dispatch over Core's 64-byte
logical records. The caller orders the record producer and places the source
range in compute shader-read access. The private output is a native instance
array, with each typed BLAS address uploaded as two 32-bit words. It can feed a
later build or compatible refit. The backend supplies visibility for the
private dispatch output on the same queue. The caller provides any
cross-queue wait and transfers caller-owned acceleration structures where
required.

The native build retains all selectable BLAS entries. Submission requires the
pack and every BLAS build to have been accepted or ordered before the TLAS
build. Invalid records use an identity transform and zero traversal mask.
A scaled determinant check excludes degenerate Vulkan instance transforms.
A nonempty table supplies a valid fallback address to preserve native
instance activity for refit. An empty table produces null references.
Vulkan refits preserve instance count and native activity, including when
switching between CPU instances and a nonempty GPU table.

Vulkan exposes the native maximum ray recursion depth and dispatch
invocation count on devices with a usable ray pipeline. The support query
checks declared entries, specialization types and shader groups before
native pipeline creation. Linked SPIR-V and layout checks also apply at
creation. A ray-generation-only pipeline can use recursion depth zero.
Vulkan shaders consume caller-written inline data through native
shader-record storage.

Trace support and recording share shader table and dispatch admission.
Each axis is checked against the native workgroup count times size, and a
nonempty grid must fit the native invocation limit. An empty grid still
requires an admitted shader table and valid axis bounds. Recording also
requires the selected pipeline on a compute-capable lane outside a pass.
Optional miss, hit, and callable sections can use a native zero stride.
Every selected index then addresses the same record. Each supplied section
must cover at least one shader-group identifier at a table-aligned address.
The caller supplies any inline bytes accessed by its shaders. Ray generation
requires one nonempty record with matching size and stride.

The Core BC, ETC2/EAC, and ASTC format families have device-checked public
routes. GPU validation remains format- and device-dependent; the current
Vulkan GPU fixture covers BC1 block copies. ETC2/EAC and ASTC require a
supporting device for GPU validation. Runtime descriptor-array capacity is a
caller-selected operational bound; it is not a claim that every descriptor
array size accepted by a driver is portable.

Explicit texture view usage narrows the inherited image usage with
`VkImageViewUsageCreateInfo`. Query and creation both verify the selected
format's features and the view shape. This allows separate sRGB sampled and
linear storage views of a compatible mutable image.
Sampled color views can also remap channels and supply constant zero or one
through the native component mapping. A mapped view is scoped to sampling.
Shaders must pair nonidentity mappings with samplers that use a border other
than opaque black, or that never use a border. The backend does not enable
`VK_EXT_border_color_swizzle`. See the [Vulkan sampling requirements](https://docs.vulkan.org/spec/latest/chapters/textures.html).

The GPU-count raster draw profile exposes the device's `maxDrawIndirectCount`
as a bound on the value in the caller's count buffer. The recorded command
also applies the explicit per-call maximum, which determines the required
argument buffer extent. A nonzero accepted plan emits one native command for
either index mode, without preprocessing or a pass split.

Two Vulkan routes remain open: fixed acceleration-structure descriptor arrays
and the enhanced mesh batch/count fixture. Their status, evidence, and
reopening conditions are in [`TODO.md`](../../TODO.md). The supported
cooperative-matrix path is deliberately narrow: only selected row-major
layout, stride, pointer provenance, and tuple combinations are admitted; other
layouts and tuples are not implied.

## Deliberate boundaries

The backend does not infer resource state from creation flags, choose aliases,
fabricate resident-memory statistics, replay commands on the CPU, or enable
features omitted during device creation. Vulkan queue and synchronization
mechanics execute the caller's plan; RenderGraph and Renderer remain
responsible for resource-use planning, hazards, ordering, frame policy, and
retirement decisions.
