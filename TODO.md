# Open Design TODOs

This is the authoritative list of unfinished RHI work selected for follow-up.
An item stays open until its stated evidence and acceptance conditions are met.
Unselected capabilities below are not an automatic implementation backlog.

## Active items

### Windows Core test baseline

The Windows Core baseline passes all 133 tests. The array fixture now uses
a ray-capable mock to exercise the dedicated array gate. The raster and mesh
fixtures declare their color attachment limit. Rerun the complete Core suite
on the final candidate.

### DX12 render-pass color resolve

Verify that a partial render area resolves into the same rectangle and
preserves destination pixels outside it. Cover nonzero origins, a full
render area, sparse multiview layers, and matching typed views on typed
and typeless allocations. Reject mismatched view formats and integer
color average resolves. Reopen integer resolve when an explicit integer
resolve mode has defined cross-backend semantics.

### DX12 device limit verification

**Status:** Raster and mesh pipelines and raster pass recording use the
published color attachment slot limit. Empty slots consume indices.
The DX12 backend uses the D3D12 render target and view instance ceilings
at native recording and creation boundaries.

**Acceptance:** Check an exactly full sparse color target list and an
over-limit list in raster and mesh creation and pass recording. For
multiview, check masks that reach the highest supported view and masks
with a bit above it. Include the prepared raster path used by queries.

**Compute dispatch:** Core checks each direct dispatch count against the
published axis limit before recording. Verify exact-limit and one-past-limit
counts and confirm that a valid dispatch can follow the rejected call.
Check a zero in each axis, including a zero paired with an out-of-range
axis. A qualified zero-grid call leaves output untouched and a later
nonempty call can still execute in the same pass.
Verify that same-root compute pipeline switches preserve bound raw buffer
groups and immediates. A different root signature invalidates those
bindings. Check direct and indirect dispatch after a compatible switch.
Verify repeated and concurrent indirect recording with the ordinary and
`num_workgroups` command signatures. Read back the WGSL workgroup count
and verify the original indirect argument buffer can be used again.

**Explicit bind-group clearing.** The current compute command takes a
concrete group. There is no portable null-group operation with defined
shader access semantics. Reopen when a caller needs an explicit clearing
operation and the affected slots, null descriptors, and validation
behavior can be specified.
GPU-produced indirect arguments must obey the same native bounds.

**Push constant range:** Match layout support and creation at the published
byte ceiling and one DWORD beyond it. Include a short range starting near
the ceiling and a legal byte span that exceeds the combined DX12 root
signature budget once the descriptor tables and root CBVs are counted.

**Vertex input:** Check slot and input-element limits independently of the
compiled vertex signature. Microsoft Learn's input-element reference lists
slots 0 through 15 while the SDK defines 32 IA vertex input slots. Verify
slot 15, slot 16, slot 31 and the first rejected slot on a real DX12 device.
Use an explicit Core offset equal to `D3D12_APPEND_ALIGNED_ELEMENT` as a
negative case. It must be rejected before PSO creation.
Verify duplicate shader input locations are rejected across two buffer slots
and within one slot. Check native signature linkage for the selected artifact
and cover zero-stride constant input independently of ordinary vertex stride.

**Storage buffer views:** The exact-range support query, initial binding
and dynamic rebinding share the DX12 descriptor admission path. Verify
raw offsets at 4 and 16 bytes, a four-byte view length, and structured
view offsets and lengths at stride boundaries. Cover excessive element
counts, writable upload views, foreign buffers, and dynamic ranges that
overflow or extend past the backing buffer.

**Query resolve support:** Match the DX12 support query with recording for
timestamps on direct and compute lanes and for occlusion and statistics on
the direct lane. Check a foreign lane, slot bounds, offset alignment, wrong
usage and the last byte of the destination. Producer ordering and active
query state are verified during command execution.
After an indeterminate handoff, verify that only affected slots lose their
ordering proof and that independent slots in the same heap remain usable.
Check a resolve-only failure separately from a reset or write failure.
For occlusion, reject a different set from the pass's declared set and
reject finishing a raster pass with an open query. Verify the ordinary
begin/end/resolve path with and without an explicit set on the pass.

**Verified texture sample counts and mip ceilings:** `msaa_counts_gpu`
compares requested counts and advertised alternatives with allocation for
eight descriptor shapes. It includes typed and typeless formats, 1D/2D/3D,
2D arrays, storage usage, and a multi-level request. Single-sample
non-power-of-two extents accept the reported mip limit and reject the next
level. Multisampled allocations report and admit one mip and reject two.

**Verified multisample attachment view admission:** `msaa_counts_gpu`
compares base and reinterpreted RGBA8/BGRA8 views in both directions against
native render-target flags and quality levels for each requested sample count.
`msaa_sample_gpu` clears through a 4x sRGB attachment view and reads the
encoded value through the linear view of the same texture.

**Verified native mip flag:** The DX12 native-mip fixture reads the actual
resource format and native `MIP` bit for typed color, typeless reinterpreted
color and typeless sampled depth. All three Radeon 780M allocations advertise
four levels at an extent of eight and create the requested two-level chain.
The fixture also asserts one reported level and rejects a two-level request
when an otherwise eligible allocation lacks the native flag. That branch
still needs a device or format exposing this combination.

**Verified sampled layout dimensions:** `msaa_sample_gpu` checks support and
creation for all six sampled dimensions. Multisampling is admitted for 2D
and 2D arrays only, with GPU readback for both. Single-sample cube and
cube-array layouts are admitted.

**Verified sampled depth cube views:** `depth_srv_admission_gpu` compares the
typed SRV's native cube support with query and creation, rejects combined
depth/stencil sampled cube views, and reads distinct depths from all six
faces of a zero-based cube and both cubes of an array beginning at layer one.

**Verified pipeline attachment support:** `pipeline_attachment_admission_gpu`
compares the standalone query, raster support and creation, and mesh support
and creation. Radeon 780M admits 1x, 2x, 4x and 8x for RGBA8 and RGBA16Float
at color slots zero and two with D24S8. The same paths reject 32x for
RGBA32Float, blending on the integer target in slot two, an oversized sample
mask and alpha-to-coverage with one sample.

**Verified raster pipeline support:** `raster_pipeline_admission_gpu` compares
ordinary support and creation for device provenance, strip restart,
multiview bounds, vertex format and offset admission, shader entry selection,
DXIL specialization and overlapping native register ranges. The creation
path alone rejects a mistyped WGSL override and an incompatible native
vertex/fragment signature. The positive variants create matching PSOs.

**Verified mesh pipeline support:** `mesh_pipeline_admission_gpu` pairs
ordinary support and creation for device provenance, strip restart, stage
selection and overlapping native register ranges. HLSL task and mesh source
reject at shader admission. A source-backed fragment rejects at pipeline
admission. Native creation still checks mesh and fragment DXIL linkage.
`mesh_limits_gpu` pairs support and creation for mesh and task workgroup
declarations including omitted metadata. The topology, attachment and
primitive-index fixtures cover line and triangle output, attachment admission
and refusal of a fragment that requires the rasterizer primitive index.

**Verified compute pipeline support:** `compute_pipeline_admission_gpu`
compares query and creation for device provenance, entry selection, workgroup
declarations, required subgroup sizes, native HLSL/DXIL register overlap and
immutable DXIL specialization and subgroup metadata. Queries leave the
serialized cache unchanged for both valid and mistyped WGSL overrides.
Creation rejects the mistyped override and leaves its cache unchanged.
Creating the valid variant populates the native PSO cache.

**Verified index buffer views:** `index_buffer_view_gpu` checks query,
direct recording, and bundle parity for usage, device identity, element
alignment, and byte range. The same byte range starting at byte two admits
Uint16 and rejects Uint32. Both formats admit an aligned range ending at
the buffer boundary. `secondary_vertex_restore_gpu` reads back direct and
bundle draws from a nonzero boundary-ending view. The shared native-size
validator is tested at each format's greatest aligned 32-bit byte length
and rejects a 4 GiB view without allocating it.

**Verified ray dispatch support:** `ray_shader_table_gpu` compares the DX12
query and recording for shader-table usage, alignment, stride, bounds, a
single raygen record, and grid limits. The query accepts the published
thread ceiling, and recording rejects an oversized or overflowing grid.
An empty grid still requires a valid table and the exact bound pipeline.
Each zero axis preserves the GPU output sentinel, and subsequent callable
and nested traces read back their expected HLSL and DXIL results. The native
retention fixture verifies that rejecting an optional section leaves the
encoder's existing buffer owners intact.

**Verified ray pipeline support:** The DX12 query and state-object creation
agree on general, triangle and procedural groups, foreign inputs, wrong-stage
imports, unsupported shader stages and caches, recursion and attribute limits,
local-record size, and overlapping native registers. Procedural AABB hit and
miss dispatches read back distinct results. Core mock profiles with acceleration
support and no ray pipeline reject both query and creation before SPI. The
creation path rejects a declared HLSL entry absent from the compiled DXIL
library and a DXIL raygen UAV missing from the native root signature.

**Verified pipeline admission after device removal:** `device_removal_gpu`
accepts raster, compute, mesh and ray descriptors on the healthy Radeon 780M.
The same support and creation calls return `DeviceLost` after native removal,
as do attachment and vertex format support.

**Verified descriptor admission after device removal:** The same fixture checks
ordinary buffer and texture creation, texture view support and creation
(implicit, explicit usage, sampled component mapping and 3D slice), samplers,
bind-group layouts and an empty pipeline layout. Bind-group creation uses
existing resources with populated descriptor heaps and returns `DeviceLost`.
DX12 checks device health before reserving or writing descriptor slots.

**Verified counted indirect draw support:** The DX12 usage, stride, checked
offset and device-identity refusals match query and bound recording for
indexed and non-indexed draws. Direct draws read GPU counts from separate
or shared storage at nonzero offsets. A zero maximum has no plan and leaves
the cleared target intact even with a nonzero GPU count. On the legacy WGSL
vertex-offset path, one to three records use a copy batch and larger requests
pack on the GPU, including a two-batch boundary check with pixel readback.
Copy and pack keep upload-backed inputs in the fixed native read state.

### DX12 explicit memory admission

**Verified explicit heap and placement admission:** Native Tier 2 adapters
agree on heap query and creation for all six classes, unknown classes, zero
sizes, and alignment overflow. A mixed heap admits distinct ranges for a
buffer, a sampled texture, and an attachment. Placement honors the requested
extent on either side of an exact resource endpoint despite native rounding.
Texture requirements and placement cover D1, D2, D2 arrays, D3, color and
depth attachments, 4x color alignment, and refusal of transient attachments. Device removal
returns `DeviceLost` for heap queries, creation, requirements, and placement.

**Resource Heap Tier 1 evidence:** The Radeon 780M and Microsoft Basic Render
Driver both report Tier 2. Run `explicit_heap_admission_gpu` on a Tier 1
adapter to verify that the mixed class is rejected, requirements advertise
only the resource-specific class, and those classes still admit allocation.

**Verified reserved texture admission:** Radeon Tiled Resources Tier 4 and
WARP Tier 3 admit standard 2D arrays and 3D textures at the published extent
on each axis and reject one past it. WARP reports one standard mip for its
small RGBA8 and BC1 single-slice probes and rejects the corresponding arrays
as smaller than the tile shape. Reserved texture creation, generic allocation,
and texture-specific allocation report `DeviceLost` after native removal.

**Reserved texture adapter evidence:** Run `sparse_texture_admission_gpu` on
Tier 1 or Tier 2 to check the native 3D refusal. Run it on a sub-Tier-4 adapter
whose one-mip single-slice probe has zero standard tile shape to verify the
specific packed-array refusal. WARP Tier 3 exercises the nonzero-shape
refusal. Keep a full-tail write/readback for any target that exposes the
entirely packed zero-shape metadata.

**Verified packed-tail mappings:** The Radeon reports empty standard grids,
nonzero native tile shapes, and mip-zero packed tails in the BC1 and 3D
storage fixtures. The full BC1 tail maps and round-trips every mip. Two
separately mapped slices of a Tier 4 array preserve distinct contents.
Unmapping and remapping slice zero preserves slice one's readback. The
caller provides explicit texture state transitions around the remap.

**Rejected for DX12 reserved textures:** `Depth24PlusStencil8`,
`Depth32FloatStencil8`, and `Stencil8`. The [D3D12 DXGI format tables](https://learn.microsoft.com/en-us/windows/win32/direct3ddxgi/hardware-support-for-direct3d-12-1-formats)
list no tiled resource support for the R24G8 and R32G8X24 depth/stencil
families. Texture creation rejects these sparse descriptors before native
format probes. Revisit if a native capability explicitly supports those
families and specifies how to address their depth and stencil tile mappings.
In Stage 8, check the rejection with attachment and sampled usages.

### DX12 explicit heap residency

**Verified synchronous residency:** A placed buffer uses the initial default
heap reference, survives a balanced additional make/evict pair, and reads
back the same bytes on Direct and Compute after final eviction and restoration.
The fixture waits for every use and checks foreign heaps and CPU-visible heap
support. Device removal rejects support, make-resident, and eviction calls.
Both sparse heap classes preserve mapped contents across eviction/restoration
without rebinding. Direct mapping is followed by ordered Compute consumption
for the non-attachment case.

**Tier 0 sparse residency evidence:** `sparse_texture_admission_gpu` compares
the reported sparse residency bit with the native tier. The available
adapters expose Tiled Resources Tier 3 and 4. Run on Tier 0 to verify the
negative gate on a matching target.

**Deferred compute-lane sparse mapping:** DX12 preflight rejects it before
handoff. Native mapping and sparse retention currently depend on the direct
queue and its completion. Reopen when a consumer needs compute-lane mapping
and can verify the selected native queue, mapping completion and per-lane
partial-submission retention. Compute consumption of a completed direct-lane
mapping is covered separately.

**Verified asynchronous residency:** Both budget modes restore placed-buffer
and sparse contents before host-gated readback. Concurrent residency enqueues
complete while independent Direct and Compute checkpoints remain pending.
Each native enqueue uses a distinct private fence. Event, wait, and fence
registration failure after native acceptance preserves the receipt's completion
facts. A controlled pending fence verifies pageable quarantine and recovery,
including dropped waits and receipts. Native device removal fails an accepted
point and rejects a fresh enqueue.

**Verified explicit residency queue waits:** Direct and Compute read placed
buffers using the same native residency point before any host wait. The
Direct wait also precedes sparse mapping and texture readback under both
budget policies. A controlled pending native fence verifies prefix and suffix
readback on both queue types and retention through partial acceptance. Dropping
unsubmitted work or the unaccepted tail releases its wait fence independently.
Core tests verify refusal of foreign points and a disabled queue-wait
capability before backend handoff. Native refusal on an adapter without
`ID3D12Device3` remains open until one is available.

**Verified committed resource residency:** Locally committed buffers and
textures preserve exact contents after synchronous restoration and under both
asynchronous budget policies. Public queue waits restore contents without a
host residency wait. Accepted enqueues remain observable after the resource
and receipt are dropped. A controlled pending fence verifies that quarantine
keeps the native pageable alive through completion. Explicit creation bypasses
pool allocation for the same buffer and texture descriptors ordinarily served
by the pool. Admission rejects CPU-visible buffer classes and transient
textures, plus pool-backed, placed, reserved, shared and imported resources.

**Verified explicit upload and readback heap residency:** Distinct placed
buffers can map disjoint physical ranges concurrently. Aliasing ranges reject,
and a single remaining lease blocks every residency change while the support
query still reports heap eligibility. After final eviction, maps reject until
restoration. Upload bytes and GPU-produced readback bytes are preserved after
synchronous restoration and real page-ins under both budget policies.
Controlled pending fences verify mapping exclusion after cancelling a pending
`map_buffer_after` and releasing the receipt. Injected transition failures
preserve the original reference count. Native device removal fails accepted
residency points and rejects direct and completion-gated mapping and new
residency requests for both heap classes.

**Deferred CPU-visible committed resources.** GPU upload, custom and ordinary
committed upload or readback buffers use per-buffer map state independent of
the residency path. Revisit when their map leases and residency operations
share one allocation-local exclusion contract. Keep this path separate from
the explicit upload and readback heap capability.

### DX12 texture format admission

**Float sampling evidence:** `float_texture_filter_gpu` compares
`texture_support().filterable` with sampled bind-group creation for
R32Float, Rg32Float, and Rgba32Float. All three admit linear sampling on
Radeon 780M. WGSL readback checks raw loads and two interpolated values per
format. Its 4× float, integer, and depth cases report no filterability,
admit the typed multisampled load slot, and reject a single-sample view in it.
A unit test checks the native load and filter support bits independently.
Run the existing bind-group refusal and load case on an adapter that exposes
one of these single-sample formats with shader load but without linear filtering.

**Storage binding evidence:** `storage_texture_admission_gpu` compares
native dimension and typed-UAV load/store bits,
`storage_texture_binding_support`, layout creation, and bind-group creation
across D1, D2, D2Array, and D3. The D1 and D3 matrix also checks texture
allocation and explicit storage-view query and creation. HLSL and WGSL
read, write, and read-modify-write selected R32Uint texels in D1 and D3.
The hardware matrix includes BGRA8, rejects cube storage views, and checks
that RGBA8 and BGRA8 allocations admit linear storage and sRGB sampled views.
An HLSL BGRA8 UAV store reads back the expected physical BGRA byte order.
R32Uint atomic layouts require compute-only visibility. Shader route checks
distinguish WGSL add and native HLSL exchange/compare-exchange.
The unit fixture verifies native store-only and load-only bits separately.
Actual store-only execution still requires an adapter exposing typed store
without typed load for a tested format. Verify allocation and GPU store,
and refusal of read and read-write layouts, on that adapter.

**Color resolve evidence:** `resolve_gpu` checks query/recording parity for
full and partial resolves, format, source and target usage and sample counts,
aspect, lane, extent, mip and array layer. Distinct markers prove source and
target offsets and array layer identity. The Radeon 780M admits a 4× RGBA8Uint
render target without the native resolve bit. Standalone resolve and pass
creation with an RGBA8Uint resolve target reject that format.

**First-use raster load clears:** A complete RTV or DSV load clear records
a whole-view native clear. This initializes fresh DX12 attachment backing.
`resolve_gpu` verifies first-use MSAA array slices and later partial load
clears through the resolve readback. `depth_array_cpu_gpu` verifies the same
full and partial sequence in a fresh depth-only pass. Both retain texels
outside the second pass's area and run with the native debug layer.

**Texture copy evidence:** `copy_texture_admission_gpu` compares support and
recording on fresh encoders for missing usage, invalid format, aspect, sample
count, extent, BC block alignment, same-resource overlap and partial depth or
MSAA copies. Existing BC edge, array mip, volume slice, depth/stencil plane,
and MSAA full-copy readbacks check support before recording the same regions.

**Depth and stencil SRV evidence:** `depth_srv_admission_gpu` compares native
typeless-dimension, typed-plane and DSV support with allocation, view and
bind-group admission for D16, D24S8, D32 and D32S8 on the Radeon 780M. The
matrix covers single-sample D1/D2, 4× D2 and layered D2, and cube and cube-array
views. Combined depth/stencil views are usable as attachments and cannot be
bound as sampled textures. The format mapping unit test checks that combined
formats select their typed depth and stencil planes. All four formats pass
4× depth readback, both stencil planes pass single-sample readback, and six
distinct D32 cube face markers pass native sampling readback. To exercise
native support-bit refusals, rerun on an adapter missing a queried dimension,
typed load, DSV or sample-quality capability.

**BC view evidence:** `bc_view_formats_gpu` creates declared BC1, BC2, BC3
and BC7 linear/sRGB pairs in both directions. WGSL loads the same uploaded
block through both views and verifies sRGB decoding of RGB and unchanged
alpha. The fixture rejects undeclared alternates and different-family
formats. It compares typed and paired allocations at a 7×5 base extent
with native OPTIONS8. Radeon 780M accepts both color spaces at that extent.
Rerun on an adapter without unaligned BC allocation support to exercise
the hardware-gated rejection.

**RGBA8/BGRA8 view evidence:** `storage_texture_admission_gpu` covers both
base formats in each declared linear/sRGB pair. Storage-only allocations
report only the linear default view. Mixed allocations report both views.
The fixture compares default and explicit view queries with creation,
binds the default linear UAV, and rejects sRGB UAVs and multi-mip UAVs.
On Radeon 780M, a default sRGB SRV over physical mips 1 and 2 reads back
distinct uploaded markers through WGSL. Readback confirms sRGB RGB
decoding, physical RGBA/BGRA channel order, and unchanged alpha.

**R32 texture atomic evidence:** `texture_atomic_gpu` compares each R32Uint
and R32Sint operation capability with native DX12 format support, compute
layout admission, and HLSL/DXIL shader routing. The unit fixture gives each
operation its native atomic bit and independently removes typed load or
store to verify the shared atomic gate. HLSL and stripped DXIL both read
back the original value and resulting texel for add, min, max, AND, OR,
XOR, exchange and successful/failed compare-exchange on Radeon 780M.
These routes reject wrong UAV format and dimension. The artifact's
declared operation remains the caller's contract because PSV0 has no
per-operation 32-bit atomic flag.

**Stencil8 evidence:** Radeon 780M ran stencil clear and replace across
two layers, read-only stencil comparison, CPU and buffer upload, stencil
plane copies, and unsigned sampled and raw-byte readbacks. Native DSV and
stencil SRV facts agree with D2 and D2Array sample-count admission. A 4×
array SRV returned distinct markers from each sample of two selected
layers. Public depth views, depth-plane transitions and transfers, depth
load and clear, depth writes and comparison, and static and dynamic depth
bias are refused. Revisit shared `Stencil8` imports in D7.4 when the
producer can certify the hidden native depth plane's state and preserve it
across the ownership handoff.

**64-bit image formats.** The native DX12 compute route qualifies R64Uint
atomic add and unsigned min/max independently of storage-buffer or workgroup
atomics. The logical scalar uses an R32G32_UINT UAV with eight-byte copy
texels. `r64_image_atomic_gpu` checks native format and capability agreement
and validates initialization, returning old values, and copying final texels
on Radeon 780M through HLSL and stripped DXIL. The fixture covers add
wraparound and unsigned min/max across bit 63. It rejects an incorrect
register or binding format, undeclared use, and typed UAVs without the
global or per-resource artifact atomic-use flag. Both the Radeon and the
Microsoft Basic Render Driver report support. Re-run the device-rejection
branch on an adapter missing a required SM 6.6, OPTIONS1, OPTIONS9, or
typed UAV format fact.
General image uses and standard WGSL remain unavailable for this format
until there is a scalar format and shader contract for those uses.
Reject Rg64Uint until a native two-component 64-bit image ABI covers its
view, access and copy semantics.

### DX12 native Int64 buffer and workgroup atomics

**Status:** Native HLSL and compute DXIL qualify Int64 buffer and workgroup
operations independently. DXC emitted the ten advertised operations in
each address space. DX12 uses descriptor-table buffer bindings and checks
OPTIONS11 for that path. OPTIONS9 qualifies group-shared operations.

**Evidence:** `int64_atomic_gpu` compares all twenty operation capabilities
with the two native address-space gates. On Radeon 780M, native HLSL and
stripped DXIL return the original and final values for all ten operations
in raw buffers, structured buffers and workgroup memory, including both
compare-exchange outcomes. Both buffer views use a nonzero offset and
preserve guard bytes around and within their records. Misaligned and
out-of-range views, lower shader profiles, non-compute entries, and HLSL
profiles above the device maximum are refused. Radeon 780M and Microsoft
Basic Render Driver both advertise both address spaces. Re-run the
domain-capability refusal on an adapter without OPTIONS9 group-shared or
OPTIONS11 descriptor-heap Int64 atomic support.

### DX12 floating-point atomics, memory qualifiers, and cooperative matrix

**Floating-point atomics.** Native HLSL/DXIL can perform bitwise float
exchange and compare-exchange. DXC compiled those operations to integer
bit-pattern atomics. The public Float32 arithmetic add/min/max capabilities
remain closed on DX12. The native model supplies bitwise operations, and
an implicit compare-exchange loop would add contention-dependent work
and require a defined NaN and signed-zero policy. Reopen for an exact
native arithmetic operation or an explicit shader lowering contract with
numerical and contention evidence.
[D3D12 atomic operation specification](https://microsoft.github.io/DirectX-Specs/d3d/HLSL_SM_6_6_Int64_and_Float_Atomics.html)

**Memory qualifiers.** Direct HLSL and DXIL retain native resource qualifiers
such as HLSL `globallycoherent`. On Radeon 780M, `globally_coherent_gpu`
verifies that the last of 64 workgroups reads every marker in the same
dispatch after producers publish through a device-memory barrier and
atomic ticket. The HLSL and stripped DXIL paths each pass with two input
seeds. Resource transitions and queue completion cover uploads and
readback at the dispatch boundary. SPIR-V Coherent and Volatile remain
unavailable on DX12.
Reopen only with an artifact route that defines equivalent access,
scope, and ordering and can prove those semantics in readback.

**Cooperative matrix.** Defer the DX12 capability. The installed DXC rejects
`cs_6_10` and the current Windows bindings lack the linear algebra capability
queries. The native runtime draft defines distinct support by operation,
scope, types, and shape. Reopen when the supported compiler, SDK, and driver
can query exact tuples and run readback for layout, stride and saturation.
[D3D12 linear algebra runtime specification](https://microsoft.github.io/DirectX-Specs/d3d/D3D12LinearAlgebraRuntimeFeatureSupport.html)

### DX12 view descriptor roles

`depth_srv_admission_gpu` checks D24S8 and D32S8 across sampled-only,
attachment-only, and mixed allocations. The default single-plane view
binds as an SRV when sampled usage is present. The combined default view
records as a DSV when attachment usage is present. A sampled-only combined
view or attachment-only single-plane view is refused before descriptor
allocation. Explicit sampled and attachment roles have independent
query and creation coverage. `depth_sample_gpu` and
`stencil_plane_sample_gpu` read back actual samples.
`depth_stencil_roles_gpu` uses a combined attachment clear and separately
samples both planes of the same D24S8 or D32S8 texture. The color fixture
`explicit_sampled_chain_observes_single_mip_storage_and_attachment_writes`
uses explicit RTV, one-mip UAVs and a full-chain SRV on one R32Uint texture,
reads the three mip widths and values on the GPU, and rejects swapped roles.
`cube_sample_gpu` reads all six distinct faces of a nonaligned single cube
through WGSL, HLSL source, and DXIL. Its HLSL array route reads two distinguishable
cubes from both aligned and nonaligned starts. Both dimensions reject incomplete
cubes and out-of-bounds ranges in support queries and creation.
`copy_only_view_gpu` verifies that RGBA8 source-only, destination-only,
and bidirectional copy allocations report an empty compatible view list
and reject both default and explicit descriptor roles. A CPU upload,
texture copy, and padded buffer readback preserve all sixteen pixels.

### DX12 buffer-texture copy footprints

**Verified:** The buffer/texture copy integration tests check support before
recording and read back padded rows, edge BC blocks, array layers, 3D slices,
and full depth or stencil planes. The admission matrix compares invalid
offsets, pitches, aspects, usages, memory classes, bounds, and MSAA in both
directions. A failed query leaves the encoder usable. On Radeon 780M, the
unrestricted pitch test verifies nonstandard offset, pitch, array padding,
and distinct texels in three layers. The volume fixture uses different compact
offsets, row pitches and slice strides in both directions. It reads back the
exact logical buffer end, preserves padding and an adjacent texture slice,
and verifies both support queries reject a buffer one byte short.

**Remaining evidence:** Radeon 780M and the software adapter both advertise
unrestricted color copy alignment. Footprint tests cover restricted offset and
pitch, and select scratch for an unaligned trimmed D3 tail. Run the existing
packed-layout refusal and aligned fallback tests, including the volume-tail
scratch execution, on a DX12 adapter without unrestricted copy pitch support.

**Deferred transfer shapes.** Standalone stencil clear has no value or
aspect in `TextureClearValue`. Use a raster attachment stencil clear when
that execution path fits. Reopen when a caller needs a standalone stencil
clear and an explicit stencil/aspect contract has been agreed. A blit
admission query needs a caller that must choose a fallback before recording.
Reopen when that caller identifies the format, region and filter cases it
must distinguish. Mip generation uses explicit per-level blits and caller
supplied transitions. Keep whole-chain scheduling with RenderGraph.

### DX12 structured shader diagnostics

**Status:** WGSL parse and validation errors preserve compiler messages and
source byte ranges, line and column when available.
DXC failure reports preserve location, severity, and the raw report for
direct HLSL and generated HLSL. Successful raster and compute pipelines
retain DXC compilation diagnostics per stage and entry.

**Evidence:** The shader compiler unit tests verify two diagnostic labels
with exact UTF-8 WGSL byte ranges, the original rendered report, direct
HLSL error severity and location, and primary error fallback for unlocated
DXC text. The generated HLSL compile boundary retains DXC positions
without assigning WGSL byte ranges. `shader_diagnostics_gpu` also verifies
the generated-source tag through the public WaveSize rewrite path. A
successful compute pipeline retains the same warning when created without
a cache, with a newly populated cache, and with a serialized and restored
cache. The restored pipeline executes and reads back the expected result.

### Core pipeline layout inspection

**Status:** Core-created raster, compute, mesh and ray pipelines retain the
portable pipeline layout. Layout metadata exposes the original bind groups,
entries and push-constant ranges.
DX12 can infer portable layouts from selected WGSL raster and compute
entries, including explicit capacities for runtime binding arrays. Direct HLSL
and standalone DXIL infer unambiguous native bindings. Storage-buffer
reflection uses no static minimum byte size. Bind-group creation still
qualifies the supplied view.

**Evidence:** The Core layout tests drop the original raster, compute, mesh
and ray pipelines, then reconstruct bind groups from their clones and check
the captured push-constant range. Absent group indices and native imports
omit unavailable metadata. DX12's inferred WGSL raster fixture merges
vertex and fragment bindings, leaves inactive group slots empty, and draws
through the captured layout. The compute fixture checks sample versus load
filterability, runtime capacities, invalid arrays, and conflicting inferred
types or counts. It dispatches with inferred groups and reads descriptor
element 1. The native fixture dispatches raw and structured storage views
with unknown minimum sizes through HLSL and standalone DXIL and refuses
empty and misaligned ranges. The installed DXC also reflects and executes
the stripped raw DXIL fixture. Reflection availability depends on the
artifact and DXC runtime.

### DX12 ray pipeline shader libraries

**Status:** Ray pipelines accept declared HLSL ray stages on DXR devices with
shader model 6.3 or later, or precompiled DXIL libraries. HLSL is compiled as
a DXIL library during pipeline creation. Each selected export must match the
declared stage in the linked artifact.
`dxr_tlas_array_gpu` verifies HLSL and stripped-DXIL ray generation, miss and
closest-hit exports from the same library in a real pipeline.

**Deferred:** Per-stage specialization is unavailable for immutable DXIL;
the HLSL library compiles as a unit and the existing descriptor offers no
library-wide specialization contract. Revisit only when a caller needs a
defined policy for variants of one library shared across exports. Ray state
objects cannot be written to the existing native graphics and compute PSO
cache. Revisit with a native state-object persistence path.

**Shader table verification:** `ray_shader_table_gpu` compares HLSL and DXIL
callable readback at recursion depth zero and nested hit/miss at depth two.
The dispatch uses distinct callable, miss and hit indices that share one
record per zero-stride section. Support queries and recording reject zero
raygen stride and optional sections smaller than an identifier. Support and
creation reject out-of-range recursion, wrong-stage exports, and a non-library
DXIL artifact. Shader creation rejects an unsupported library model. A
separate readback verifies the final DWORD of a 4064-byte local constant block;
support and creation reject oversized blocks and overlap with either a global
CBV or compute immediate range.

**Remaining acceptance:** Run the ray shader admission test on a DXR-disabled
DX12 adapter. The Radeon 780M and available software adapter report DXR support.

### DX12 runtime and partially bound TLAS arrays

**Status:** DXR devices with descriptor indexing support runtime and partially
bound TLAS descriptor tables. Holes use the native null acceleration view.
Resource admission rejects bottom-level structures before descriptor writes.
The WGSL inline ray query route lowers fixed and runtime-sized TLAS arrays.
Runtime declarations require a declared layout capacity, and divergent
selectors require a nonuniform layout entry.
Native single-entry HLSL and DXIL require the reflected acceleration SRV
span to fit a visible TLAS binding under both explicit and default register
mapping. An unbounded declaration requires a matching runtime capacity.
DXR libraries check the same span against the selected export's RDAT resource
list, including when optional compiler reflection is stripped.

**Verified:** `ray_query_gpu` reads distinguishable fixed and runtime array
slots through nonuniform DXIL, WGSL, and HLSL source selection on a Radeon
780M. The DXIL partial array gives a null-descriptor miss. Array cases drop
caller-held TLAS and BLAS handles before submission. Layout creation rejects
nonfinal runtime bindings, zero capacity, and incomplete native mappings.

**DXR library verification:** `dxr_tlas_array_gpu` dispatches the HLSL source
and precompiled DXIL without optional reflection. The selected ray generation
export traces distinct TLAS slots, an interior null descriptor, and the null
tail of a shorter runtime binding. Fixed arrays use default native registers;
runtime arrays use explicit registers. The fixture rejects the wrong export
register, a fixed span beyond layout capacity, an unbounded span on a fixed
layout, and oversized bind-group arrays. DXIL support and creation report the
same errors, and HLSL creation reports those errors after linking.

### DX12 secondary indirect draws

**Status:** Secondary recording accepts single and fixed-count indirect draws
with the ordinary DX12 draw signatures. DX12 bundles require a null GPU count
buffer and exactly one signature operation. The legacy WGSL vertex/instance
index adjustment also needs a root-constant argument and is rejected in a bundle.

**Restart condition:** Revisit GPU-counted execution if a native bundle command
offers that count source, or a caller needs a separate explicitly planned
execution path. Revisit legacy WGSL only with native index semantics or a
documented lowering that fits a single-operation signature. Primary indirect
recording remains available for both cases.

**Evidence boundary:** The public encoder admits the native WGSL index route
on the Radeon 780M and WARP. The same opened-device test verifies legacy
index-adjustment refusal when the hardware-test override selects the
root-constant profile. An adapter that selects it without the override
remains a separate target check.

**Verified:** GPU readback distinguishes single, padded fixed-count, and
zero-count records on both indexed and non-indexed routes. It counts two
bundle replays after the argument handle is dropped and verifies restoration
of the primary vertex buffer and scissor. Public admission tests cover device
ownership, usage, alignment, range, and index format.

### DX12 vertex input format admission

**Status:** Input layout creation and vertex format queries share the D3D12
input-assembler format check. Packed RGB10A2 UNORM and BGRA8 UNORM are mapped
when the device reports support for those vertex formats.

Primary and bundle vertex views share the usage and byte-range checks.
Offsets are byte offsets, including legal offsets that are not 16-byte
aligned. Three-component 8/16-bit formats and 64-bit scalar vertex formats
remain unavailable because DXGI has no matching input format. Reopen
only with an exact native representation or an explicit vertex-pulling
contract with shader linkage, layout, and cost evidence.
[DXGI format definitions](https://learn.microsoft.com/en-us/windows/win32/api/dxgiformat/ne-dxgiformat-dxgi_format)

**Device evidence boundary:** The tested hardware supports both packed
formats. A unit test verifies the shared rejection when the input-assembler
support bit is absent. Re-run the public query and pipeline parity fixture
on a device that omits this bit for either packed format.

**Verified:** GPU draws read back packed normalized and BGRA-swizzled vertex
values. Format query, support query, and creation reject unmapped formats.
Primary and bundle draws cover zero stride and a four-byte base offset.
Admission rejects wrong usage and out-of-bounds views. A unit test covers
native view-size narrowing. Indexed readbacks cover strip restart and negative
base vertex. A width mismatch with the strip restart format is rejected.

### DX12 mesh output topology

**Status:** Mesh pipelines and topology queries share admission for native
line-list and triangle-list output. Point and strip output are unavailable.
DX12 reports the mesh and task shader limits on mesh-capable devices.
Mesh and task use precompiled DXIL. Artifact admission checks the device
shader model, topology, output counts, thread group size where encoded,
and the payload size shared between task and mesh. Native PSO creation
checks payload linkage and the combined output and payload budget.

**Verified:** Radeon 780M readback distinguishes line and triangle coverage.
Topology queries and pipeline admission reject point/strip output and
shader/PSO topology mismatches. Mesh and Task tests exercise exactly 128
invocations and reject zero, excessive, and overflowing declarations.
Parser tests cover the embedded `numthreads`, output counts, and payload
size boundaries. GPU readback covers task payload and pipeline retention
through completion, including a pipeline at the 47 KiB combined budget.
An incompatible payload pair fails pipeline admission. DXC rejects the
48 KiB fixture before a native pipeline can be created.

DX12 publishes the shader-written render target array index bound. Tier 1
mesh devices report eight choices unless OPTIONS9 proves the full 2048
layer range. A DXIL mesh artifact that can select index 8 or higher declares
`SHADER_FEATURE_DX12_MESH_FULL_ARRAY_INDEX`. The Radeon 780M test verifies
layer 7 output, layer 0 clear, and shader admission refusal for the full
range. The caller bounds shader indices to the actual view.

WGSL, HLSL, and DXIL raster fragment tests read back distinct rasterizer
primitive IDs from one draw. Mesh pipeline admission rejects that portable
requirement.

**Remaining evidence:** Run the layer 7/8 distinct-color readback on a device
that reports the full OPTIONS9 range. Mesh multiview has a separate entry.
A portable shader-written mesh primitive ID requires a consumer that defines
its producer and consumer contract before reopening the design.

### DX12 forced early depth and stencil

**Status:** DX12 supports the forced test mode through compatibility WGSL
and the corresponding native HLSL attribute and DXIL flag. Native
HLSL/DXIL also preserve the declared conservative-depth output semantics.

**Verified:** On Radeon 780M, forced WGSL, HLSL, and DXIL suppress fragment
storage writes when depth or stencil rejects. Passing fragments update
depth and stencil before discarding and leave the color at its clear value.
Core rejects a nonfragment requirement declaration and WGSL compilation
rejects the forced attribute without the declared feature.

Native HLSL and DXIL read back both conservative depth outputs from
centroid-interpolated `SV_Position` and the ordinary raster depth control.
The conservative discard case preserves cleared depth and color while
retaining its preceding storage write. DXC rejects incompatible position
interpolation.

**Deferred:** Compatibility WGSL conservative modes fail at shader creation.
Reopen a portable route under the standard and frontend conditions in R15.

### DX12 WGSL inline constants

**Status:** The compatibility `var<push_constant>` WGSL route in compute and
raster uses the existing root-constant ABI for flat 32-bit scalar and vector
layouts. Pipeline admission checks the full block span against that stage's
ranges. Standard `var<immediate>` uses the separately gated
`immediate_address_space` route for host-shareable 32-bit scalars, F16,
vectors, matrices, and array-free nested structures up to 64 bytes. It qualifies the
selected stage's accessible DWORDs, including explicit gaps and matrix
stride. At shader creation, reject
direct arrays and structures containing an array at any nesting depth.

**Verified:** `wgsl_immediate_gpu` reads back a matrix element, padded nested
members, and the outer tail after partial DWORD updates on a Radeon 780M.
It verifies independent vertex and fragment values in overlapping byte ranges.
Creation negatives cover all three array placements, a short stage range,
the 64-byte standard block limit, the DX12 root cost boundary, and an overlap
with the reserved uniform register.

**Deferred:** Native HLSL/DXIL and compatibility push-constant arrays require
a consumer and evidence that the root-constant ABI preserves offsets and
indexing. Standard WGSL immediate store types exclude arrays.

### DX12 WGSL composite pointer access

**Status:** The WGSL shader route qualifies composite pointer access and
the existing HLSL lowering consumes the resulting member or index access.
The vendored frontend does not implement unrestricted pointer parameters.

**Verified:** `wgsl_pointer_composite_gpu` reads and updates different
nested storage array elements using implicit member and index dereference.
Radeon 780M readback verifies all selected words, adjacent sentinels, and
an ordinary function-local pointer argument. The test covers the optional
WGSL source directive, refusal of the WGSL requirement on HLSL/DXIL, and
WGSL compiler refusal of unrestricted storage pointer parameters.

**Deferred:** Reopen unrestricted arguments when frontend validation and
HLSL lowering preserve resource identity, offsets and aliasing semantics
across calls.

### DX12 native 16-bit integer shaders

**Status:** HLSL and DXIL use the Core ShaderI16 device requirement and
the DX12 native 16-bit probe. WGSL has no matching integer types.

**Verified:** Radeon 780M matches the public ShaderI16 device feature
against OPTIONS4 and Shader Model 6.2. HLSL with native types and DXIL
read back signed arithmetic and shifts, unsigned wraparound, and packed
structured and raw storage with adjacent halfword sentinels preserved.
HLSL layout inference compiles with the same native type option as pipeline
creation. Shader admission rejects WGSL I16 and HLSL/DXIL below SM 6.2.
An artifact requiring native 16-bit operations is gated by its DXIL feature
flag even without an explicit declaration.

**Deferred:** Reopen WGSL only when a standardized extension defines the
exact integer types, their memory layout, validation, and target availability.

### DX12 native 64-bit integer shaders

**Status:** Core device requests and DX12 HLSL and DXIL declarations
qualify signed and unsigned 64-bit computation with native Int64ShaderOps.
Int64 atomics and shader interfaces have separate contracts. Standard WGSL
currently has no 64-bit integer scalar route, so WGSL lowering is unavailable.

**Verified:** Radeon 780M executes native signed addition, arithmetic
right shift, unsigned wraparound and logical shift through HLSL and DXIL.
Whole-buffer readback checks the high words, neighboring fields, and an
untouched record. The public device requirement matches OPTIONS1 and
SM 6.0 on the available adapters. Shader admission rejects WGSL Int64
and unsupported HLSL profiles.

DXIL admission checks the artifact model and Int64 flag even when the
caller omits a declaration. Compiled HLSL checks the same capability
before native pipeline creation. The missing-capability path is covered
by parser tests. Real adapter rejection remains to be exercised on a
device without Int64ShaderOps.

**Deferred:** Reopen WGSL when a standardized 64-bit scalar route,
frontend support, exact lowering, and boundary-value evidence are available.

### DX12 native double-precision shaders

**Status:** HLSL and DXIL shader declarations and Core device requests use
native DoublePrecisionFloatShaderOps. Standard WGSL has no 64-bit scalar
route. Raster interface forms have separate lowering and signature constraints.

**Verified:** Radeon 780M reads back double-precision cancellation,
multiplication and dynamic division through HLSL and DXIL. The cancellation
and multiplication fixtures preserve bits that an F32 calculation loses.
The public device feature is checked against OPTIONS and SM 6.0 on the
available adapters. The missing-capability branch has parser coverage.

DXIL admission checks the artifact model and double-precision feature
flags even when the caller omits the declaration. Compiled HLSL applies
the same capability before native pipeline creation. Double-precision
arithmetic remains independent of vertex format and texture support.

**Deferred:** WGSL 64-bit bitcasts, buffer layouts, and stage signatures
remain unavailable until a standardized scalar route and exact lowering
are available.

### DX12 native half-precision shader values

**Status:** DX12 qualifies native F16 with Shader Model 6.2 and OPTIONS4.
WGSL and HLSL use the native DXC type option and direct DXIL can declare
the device requirement. Standard WGSL immediates extract native half bits at
their WGSL offsets, with explicit updates at DWORD granularity. WGSL
uniforms containing F16 read CBV words at byte offsets from WGSL types.
Uniform binding arrays use the existing fixed, fully bound compute route.

**Verified:** Radeon 780M readback covers arithmetic, workgroup exchange,
raw storage, finite overrides, and flat and interpolated raster interfaces.
Shader admission rejects insufficient HLSL profiles and invalid override
types and values. WGSL's standard F32 pack, unpack, and quantization
builtins execute without the F16 extension.

GPU tests cover adjacent halves, padded matrices, nested types, dynamic
indices, fixed divergent uniform arrays, and DWORD immediate updates.
Uniform readback covers dynamic CBVs, an exact two-byte scalar binding,
and the last halfword of an exact 64 KiB binding. A shorter logical layout
and a shader uniform exceeding the 64 KiB limit are refused.

**Remaining device evidence:** Both local adapters support native 16-bit
operations. The unavailable feature gate is covered by parser tests.
Exercise device and shader rejection on a target without OPTIONS4 native
16-bit support when one is available.

### DX12 packed 4×8 integer dot products

**Status:** WGSL raster and compute pipelines select the native intrinsic
on Shader Model 6.4 devices and preserve the software lowering on older
Shader Model 6 devices.

**Verified:** The DX12 WGSL compiler emits SM 6.0 software code for an
SM 6.3 target and native signed and unsigned dot intrinsics at SM 6.4.
Both generated artifacts and the normally selected WGSL compute route
read back the same exact results on Radeon 780M. Coverage includes
signed extrema, unsigned maximum, asymmetric lanes, and zero operands.
Raster coverage exercises signed and unsigned results through WGSL
pipeline creation and pixel readback.

**Device evidence boundary:** The SM 6.0 artifact was run on the same
SM 6.4-capable adapter for direct comparison. Retest automatic fallback
selection if a pre-SM 6.4 adapter is available.

### DX12 subgroup shader admission

**Status:** DX12 admits the declared wave route using Shader Model 6 and
OPTIONS1 wave support. `enable subgroups;` requires the declared device
feature. `subgroup_compute_gpu`, `subgroup_fragment_gpu`, and
`subgroup_size_gpu` verify the supported compute and fragment operations,
including full and partial waves and fixed widths 32 and 64 on Radeon 780M.
Compiler tests cover missing feature declarations, invalid stages, and
unsupported builtins.

**Deferred:** WGSL subgroup ID, count, and barriers require a standardized
language route and an exact native or lowered mapping. Verify identity,
count, and memory ordering across different wave configurations before
admitting these operations.

**Driver limitation:** On Radeon 780M driver `32.0.31056.16`, a shuffle
indexed by the broadcast-first invocation ID reads from the caller's lane
even when the recorded source lane is zero. The equivalent native
`WaveReadLaneAt(value, WaveReadLaneFirst(WaveGetLaneIndex()))` reproduces
the failure. DX12 WGSL rejects the direct expression, including immutable
aliases in the entry point. Native HLSL/DXIL retain their profile semantics.
Reopen on a corrected driver or a proven lowering, with readback that
compares dynamic and constant indices on full and partial waves. Qualify
mutable aliases and helper calls before claiming broader coverage.

### DX12 pass-local timestamps

**Verified:** `query_gpu` reads back encoder and pass timestamps from the
graphics and dedicated compute queues. The measured intervals cover raster
begin, an explicit pass command position, and raster end, as well as compute
timestamps around two dispatches. Both queues resolve on the producer lane
and reject out-of-range slots. The compute queue resets and reuses the same
slots after completion. Core tests verify normalization with valid counter
bits, one wrap, and reserved-sample rejection before timestamp arithmetic.

### DX12 WGSL sample-frequency shading

**Verified:** `sample_frequency_gpu` exercises the WGSL sample-index and
sample-interpolation triggers independently on a 4× RGBA8 target. A compute
shader reads all four samples without resolving. The sample-index path writes
distinct values in sample order. Sample interpolation returns four distinct
locations matching the HLSL explicit-sample reference; center interpolation
returns the pixel center in every sample.

### DX12 multisample coverage

**Verified:** `sample_frequency_gpu` reads the exact fixed-function mask,
the WGSL `sample_mask` output, and their intersection on a 4× RGBA8 target.
Alpha-to-coverage covers none at alpha zero, all at alpha one, and a
device-selected subset at alpha one-half while preserving the written alpha.
The fixed-function mask still limits full alpha coverage. Support queries and
creation agree on rejecting a mask wider than 32 bits and single-sample
alpha-to-coverage.

### DX12 secondary dynamic depth bias

**Verified:** `dynamic_depth_bias_gpu` uses a depth-equal triangle to check
that negative secondary bias survives viewport and scissor splits and that
an explicit pipeline bind restores initial bias. Readback confirms primary
dynamic raster bias and mesh state after bundle execution. The fixture
checks static and unbound pipeline rejection, nonfinite values, and clamp
admission. The adapter probe compares capability reporting with OPTIONS16
and command list 9 availability.

**Remaining device evidence:** Run the structured secondary rejection case
on an adapter without dynamic depth bias support. DX12 derives both bias
and clamp admission from the same OPTIONS16 bit.

### DX12 per-face stencil references

**Verified:** `per_face_stencil_gpu` checks the effects of distinct front
and back references and static read and write masks on opposite-facing
primitives. It reads both active layers of a multiview raster pass and
checks both faces with a separate mesh pipeline. The fixture distinguishes
cached pipelines with different masks, checks read-only stencil admission
and nonfinite secondary blend rejection, and verifies that shared reference
writes update both faces. Repeated bundles and a typed-clear internal draw
preserve primary stencil references and blend constants. The native
capability probe matches both Core flags against OPTIONS14 and command list 8.

**Remaining device evidence:** Run the early-rejection fixture on a DX12
adapter without independent front and back stencil support. The combined
mesh multiview route follows the separate N04 boundary below.

### DX12 shader view index

**Verified:** `multiview_mask_gpu` verifies signed WGSL view index using a
scalar vertex input and a fragment input struct. A four-view pipeline
selects low and sparse masks on an attachment view covering physical
layers 2 through 5. Per-layer readback verifies view ordinals relative to
the attachment view, preserves inactive layers, and checks primary
viewport and scissor restoration after a bundle. Shader creation also
rejects WGSL using the builtin without the declared feature.

**Remaining device evidence:** Run the shader-route and creation rejection
case on an adapter without shader view index. Native HLSL and DXIL
declarations share device admission with the WGSL requirement.

### DX12 mesh multiview

**Status:** Deferred under N04. DX12 does not publish the combined mesh
multiview capability. Ordinary mesh shaders and vertex raster multiview
remain available independently when supported by the device.

**Acceptance:** Verify distinct mesh and fragment results in enabled array
layers, preserving masked layers. Cover task amplification, direct and
indirect dispatch, depth attachments, and per-face stencil combinations
where supported. Check PSO rejection for excess view-dependent output.

### DX12 native fragment barycentrics

**Verified:** `barycentrics_gpu` checks all three perspective and affine
weights against an analytic reference at three pixels with unequal clip W.
It covers HLSL and DXIL raster pipelines and a DXIL mesh pipeline. Shader
route and creation tests reject HLSL below 6.1, non-fragment declarations,
and WGSL. The adapter probe compares the reported capability with OPTIONS3
and Shader Model 6.1. Artifact tests cover an undeclared DXIL requirement,
truncated feature data, and a feature flag on a non-pixel program.

**Remaining device evidence:** Run the HLSL and DXIL rejection case on an
adapter without barycentrics. Reopen WGSL after a standardized builtin
has an implemented frontend and lowering.

### DX12 acceleration structure refit

**Verified:** The refit cases in `gpu_tlas_pack_gpu` check changed BLAS
bounds for non-indexed triangles, transformed triangles, and procedural
AABBs. They trace before and after a same-list refit, then repeat the
update in a separate submission. An ordinary CPU TLAS update moves the
intersection with a changed instance transform. Geometry transform
admission rejects misaligned, undersized, and foreign buffers. Ordered
submission rejects a refit after an incompatible rebuild without replacing
the previously traversable scene. The native retention fixture verifies that
rejected replacement keeps the old BLAS and accepted replacement retains it
through completion. Indexed refit and GPU-generated instances are tracked
under R18 and R19.

### DX12 DXR triangle vertex layouts

**Verified:** `dxr_triangle_vertex_layouts_match_traversal` checks query
metadata and inline ray hits for all 18 admitted descriptor shapes. It
exercises tight three-component inputs, interleaved four-component inputs,
and rejected eight-byte strides for packed RGB10A2. A backend unit test
checks the native formats, alignments, and the Tier 1.0 versus Tier 1.1
admission matrix.

**Remaining device evidence:** On a native Tier 1.0 adapter, verify that
restricted formats fail public layout and prebuild queries before native
build calls.

### DX12 acceleration size outputs and compaction

**Verified:** Caller-owned current and compacted size output for BLAS and
TLAS is compared with prebuild bounds after completion. The fixture covers
misaligned offsets, insufficient capacity, and conflicting buffer roles.
The inline size record after an in-place refit returned zero on Radeon 780M.
An explicit postbuild query after a native UAV barrier returns the required
size for measured refits. TLAS compaction uses the measured allocation and
preserves traversal and BLAS ownership after caller handles are dropped.
An unsignaled queue gate distinguishes unsubmitted and pending tickets from
completed ones. Compaction rejects revisions invalidated by a later rebuild
or refit and updates require matching original build flags.

**Deferred:** BLAS compact copy on DX12. On Radeon 780M driver
`32.0.31056.16`, a new TLAS hits the original BLAS at the expected location
and misses after consuming its compacted copy. The miss persists for both
initial and refitted BLAS sources, even when the copy completes in its own
submission before TLAS build. BLAS size output is still available and copy
requests return `Unsupported` before native recording. Reopen after a
driver or implementation change or new discriminating native evidence.
Require both initial and refitted BLAS copies to match source traversal
after source release and verify the measured destination size.

### DX12 acceleration structure clone

**Verified:** The DX12 clone fixtures exercise BLAS and TLAS copies in the
same recording and across submissions. A clone of a clone remains traversable
after source release and accepts a compatible refit that moves the hit. A
source TLAS rebuilt with a different BLAS changes its own traversal while the
clone retains and traverses the original child after caller handles are dropped.
Unbuilt sources reject submission, and the original returned packet succeeds
after its source build. Recording rejects mismatched kinds, wrong-device
objects, overlapping storage, and undersized destinations.

### DX12 conservative rasterization

**Status:** `conservative_raster_gpu` verifies that Radeon 780M fills a
partially overlapped pixel whose center is outside the ordinary triangle.
Ordinary coverage is a subset of conservative coverage. Support queries and
creation agree on rejecting point lists, line lists, line strips, and
wireframe. Graphics/mesh pipeline admission shares the filled triangle rules.

**Remaining acceptance:** The available hardware and software adapters all
report support. Run the existing capability-false case on a DX12 adapter that
reports conservative rasterization unavailable and verify a compatible
ordinary pipeline is admitted while the conservative variant is rejected.

### DX12 surface attachment formats and HDR

**Status:** Configuration and acquisition retain the selected attachment view
format, including sRGB views of supported UNORM flip buffers.
DX12 also exposes current monitor color and luminance facts.
FP16 scRGB and RGB10 sRGB passed windowed configuration and present smoke.
HDR10 still qualifies against the current output and native swapchain.
HDR display and pixel acceptance are pending.
The output snapshot includes the system SDR white level when the active
display paths identify an unambiguous target value.
Opt-in HDR10 metadata write and clear use the current swapchain generation.
`surface_formats_gpu` verified that the SDR route rejects HDR10 configuration
and metadata on the active sRGB output of the Radeon 780M. Its positive
HDR10 branch requires an HDR-active output.
Success means DXGI accepted the metadata. The display can ignore it.

**Acceptance:** Reconfigure a live HWND between linear and sRGB views and
observe the format and generation on the acquired images. Exercise matching
raster pipelines and verify sRGB encoding on a real presentation path.
Check SDR configuration suggestions against the exact configuration query,
including immediate mode with tearing and FIFO fallback without tearing.
Inject terminal acquire errors and confirm that they invalidate the current
configuration before another acquire. Confirm that a transient native
error preserves the generation. Cover creation after device removal.
Compare output snapshots across a window move between distinct displays.
Verify HDR10 and scRGB output on an HDR-active monitor, early rejection of
incorrect format/color-space pairs and HDR on SDR, and reconfiguration after
an output move or switch to SDR.
Verify HDR10 metadata write and clear across output changes and resize, and
label that evidence as DXGI acceptance rather than display delivery.
Compare reported SDR reference white and derived headroom with system values.
Verify DXGI device removal, session loss and stale-output errors arrive as
the matching Core errors during native surface operations.
`surface_retirement_gpu` verifies reconfiguration rejects acquired images
and independently rejects two unretired generations after their caller
leases are dropped. One window has an attachment clear, the other an MSAA
resolve. Reconfiguration advances each generation once its own Direct fence
retires, including while the other window's resolve is still pending.

**Deferred adaptive FIFO:** DXGI flip presentation with sync interval zero
can interrupt the prior frame and discard queued frames. Reopen once Core
defines the ordering and tearing rules for late frames and a DXGI route
can demonstrate those guarantees with display evidence.

**Mailbox mode (deferred under N05).** The windowed DX12 route publishes
FIFO and, when tearing is supported, Immediate. Reopen Mailbox once a
windowed route shows replacement of queued frames without permitting
tearing. See the conflict ledger for the three attempted paths and evidence.

**Bounded surface acquisition (deferred).** Fluxel DX12 obtains the current
backbuffer immediately and allows one outstanding image lease. Configuring
maximum frame latency does not provide a caller-visible readiness result.
Reopen when a Host or Renderer caller needs to poll or wait for a bounded
interval before acquiring. Qualify zero timeout, expiry without acquiring
a lease, subsequent success, resize and device loss. The caller chooses
when to wait.

### DX12 upload, completion, and texture transfer verification

**Status:** Direct staging writes, bounded completion waits, sampled color
component mapping, and descriptor-specific sample count reporting are wired.
The implementation has passed a Windows MSVC workspace development build.
Readback tickets consume explicit submission and completion evidence. They do
not establish a global per-resource hazard tracker, insert implicit waits, or
make ordinary default-heap buffers directly mappable.

Direct staging writers have native GPU readback coverage. A canceled buffer
writer preserves the entire destination. The same encoder subsequently commits
a partial write from zeroed staging and preserves the surrounding bytes.
Array and volume writers use reported row and image strides. Readback before
and after a later patch verifies cancellation and continued recording. A mixed
buffer and texture write shares a native page at offsets zero and 512
respectively and reads back both payloads. Compute-lane depth upload fails
before the writer runs.

Native queue gating verifies that both zero and finite completion waits time
out while the same point stays pending. The point covers exact private staging
bytes after release. Discarded recordings fail their tickets. A packet refused
before native handoff remains retryable, and completing unrelated work leaves
its private ticket pending. After a later handoff failure, the covered Direct
ticket reads back its bytes while the unproven Compute ticket remains failed.
Shared readback uses a caller-supplied covering point. Canceling
`map_buffer_after` leaves no map lease, a live read lease prevents ticket
mapping, and a fresh ticket reads identical bytes after explicit lease
release. Device removal fails timed waits, issued and unissued private tickets,
and completion-gated shared mapping before native access.

The sampled component mapping fixture reads back the default and explicit
identity mappings, reordered channels, and forced zero and one for RGBA8.
Identity and nonidentity views both refuse storage and attachment use. The
same texture admits those uses through explicit UAV and RTV views. The
mapped-view query and creation agree on invalid ranges, incompatible formats,
missing sampled usage, and depth aspects. Core verifies that a disabled
capability or a foreign texture stops both operations before SPI dispatch.

Staged buffer creation reads back the full data through its covering
submission. Core rejects a foreign encoder, missing copy usage, or an invalid
data length before allocation. Staged texture creation reads back all three
mips of an array and a volume with shrinking depth, using padded caller
layouts. A combined depth-stencil texture preserves both aspects at each mip.
Missing mip entries leave the encoder usable. A truncated final mip prevents
finishing the encoder, so partially recorded initialization cannot submit.
The shared texture roundtrip verifies that the Core texture preserves the
complete descriptor supplied at import.

**Verified first-use metadata:** `placed_texture_handoff_gpu` records a
barrier-only compute producer, a paired ownership transfer through
`Common`, and a GPU wait. Graphics activates the placed target and explicitly
transitions it from `Undefined` before its first blit. Radeon 780M readback
matches every pixel with clean native validation. Omitting the explicit
initialization produced D3D12 message 1422 despite matching pixels.
**Verified native device removal:** `device_removal_gpu` gates a real graphics
submission, observes a pending completion, and forces removal on its private
device. The waiting task is woken with `DeviceLost`, status reports failure, and
encoder creation, idle waiting and fresh submission reject the removed device.
The rejected submission returns the original packet. Encoder, idle and
submission admission check device health before allocating or issuing work.
**Verified sparse-only quarantine:** A native graphics-queue sparse bind with
an injected terminal signal failure reports the issued mapping without a
checkpoint. The isolated Radeon 780M fixture drops the public handles and
proves that the quarantined device, texture and heap owners all remain alive.
**Verified 3D attachment slices:** `volume_attachment_gpu` draws and clears
floating-point and integer colors in slice 2 of mip 1, then reads back the
entire mip to check the other slices were preserved. Standalone resolve
support and execution, and raster-pass resolve, reject a volume destination.
Typed UAV admission and the remaining store-only device condition are
recorded under [DX12 texture format admission](#dx12-texture-format-admission).
Color volume copy and the restricted-adapter condition are recorded under
[DX12 buffer-texture copy footprints](#dx12-buffer-texture-copy-footprints).

### P7-LOWERING-PROFILE — expose cost-bearing lowering facts to RenderGraph

**Ordered usage queries (conditional).** The reference DX12 adapter reports
ordered buffer and texture usages to its tracker. Fluxel already records
explicit barriers. Consider a read-only device fact if RenderGraph can show
a concrete same-queue sequence where existing facts cannot justify omitting
a barrier. Qualify the exact access pair, resource scope and ordering
preconditions on the target backend. RenderGraph decides when to use it.

**Status:** Core exposes an optional per-device profile for GPU-count draws.
DX12 publishes its direct native route and its two vertex-index adjustment
routes, including exact native batch counts for the declared maximum and
record layout. Vulkan publishes one native batch for each supported nonempty
operation and the physical-device bound on the GPU count value. Route tests
and classifications for the remaining backends are still pending. WebGPU
currently preprocesses GPU arguments, may allocate temporary
buffers, splits the pass, and emits repeated native draw calls. The P7 store-op
guard prevents one incorrect combination.

**Reopen/selection:** Keep scope limited to capabilities where a backend
lowering changes graph correctness, resource planning, synchronization, or
material CPU/GPU cost. Do not add a general-purpose cost model for all API
operations.

**Acceptance:** Define an immutable per-device lowering descriptor for the
selected cost-bearing operation(s), classify every implemented backend route
from source, and expose facts needed before graph compilation without adding
per-draw queries or allocation. Demonstrate that a caller can distinguish
native execution from GPU preprocessing, pass splitting, temporary resources,
and CPU iteration, then verify descriptors against backend route tests.
Compare the DX12 reported batch count with native recording for both
index modes, exact and crossed stride-dependent boundaries, and maximum
zero. GPU-produced counts below, at, and above the maximum still need
draw-output readback.

### P7-WEBGPU-SPLIT-STATE-COST — bound ordinary pass-state tracking overhead

**Status:** `pass_split::record` creates JavaScript objects/arrays and linearly
searches retained state for ordinary pipeline and binding updates, even when
the pass is never split. This is a concrete extra operation on the common path;
no profile currently proves its frame-time impact.

**Acceptance:** Add focused call/allocation counters or a representative CPU
profile that separates ordinary raster recording from split recovery. Only
then choose direct-indexed state or an explicit split-eligible pass contract;
verify unchanged state restoration after multiple splits.

### Vulkan capability alignment backlog

This backlog records outstanding Vulkan work against the committed
`0c358cbc106e8c1f3113e6c47514628c98b156fd` baseline. Existing hardware
evidence applies to the specific candidates and shapes recorded below.
The alignment identifiers connect related checks and do not imply support.

| Item | Status and reason | Acceptance or reopen condition |
| --- | --- | --- |
| VK-01 — Pre-device surface probe | Implemented. The Core instance probe checks the adapter's swapchain extension and the queue family selected by device opening. The temporary surface is destroyed before returning. Device-bound creation separately checks the live target. | Cover hidden Win32 probing, foreign and nonexistent adapter IDs, and post-open configuration/acquire/present. Qualify Xlib, Xcb, and other supported WSI targets separately. |
| VK-02 — Published limits | Implemented for dynamic buffer descriptors, acceleration builds, and task/mesh workgroups. Dynamic arrays consume declared descriptor capacity. BLAS primitive counts apply across all geometries. Mesh dispatch selects the bound pipeline's outer stage. Specialized shader sizes and native payload and output layout remain subject to driver validation. | Retain descriptor and capacity boundary tests, direct mesh/task output readbacks, per-axis and product rejection, and task-disabled capability coverage. Qualify other adapters and outstanding descriptor-specific combinations in the final matrix and VK-03. |
| VK-03 — Exact support queries | Implemented for index and storage buffer views, ordinary texture views, vertex formats, samplers, layouts, pipeline attachments, compute, raster, and mesh pipeline descriptors, query result copies, image and buffer-image copies, and standalone color resolve. | Retain paired support and execution checks, including usage, ownership, lane, and ranges where applicable. |
| VK-04 — Known device loss | Open. Native errors and completion report device loss. Cold admission after a known terminal loss needs an explicit audit. | Verify subsequent supported creation, encoder, and submission entry points reject before native handoff once loss is known. Keep normal recording free of per-command driver probes. |
| VK-05 — Memory and sparse evidence | Verification pending beyond the covered placement, mapping, budget, and sparse cases. | Verify noncoherent ranges, alias and placement constraints, and the precise sparse tail combinations on supporting hardware. Keep DX12 residency operations separate from Vulkan budget and allocation facts. |
| VK-06 — Native planar images | Open. NV12 and P010 are rejected by Vulkan's format mapper. | Qualify typed native plane views and explicit per-plane copy and transitions. Prove distinct Y and UV readback, format and alignment rejection, and unchanged caller ownership of conversion and synchronization. |
| VK-07 — Texture view and transfer coverage | Verification pending for combinations beyond the existing view and transfer evidence. Compression needs a supporting adapter. Standalone depth resolve still lacks a native lowering for the Core Min/Max contract. | Cover nonzero cube base layers, depth/stencil roles, sample and resolve shapes, and block or plane edge cases. Qualify standalone depth resolve only with a native mode, compatible layouts and sample counts, and readback that distinguishes Min from Max. Record exact formats and adapter features for ETC2/EAC and ASTC evidence. |
| VK-08 — Binding and WGSL coverage | Verification pending for the full fixed/runtime, partial, dynamic, and stage matrix, and for WGSL workgroup zero initialization. Existing descriptor routes cover subsets. | Verify selected binding shapes and per-stage budgets. Inspect the generated shader and read back initially untouched workgroup members through the selected route. |
| VK-09 — Shader operation coverage | Verification pending beyond the existing fixtures for numeric types, atomics, memory decorations, subgroup controls, builtins, and cooperative matrices. | Qualify each advertised operation by format or type, address space, stage, and enabled native feature. Read back a result that distinguishes the selected operation and reject unsupported tuples. |
| VK-10 — Query qualification | Exact query resolve shares lane, range, destination, and alignment admission with recording. Arbitrary raster timestamps remain separately deferred below. | Verify the remaining query-kind and queue combinations with real results and submission ordering. Reopen raster placement only under the conditions below. |
| VK-11 — Primary and secondary recording | Verification pending for binding, indirect, attachment, and state restoration combinations beyond the existing dynamic-state fixtures. | Verify matching admitted commands, inherited attachment signatures, owner retention, and post-execution state. Retain structured rejection when native multi-draw is unavailable. |
| VK-12 — Procedural ray pipeline | Verification pending. The native pipeline accepts intersection groups and the acceleration path accepts AABBs. Existing triangle trace and AABB ray-query evidence exercise different paths. | Trace a native intersection shader against AABB geometry and read back distinct hit and miss outcomes. Check invalid group and table shapes before native recording. |
| VK-13 — Deferred acceleration operations | See the entries below for BLAS compact copy, caller-owned size output, and fixed acceleration-structure arrays. | Use each entry's original restart condition and acceptance criteria. Qualify runtime and partially bound arrays independently. |
| VK-14 — Mesh evidence | Basic mesh and multiview have historical evidence. The enhanced mesh batch fixture is deferred below. | Verify supported mesh/task and multiview combinations with distinguishable layer output. Reopen enhanced batch testing only after a discriminating fixture, implementation, or driver change. |
| VK-15 — Surface format/color-space pairs | Open. Capabilities list formats and spaces separately. Configuration already checks the exact native pair. | Expose the native relationship and verify admitted pairs and invalid cross-pairs through public query and configuration. Confirm failed admission preserves the prior generation. |
| VK-16 — Surface output facts | Open. Vulkan does not implement the Core output snapshot. HDR metadata is a separate extension and display qualification. | Verify the actual Win32 monitor associated with the window, its reported output facts, and updates across output changes. Qualify HDR metadata acceptance independently on a supporting HDR-active output. |
| VK-17 — Presentation facts | Open for distinct native acquire, release, or present facts that current Core commands cannot observe. Old-swapchain failure injection remains under the evidence boundary. | Define the observable result and native prerequisites for each route. Incremental-present hints require complete image contents. A host clock alone cannot prove a displayed frame. |
| VK-18 — Typed external image imports | Conditional. Existing opaque handle imports do not express D3D11 texture handle or Linux DMA-BUF modifier and plane layouts. | Start with a concrete platform consumer, exact handle provenance and layout, and enabled extensions. Verify known pixels, explicit external waits and signals, and handle lifetime on the corresponding platform. |
| VK-19 — Native raster extensions | Open for geometry/tessellation and fragment shading rate. Programmable sample locations need an explicit compatible depth and transition contract. Direct parity for DX12 feedback and 64-bit predication is deferred because there is no matching native contract. | Qualify each feature and descriptor independently. Prove geometry amplification, patch subdivision, fragment invocation rate, or sample coverage as applicable. Reopen feedback with native map and resolve semantics. A Vulkan conditional-rendering route requires an explicit 32-bit predicate contract. |

### Vulkan timestamps inside raster passes

**Status:** Deferred. Raster descriptor begin and end timestamps already have
a native path. An arbitrary timestamp inside dynamic rendering cannot use the
ordinary Vulkan slot reset, which requires recording outside a render pass.
Multiview can also consume more than one query index for a single write.

**Reopen when:** Define how the caller reserves and prepares the required
query slots before rendering. Acceptance must cover same-slot reuse, slot
capacity and result layout for multiview, and GPU timestamp readback with
synchronization validation. Keep query preparation explicit in the contract.

### Vulkan indexed acceleration structure updates

**Status:** Implemented through the Core immutable snapshot contract. The
`index_snapshot_refit_gpu` fixture covers exact 16-bit and 32-bit index
copies, source mutation, traversal after refit, explicit cross-queue ordering,
and pre-submit rejection of a different or uninitialized snapshot.

Ordinary indexed builds still accept mutable buffers. Vulkan requires unchanged
index values for an update, so the mutable input route remains unavailable for
refit. Reopen that route only with a separately provable immutability contract.

### Vulkan acceleration queue-family ownership

**Verified:** `ResourceTransition::AccelerationOwnership` transfers a
whole exclusive acceleration allocation between distinct Vulkan queue
families. The caller supplies a matching release/acquire pair and an explicit
queue dependency for the TLAS and each BLAS needed by traversal.
The `ray_ownership_gpu` fixture verifies ray-query output in both directions
between native graphics and compute families and rejects a fragment scope
on the compute-only lane. Same-family transitions use the existing route.

### Vulkan ray pipeline and dispatch admission

**Verified:** Vulkan publishes native recursion and dispatch invocation
limits. Pipeline checks and native creation share descriptor admission.
Trace support and recording share the axis, invocation and shader-table
checks. The `ray_pipeline_gpu` fixture reads back a depth-zero raygen
dispatch using native shader-record data and specialization, and confirms
each empty axis preserves the GPU output.

The `ray_shader_table_gpu` fixture also traces a triangle and a miss, and
executes a callable shader. It selects index one in each optional section
and reads distinct inline values with an ordinary stride and with zero
stride. The support query and recorder reject empty or undersized sections
and raygen with zero stride.

### Vulkan GPU-generated TLAS instances

**Verified:** GPU-written records feed one native pack dispatch, followed by
an explicitly ordered Vulkan TLAS build or refit. The hardware fixture
`gpu_tlas_pack_gpu` covers the typed BLAS table, nonzero source offsets,
invalid-record exclusion, null references from an empty table, refit across
accepted packs, and compute-to-graphics build ordering. Submission rejects
an unaccepted pack and an unbuilt BLAS before handoff.

### Vulkan acceleration size outputs and BLAS compaction

**Status:** Measured builds and refits can report a compacted size after their
covering completion. Exact-size TLAS copies are available. BLAS compact
copy is deferred. On the Radeon 780M with AMD proprietary Vulkan driver
`26.10.56 (LLPC)`, the original triangle BLAS hit through an ordinary TLAS,
and a compacted TLAS with that original BLAS also hit. The BLAS reported
660 bytes against its 724-byte build bound. Its exact-size compact copy still
missed through an ordinary TLAS after the copy completed independently. A
separate attempt to refit the compacted BLAS yielded an invalid downstream
TLAS size. The public copy entry point rejects BLAS before recording native work.

**Reopen BLAS copy when:** A driver/device change or a concrete implementation
correction gives new evidence. Show hit and miss readbacks for TLAS referencing
exact-size initial-build and measured-refit BLAS copies, with explicit
dependencies and native validation.

**Status of caller-owned size outputs:** Deferred. The Core operation requires
the caller to keep its destination in storage-write state. Vulkan query-pool
copy instead writes to a transfer destination, and querying current
acceleration storage size has a separate native feature gate. The private
compaction ticket reports its result directly from the query pool on the host.

**Reopen caller-owned outputs when:** The Core contract can express the caller's
explicit query-resolve destination access. Qualify the native query kinds
individually and prove nonzero-offset GPU output, explicit downstream ordering,
and structured rejection of unsupported output ranges and native query kinds.

### Vulkan sampler borders with nonidentity color mappings

**Status:** Deferred. Core Vulkan leaves sampling that combines an opaque-black
border with a nonidentity image-view mapping undefined. Fluxel does not enable
`VK_EXT_border_color_swizzle`. Shaders can pair independently bound views and
samplers across binding arrays, so bind-group creation cannot identify every
pair. Vulkan mapped views require a compatible sampler as documented in the
Core API and Vulkan design.

**Reopen when:** A caller needs this exact combination. Qualify the extension
and enabled feature or an explicit sampler mapping contract. Acceptance must
read back mapped floating-point and integer borders and verify that an
unsupported sampler route exposes an actionable capability fact.

### P4-AS-ARRAY-VK — Vulkan fixed acceleration-structure arrays

**Status:** Unavailable; the bounded reconstruction failed and temporary
capability/admission changes were withdrawn. The distinct-TLAS result was
`[miss, hit, miss, miss]`, not the required `[hit, miss, hit, miss]`.

**Reopen when:** A concrete implementation fix, new source evidence, or a
relevant device/driver change is available. Do not restart the same fixture
without a discriminating change.

**Acceptance:** Validate the exact artifact and layout route before native
creation; prove four distinct-element hit/miss results on a real GPU; reject
unsupported shapes before native calls; and prove referenced acceleration
structures remain alive through completion after caller handles are dropped.

### P4-MESH-BATCH — Vulkan enhanced mesh batch/count fixture

**Status:** The enhanced fixture remains incomplete after repeated hangs. The
bounded static review found no source-proven correction. Existing verified
direct/indirect/task mesh routes remain as-is; the added count/sentinel claims
are not supported.

**Reopen when:** New fixture or runtime evidence identifies a concrete cause,
or the relevant target device/runtime changes. Do not repeat an unchanged
hanging run.

**Acceptance:** One bounded fixture must cover zero and boundary counts,
nonzero offsets, sentinel preservation, invalid usage/ranges, GPU-produced
arguments/counts, and in-flight resource retention, with distinguishable
real-GPU output and focused regression checks.

### P6-VIDEO-SAMPLING — host-owned video source integration

**Status:** The opaque `VideoFrame` API and WebGPU external-texture wrapper are
implemented. RHI does not decode video or own source creation, frame
scheduling, color conversion, or source closure. Real-source tests are deferred
to integration with `fluxel-host` as requested.

**Acceptance:** On a real browser GPU, separately import a `VideoFrame` and an
`HTMLVideoElement`; bind each through one fully-bound fragment external-video
entry and compare sampled readback against known frames with a documented
color-conversion tolerance. Drop public frame and bind-group handles after
recording and prove source roots remain alive through queue completion. Verify
that successive imports are distinct snapshots, that closing a `VideoFrame`
requires re-import, and that `HTMLVideoElement` import/encode/submit respects
browser task lifetime. Cover source failure, device loss, and cancellation
without sampling a stale frame. Keep source and decoder ownership in the host
adapter.

## Evidence boundary

DX12 example 13 (`13_multithreaded_recording`) has inspected original Present
capture images at frames 0 and 8 on `881effa91e4b2ecc17724ad6645c1b0f7b33b65e`.
The fleet moved as expected. RenderDoc replay exported blank images. A timed
capture and discrete frame requests at 4, 40, and 90, with instrumentation
on and off, yielded no additional frame. Reopen visual coverage when an
updated or alternative capture tool can take a third distinct Present image
without activating the window. The independent native smoke and secondary
command GPU tests passed on the same candidate.

Configured Surface lease invalidation at `b5d569f` has Core contract tests,
one real WebGPU canvas-resize refusal/reconfigure test, and Rendering's named
DX12/WGL presentation/resize evidence. Vulkan replacement-creation failure
after old-swapchain retirement and Metal out-of-band drawable fact mismatch
remain source/build evidence only. Reopen those native fault paths when a
reproducible failure-injection harness or Apple execution target is selected;
acceptance must show `SurfaceOutdated` and no old-generation lease publication.
See [the scoped validation record](documents/verification.md#configured-surface-lease-facts-2026-11-04).

Metal currently has no Apple GPU execution or Surface evidence in this
repository. This is not a claim of runtime acceptance; compile and source
review results must remain labeled accordingly. A backend capability claim
requiring GPU or presentation behavior needs real Apple-target evidence.

## Closed scope decisions

- **P7-WEBGPU-SPLIT-STORE:** User-owned writable attachments with `StoreOp::Discard`
  are rejected before internal pass termination. The backend-owned dummy depth
  attachment is exempt and cleared after every split. On commit `5866f9f`, the
  Chrome 156 browser suite passed the split-store cases (5/5) and the GPU-count
  readback/query case (1/1). Supporting logs are retained locally and are not
  part of the published source tree. The source is
  published as `fluxel-rhi-webgpu` 0.1.1; 0.1.0 remains immutable and predates
  this fix. Chrome did not expose physical GPU/driver identity, so closure is
  browser-route correctness evidence, not hardware-specific acceptance.
- Stage 4's selected route set and Stage 5 attachment-only allocation intent
  are closed. Closure does not claim every format, backend, array shape, tuple,
  or a physical memory/performance benefit.
- The fixed, fully-bound compute WGSL DX12 storage-buffer and uniform-buffer
  routes cover constant selectors, direct workgroup-uniform selectors, and
  selectors read from a uniform binding in a reachable helper. A divergent
  selector requires nonuniform layout metadata and emits
  `NonUniformResourceIndex`. Runtime/partial arrays, dynamic offsets,
  non-compute stages, and mismatched shader/layout metadata remain unavailable
  on this WGSL route.
- DX12 storage-buffer admission rejects plain buffers, invalid native ranges,
  and wrong usage before reserving a descriptor table, even with the view
  heap exhausted. Native tests cover static and dynamic raw/structured views,
  distinct offsets in binding order, and access to a populated slot after a hole.
- DX12 texture descriptor array holes are covered by native descriptor checks
  for sampled type, view dimension, multisampling, and typed storage formats.
  GPU-based validation and readback cover fixed and short runtime arrays,
  accessed D2 sampled and D2/D2Array storage slots after holes, and recording
  retention after caller handles are dropped. The shaders access populated
  slots only.
- DX12 binding visibility is verified on selected WGSL and HLSL entries,
  including requests with populated PSO caches, inactive bindings, explicit
  float sample types, and an array's inclusive upper register. Single-program
  DXIL uses PSV metadata on vertex, fragment, compute, mesh, and task.
  Stripped compute DXIL executes with its explicit layout without DXC.
  DXR library admission checks the selected RDAT export and shader kind.
- DX12 `QueryKind::PipelineStatistics` returns direct-list interval totals.
  Separate raster and compute dispatch intervals passed GPU readback with
  work outside both intervals. Recording and resolve support reject the
  query on the dedicated compute lane.
- First-pass test-suite consolidation across the RHI crates is complete. The
  inventories and review record are in the local Temp archive; no backend
  capability change was part of that work.

### DX12 dual-source blending

WGSL `blend_src(0/1)`, HLSL, and stripped DXIL passed single-target
readback for both second-source alpha factors with independent RGB and alpha
equations. Support and creation reject missing or incomplete outputs,
extra color outputs, and incompatible target slots. A second-source factor
in a min/max equation is rejected before PSO creation. A separate min/max
equation without a second-source factor passed GPU readback.

## Deferred families, not active commitments

These are outside the current Core + DX12 delivery ledger. Reconsider them
only when their owner supplies the required semantics and a bounded workload:

- **DX12 stage-boundary statistics.** The native query produces interval
  totals. DX12 leaves Core's `PassStatistics` domain unavailable. Reopen
  when a native route can report each required stage boundary separately.
- **DX12 WGSL buffer array uniformity through helper parameters.** The compiler
  conservatively treats ordinary helper parameters as potentially divergent,
  including an argument derived from `workgroup_id`. The current path requires
  nonuniform layout metadata for this shape. A helper can use a uniform
  binding directly under an ordinary layout. Reopen with a shader consumer
  that needs parameter propagation and a compiler analysis that handles
  reachable calls, divergent control flow, and mixed uniform/divergent call
  sites. Verify layout admission, emitted HLSL, and GPU output.
- **DX12 DXR transitive binding visibility.** RDAT's per-function resources
  establish direct uses only. Reopen when the selected export's internal and
  external call graph can be qualified without requiring optional DXC reflection
  for precompiled libraries. Verify visibility across nested calls and reject
  unresolved resource dependencies before creating the native state object.
- Metal rasterization-rate maps.
- Graphics debugger capture controls. A RenderDoc capture session is a tool
  integration. Reconsider an opt-in backend hook only if a debugging workflow
  cannot use the existing tools or scoped interop.
- Vulkan local attachment reads or GLES framebuffer fetch. They require a
  RenderGraph tile-local access and ordering contract.
- Public shader compiler IR, allocation thresholds, automatic device-loss
  recovery policy, and actual display-timing feedback. Error correlation and
  DXGI HDR10 metadata are tracked in the active ledger.
- A public explicit device-destruction API beyond verified stop-admission and
  drain. Reopen only for a lifecycle need that existing RAII cannot express.
- Media decoding, source scheduling, color policy, and source closure beyond
  the native planar-resource work tracked by R04.
- A dynamic runtime backend dispatcher. Typed static backend selection remains
  the Core model.

### Core and DX12 conflict delivery ledger

The ledger covers 30 decisions, R01–R25 and N01–N05. R24 has five independent
workloads under the same parent decision. Design, implementation, verification
and deferral describe the next work on an item. A completed item must become
`IMPLEMENTED`, `LIMITED`, `UNSUPPORTED`, or `OUT_OF_SCOPE`, with its evidence
and exact rejection boundary recorded here. Each active item requires a Core
contract and ownership review before SPI and DX12 work, then a targeted
contract test and a GPU, presentation, or native admission test as applicable.
Work proceeds one feature group at a time, starting with adapter facts in D1.1.

Compare execution mechanisms primarily against `wgpu-hal` and native D3D12.
An operation used by `wgpu` or implemented in `wgpu-core` can also reveal a
missing primitive. For each candidate, identify the explicit operation,
capability query or observable execution result a caller needs. Check the
existing Core/SPI contract and DX12 route for an equivalent before opening
a gap. A present route lacking target evidence needs verification.
RenderGraph and Renderer choose resource states, dependencies, reuse and
logical retirement. RHI executes the supplied transitions, waits and signals,
retains native objects needed for issued work, and reports completion or
device loss. Frame pacing and recovery belong to Renderer and Host.

- **R01, LIMITED — pre-device surface compatibility probe.** Radeon 780M
  reports an attached output for a live window and unavailable output when
  the same window moves off-screen. The device-bound Surface observes the
  off-screen state and configures, acquires, and presents when the window
  returns. WARP reports no attached output and still presents through its own
  device-bound Surface. Tests reject foreign instance IDs, stale adapter
  ordinals, invalid HWNDs, and other platform tags. Native-code classification
  verifies explicit feature-level refusal separately from device removal
  and temporary unavailability.
  The hardware fixture exercises a second monitor when one is attached.
  Verify the physical hybrid route with render and display on different
  adapters, a stale factory after an actual topology change, and native
  feature-level refusal on an adapter that rejects level 11_0. Record exact
  probe hints and the subsequent live Surface configuration result.
- **R02, VERIFIED — error correlation and terminal device loss.** Radeon
  780M tests verify the original plan and absolute step across resumed
  submissions, the failed operation and lane where applicable, and the
  payloads issued by the current call. Injected failures after valid Direct
  and Compute signals preserve their native fence checkpoints and exact
  readback. A later unsealed suffix quarantines its Compute and sparse owners
  and fails its readback while the covered Direct checkpoint stays observable.
  Native device removal wakes pending waits with terminal `DeviceLost` and
  returns an unissued plan with its original step for diagnosis.
  Automatic renderer reconstruction is `OUT_OF_SCOPE`: Renderer and Host own
  graph rebuild, window lifecycle, and policy after a terminal device loss.
- **R03, VERIFIED — shared stop-admission and drain.** Native removal on
  Radeon 780M makes a surviving device clone reject encoders, submissions,
  and map leases. An encoder opened before removal rejects new readback
  recording, and an unsignaled private ticket and pending waiter report
  `DeviceLost`. An active map lease still unmaps and clears its ownership.
  The Direct and Compute retention tests drive retirement after their native
  fence reports removal and verify the exact issued owner stays retained after
  caller handles drop. Healthy queue tests verify owner release on completion.
  An explicit public close remains `OUT_OF_SCOPE` until a consumer demonstrates
  a lifecycle need that RAII cannot express. Immediate native release is never
  a valid implementation.
- **R04, VERIFIED — native planar textures.** Radeon 780M verifies NV12 and
  P010 plane footprints, padded and tightly packed copies, nonzero plane-local
  origins, distinct array layers, and exact storage-word readbacks. Staged
  initialization uploads luma then chroma. Typed WGSL loads and linear
  sampling return the expected plane values. Queries and operations reject
  short buffers, wrong aspects or formats, attachment and storage usage, and
  odd extents. The format capability fixture compares NV12 and P010
  independently to the native queries. Both formats are available on the
  verified Radeon and software adapters.
  Shared import verifies both-plane transitions, refusal of mismatched native
  metadata or external layouts, and ownership after the public handles drop.
  The consumer waits on the gated producer, reads both planes, and signals its
  returned native fence. A handoff uses one known state pair across both
  planes. Mixed-state handoffs need a producer workload and an agreed atomic
  transition batch ordered by one external fence. Sparse planar allocation
  needs a qualified native per-plane tiling and backing contract.
  Decoder ownership, color policy, scheduling, and media-source lifecycle
  remain with Host.
- **R05, UNSUPPORTED — direct MSAA resolve to a 3D slice.** DX12 resolve cannot
  represent that pair of shapes. A separately ordered 2D resolve followed by
  copy or compute may be introduced only with its own states, retention, cost,
  and GPU evidence.
- **R06, OUT_OF_SCOPE — public Naga IR.** Compiler IR remains private. It would
  create a versioned public compiler contract without an RHI consumer. Reopen
  only for a demonstrated cross-backend compiler-tool contract.
- **R07, VERIFIED REGISTER MAP / DEFERRED METADATA — explicit native bindings.**
  Radeon 780M tests execute HLSL and stripped DXIL with the same register
  number in b/t/u/s classes, independent spaces, fixed SRV arrays and a
  dynamic CBV. Swapping two assignments changes the expected output, keeps
  both layout maps inspectable and produces separate PSO cache entries.
  Covered span, overlap, completeness and runtime-start checks enforce
  explicit maps. DXIL library tests verify selected export and shader kind,
  and reject missing or ambiguous exports and missing or malformed RDAT.
  Full DXR call-graph visibility remains deferred. RDAT records direct
  uses; reopen with evidence for internal and cross-library callees.
  Explicit CBV byte-minimum validation remains deferred because PSV0 only
  proves register spans. Inference can read reflected size. Reopen with a
  reliable byte-minimum source for stripped DXIL and verify both valid
  artifacts and undersized explicit layouts.
- **R08, DEFERRED — WGSL subgroup identity, count, and barrier.** See the
  [subgroup shader admission record](#dx12-subgroup-shader-admission) for the
  verified wave operations, exact mapping requirements, and driver limitation.
- **R09, VERIFIED — WGSL F16 ABI in uniforms and immediates.** See the
  [native half-precision shader verification](#dx12-native-half-precision-shader-values)
  for the GPU checks, logical binding boundaries, and remaining device
  evidence.
- **R10, UNSUPPORTED — WGSL I16/U16.** Fluxel accepts standard WGSL and
  standardized WGSL extensions. It will not import a backend-specific shader
  language extension for these types. HLSL/DXIL and SPIR-V 16-bit integers
  have separate native feature gates. Reopen only after a standardized WGSL
  extension defines arithmetic, layout, validation, and target availability.
- **R11, UNSUPPORTED — WGSL 64-bit scalar routes.** Standard WGSL currently
  supplies no 64-bit integer or floating scalar route. HLSL/DXIL and SPIR-V
  have separate native feature gates. Reopen only after a standardized scalar
  route, frontend support, exact lowering, and boundary-value evidence exist.
  Do not add private WGSL syntax.
- **R12, VERIFIED — standard WGSL immediates.** The real-GPU evidence and
  the condition for reopening deferred native array work are recorded in
  [inline constants](#dx12-wgsl-inline-constants). The
  [Vulkan design](crates/vulkan/DESIGN.md) records the corresponding
  push-constant route. See the
  [WGSL variable declaration rules](https://www.w3.org/TR/2026/CRD-WGSL-20261106/#var-decls).
- **R13, DEFERRED — unrestricted WGSL pointer parameters.** The blocking
  condition is compiler/frontend and lowering support, rather than absence of
  a language extension. Current routes cannot preserve general address-space,
  aliasing, and offset semantics. Existing supported composite access remains
  available. Reopen with compiler validation and lowering tests.
- **R14, VERIFIED RASTER / DEFERRED PORTABLE MESH ID.** Radeon 780M readback
  verifies the rasterizer's primitive ordinal on direct and reordered
  indexed draws with WGSL, HLSL, and DXIL. Mesh support and creation reject
  the rasterizer-generated requirement. A portable mesh-produced ID remains
  deferred until a consumer specifies a distinct semantic because D3D12
  Mesh shaders must provide that value.
  The standard WGSL vertex and instance indices agree between the native
  Shader Model 6.8 and forced root-constant profiles. Tests cover aggregate
  input passed to a helper, primary and secondary draws, negative base
  vertex, distinct nonzero index and instance starts in indexed bundles,
  and GPU-counted draws with visible native or adjusted route facts.
- **DX12 draw index, DEFERRED — per-command ordinal.** Keep the device
  capability disabled. Standard WGSL has no draw-index builtin, and DXIL
  exposes no corresponding system value. ExecuteIndirect Tier 1.1 can
  increment a root constant within a call. Reopen with a standardized shader
  input and validation that proves the ordinal across a complete multi-draw
  operation, including offsets, native count clamping, and any batch splits.
  See the [WGSL builtin definitions](https://www.w3.org/TR/WGSL/#builtin-values)
  and the [D3D12 indirect specification](https://microsoft.github.io/DirectX-Specs/d3d/IndirectDrawing.html#incrementing-constant).
- **R15, VERIFIED NATIVE / DEFERRED PORTABLE — conservative depth.** Expose only modes whose early-depth,
  discard, depth-write, and side-effect observations are preserved. Force and
  Allow modes remain separate. Keep the compatibility WGSL Allow modes
  unavailable on DX12. The WGSL standard does not define these attributes,
  and DXC requires specific input interpolation for native conservative-depth
  outputs. Reopen a portable source route when a standard extension defines
  the modes and the frontend can prove equivalent depth and fragment inputs.
- **R16, UNSUPPORTED — triangle point fill.** Point-list topology is not an
  equivalent rendering mode. Reopen only for an explicitly specified lowering
  with coverage, reuse, and cost evidence.
- **R17, VERIFIED INTERVAL / DEFERRED BOUNDARY SAMPLES — query statistics.**
  Radeon 780M verifies the 11 native counters across separate and mixed
  draw/dispatch intervals on a Direct list. Resetting and rewriting one
  slot preserves the adjacent slot and the bytes surrounding a nonzero
  resolve offset. Dedicated Compute rejects this query kind.
  `PassStatistics` remains unavailable on DX12. Reopen when stage boundaries
  and their available fields can be sampled independently.
  Portable zero for an absent geometry stage remains unverified. The native
  counter can increment without a bound geometry shader on some adapters,
  while Core documents zero for absent stages. Reopen with a discrepant
  adapter and a scoped contract decision before changing counter semantics.
  See the [D3D12 native counter definition](https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ns-d3d12-d3d12_query_data_pipeline_statistics).
- **R18, VERIFIED — indexed BLAS refit.** Core records an explicit GPU copy
  into an opaque immutable snapshot. DX12 checks initialization at submission
  and requires the snapshot from the initial build for every refit. The graph
  supplies source state and ordering. Ordinary mutable indexed input remains
  available for builds. Reopen mutable-input refit only with an independently
  provable immutability contract. `index_snapshot_refit_gpu` verifies both index
  widths on one queue and with an explicit Graphics-to-Compute dependency. It
  overwrites the source indices, moves the captured triangle, drops the caller's
  resource handles before submit, and reads back the new hit. Submission rejects
  refit with a different snapshot. GPU timestamps bracket the 6- and 12-byte
  copies and their private resource transitions.
- **R19, VERIFIED — GPU-generated TLAS instances.** Core exposes the logical
  record layout, explicit pack, and its dispatch and byte costs. DX12 retains
  the typed BLAS table and uses a zero traversal mask for invalid records,
  or null instances when the table is empty. Refit preserves table nullness
  and instance count. Caller/Renderer orders producer, pack, build and trace.
  The `gpu_tlas_pack_gpu` fixture verifies two distinct BLAS selections,
  zero-mask and invalid-index exclusion, an empty table, and refit moving the
  second instance. It reads results after a same-queue sequence and after a
  Compute-to-Graphics ownership handoff and GPU wait in one packet. Both
  routes release caller handles before submission. Separate checks cover
  descriptor bounds, foreign and non-BLAS table entries, unbuilt BLAS,
  incompatible refit count or table nullness, and dispatch and byte costs.
- **R20, UNSUPPORTED — mesh point output.** The DX12 mesh route exposes line
  and triangle output. Reopen only with native support or a separately defined
  semantic and observable workload.
- **R21, UNSUPPORTED — FIFO-relaxed present mode.** DXGI interval zero may drop
  queued frames and cannot prove FIFO order. Reopen only with a route that
  proves ordering, late-frame behavior, and the tearing policy.
- **R22, LIMITED — opt-in HDR10 metadata.** Core tests verify payload and
  generation rejection before the backend and forwarding of clear after
  the output changes. A DX12 unit test verifies the native 28-byte layout.
  The active Radeon 780M output was SDR and verifies early rejection of
  HDR10 configuration and metadata writes. The positive branch requires
  an HDR-active Windows output. Verify native write and explicit clear,
  generation invalidation and automatic clear after resize, and clear after
  moving to an SDR output. Record DXGI acceptance separately from display
  delivery. Actual scanout timing is `OUT_OF_SCOPE` until a trustworthy
  timing source and visible-output evidence exist.
- **R23, VERIFIED HANDOFF / VERIFYING DISPLAY — damage rectangles.** Opt-in
  DX12 flip-sequential passes explicit damage rectangles to `Present1`.
  The caller owns incremental redraw and pixel history. Permanent Core and
  window tests cover invalid damage, first-present gating, and generation
  reset on RGBA8 FIFO and BGRA8 Immediate. The recovery test intercepts one
  `Present1` call and verifies that a subsequent painted full present
  restores partial updates.
  The historical desktop probe verified preserved pixels, overlapping
  updates, full redraw, and resize on both modes. The current candidate's
  pixel acceptance requires an unlocked SDR desktop and an unobscured
  background window for the fixture's desktop capture. Independent
  per-window capture can remove the occlusion requirement. Verify HDR
  combinations separately on an HDR-active output.
- **R24 — optional DX12 execution mechanisms.** Qualify each of the five
  shapes below independently. A bounded GPU workload can exercise a native
  mechanism. A shared Core operation also needs a meaningful caller contract.
- **R24a, VERIFIED BASE RATES / LIMITED ADDITIONAL RATES — variable-rate
  shading.** Radeon 780M readback verifies fine and coarse output with
  2× and 4× MSAA, plus fine output after 8× MSAA rejects coarse shading.
  Tier 2 covers fine-state reset, image unbinding, image Override inside and
  outside its extent, HLSL primitive rates, and Min, Max, and SUM combinations.
  Public capabilities are checked against OPTIONS6 and OPTIONS10, and
  malformed or foreign rate images reject before a subsequent valid draw.
  WARP verifies 2×4, 4×2, and 4×4 at one sample and 2×4 at 2× MSAA.
  The positive additional-rate matrix still needs a supporting physical GPU.
  Attachmentless passes have no fixed attachment sample count. Reopen that
  case once pipeline changes can qualify the active rate against a declared
  sample count. Mesh primitive rate
  requires a separate OPTIONS10 and shader-artifact admission check. Reopen
  that shape with a workload that needs mesh-generated rates. Secondary
  lists do not record their own rate state. Reopen if a caller needs that
  route and can qualify bundle inheritance and restoration.
- **R24b, LIMITED — sampler feedback.** Opaque MinMip and MipRegionUsed
  maps support explicit clear, paired UAV binding, state transitions, and
  decode. `sampler_feedback_gpu` verified both modes on Radeon Tier 1.0:
  clear and decode, HLSL 2D compute and fragment writes, precompiled DXIL
  2D-array compute writes to a selected layer, and recording retention after
  caller handles are dropped. Core tests verify the early shader-route gate.
  The enumerated hardware and software adapters expose Tier 1.0. Reopen
  adapter-specific verification when Tier 0.9 hardware or an adapter with
  no feedback support is available. Verify feedback readback with a full
  paired SRV and a clamp or wrap sampler on Tier 0.9, and structured domain
  and binding-layout refusal on the unsupported adapter. The sampler and SRV
  pairing restrictions are caller preconditions on the unsafe binding.
  DXR library bindings and
  arrays of feedback descriptors are deferred. Reopen with a concrete
  workload and native metadata validation for the corresponding layout,
  including descriptor range and stage checks. Layout inference requires a
  reliable source for the shader's feedback mode. WGSL has no standard
  sampler feedback operation.
- **R24c, VERIFIED — geometry and tessellation stages.** Core exposes
  native geometry and paired tessellation stages with explicit patch size
  or adjacency topology. DX12 HLSL and DXIL readback verified geometry
  amplification and distinct factor-one and factor-four patch output.
  `classic_raster_gpu` covers adjacency and the combined hull, domain, and
  geometry stages in ordinary and two-view stream PSOs. GPU readback checks
  a uniform-driven patch cull and per-stage color contributions in both
  views. Support and creation reject a CBV hidden from each consuming stage.
  Conservative rasterization with patch or
  non-triangle IA topology remains deferred. Reopen with debug-layer and
  coverage evidence for the native PSO/rasterizer combination. WGSL has no
  standard geometry or tessellation stages. The Microsoft Bézier sample
  supplies a tessellation reference.
  [SimpleBezierPC12](https://github.com/microsoft/Xbox-ATG-Samples/tree/ff629a6e4876e38fe8761ead116a0e53f634ca67/PCSamples/IntroGraphics/SimpleBezierPC12)
- **R24d, LIMITED — programmable sample positions.** The graphics encoder
  executes explicit sample patterns and validates pass and PSO counts. Tier 2
  hardware verified single-pixel and 2×2 edge coverage and full depth copy
  followed by native D32 MIN/MAX resolve in `sample_positions_gpu`. For
  D24S8 and D32S8, one-pixel and 2×2 patterns survived independent 4× depth
  and stencil plane copies, verified through separate raster tests. The
  Radeon 780M exposes no `MULTISAMPLE_RESOLVE` support on either combined
  format's depth plane or DSV format. Support and recording refuse the
  depth-plane resolve. Reopen on an adapter reporting support for the
  exact depth plane and verify distinguishable MIN/MAX readback. A physical
  Tier 1 adapter and absent-capability adapter still require native evidence.
  Verify 4× single-pixel coverage and 2×2 refusal on Tier 1, and absence of
  the sample-position domain on the unsupported adapter. Stencil resolve
  remains outside the depth-only API. Reopen with a consumer requiring
  stencil-plane reduction and a separate native admission contract.
  Depth AVERAGE is deferred. AMD Radeon 780M returned the minimum sample for
  mixed-sample D32 pixels after native copy, even with a clean debug-layer
  run. Reopen with a direct-vs-copied AVERAGE probe and an independent driver
  or corrected device result. The caller supplies depth pattern provenance
  and explicit dependencies.
  [Programmable sample positions](https://github.com/microsoft/DirectX-Specs/blob/ae2cc81d8f97df9ce8597e25d84405273f09d08c/d3d/ProgrammableSamplePositions.md)
- **R24e, VERIFIED — predication.** Native predicate commands validate and
  retain a caller-produced aligned 64-bit indirect buffer word. GPU readback
  verified both comparisons and reset, a snapshot after modifying the
  source, and distinct raster, dispatch and copy outcomes. Permanent GPU
  coverage verifies occlusion resolve as a producer, bundle inheritance,
  a shared predicate and indirect argument buffer, and refusal at an active
  native queue split on both lanes. Clearing the predicate permits the split
  and the following readback. The Radeon legacy probe exposes the domain.
  The enumerated WARP entries return a feature query error and expose no
  domain. An explicit successful selector result with `Supported = FALSE`
  remains unobserved. Repeat the capability fixture on such a runtime.
- **R25, VERIFIED SAME-ADAPTER PATH — native interop.** Scoped native
  recording and explicit shared allocation use static backend boundaries.
  Permanent tests verify wrong-device refusal, cross-process NT handle
  transfer of Core-created buffers, textures and release fences, and exact
  GPU readback after caller-owned resource handles are dropped. The import
  admission test verifies buffer, texture and fence refusal after native
  device removal. It also checks that a rejected nonzero committed offset
  closes the consumed handle.
  Add cross-adapter export only with a concrete consumer, explicit
  cross-adapter heap and fence semantics, and a two-adapter workload. A dynamic
  backend dispatcher is `OUT_OF_SCOPE`: it would weaken typed device identity
  and introduce runtime dispatch into the public RHI model.
- **N01, LIMITED — CPU-visible DX12 buffers.** Radeon 780M verifies the
  native DEFAULT, UPLOAD, READBACK, GPU_UPLOAD and CUSTOM allocation types,
  the CPU write lease and exact GPU copy/readback, and refusal of incompatible
  mapping modes and GPU write usage. On noncoherent UMA, CUSTOM matches the
  node's write-combined upload and write-back readback profiles. Both pool
  requests resolve to L0. The Microsoft Basic Render Driver separately verifies
  coherent UMA write-back upload in software. Shared-handle import and export
  of GPU upload heaps remain unsupported because D3D12 prohibits shared flags.
  Reuse the native-profile fixture on a cache-coherent physical UMA adapter
  for write-back upload, on a discrete adapter for L1 upload and device-local
  readback refusal, and on an adapter with OPTIONS16 GPU uploads unavailable
  for the capability refusal. On any admitted route, verify the native heap
  properties and exact GPU readback. A default heap remains unmappable on UMA.
- **N02, VERIFIED — safe completion-bound mapping.** See the
  [verified DX12 completion and readback scope](#dx12-upload-completion-and-texture-transfer-verification).
- **N03, VERIFIED — retryable DX12 partial submission.** The Radeon 780M
  accepts Direct and Compute prefixes with `CompletionRequest::None` and
  returns exact emergency checkpoints and readbacks for both lanes. Missing,
  wrong-native-lane, and pending checkpoint evidence rejects. Two executions
  of one plan resume only the Compute suffix and read the bytes written by
  their respective completed Direct prefixes. Clean fence exhaustion and a
  lease becoming stale after Core validation preserve the owning suffix.
  One-shot waits for untouched steps retain the original fence and value in
  the multi-queue diagnostic tail, and an independent Compute step can finish
  while the untouched wait's Direct producer is blocked. Faults injected after
  native cross-lane wait, one-shot wait, segmented command-list handoff,
  Compute signal, and Present yield `Indeterminate` without retryable work.
  See [the scoped verification recipe](documents/verification.md#compiled-execution-plans).
- **N04, DEFERRED — DX12 mesh multiview layer routing.** On AMD Radeon 780M
  with driver `32.0.31056.16`, a DXIL mesh dispatch with mask `0b1010`
  overwrote layer zero with view three's output. The failure reproduced
  with amplification, without amplification, and with an explicit zero
  `SV_RenderTargetArrayIndex` output. The corresponding WGSL vertex and
  fragment raster path placed both view IDs in the expected layers. The
  root cause remains open. Reopen with a new native repro, a fix, or a
  different target device. Before making the capability available, verify
  single and sparse masks, nonzero attachment layer bases, per-view output
  from mesh and fragment, and untouched disabled layers.
- **N05, DEFERRED — DX12 windowed mailbox.** On Radeon 780M driver
  `32.0.31056.16`, a 120 Hz desktop showed all 81 marked frames from a
  flip-discard swapchain using `Present(0, 0)` despite a backlog. A
  flip-sequential probe also used `Present(0, 0)`. Missing markers coincided
  with desktop capture losing samples, so those observations could not
  establish replacement. Flip-discard plus `DXGI_PRESENT_RESTART` also
  displayed every marker. Reopen with a new native path, device or driver,
  or an unambiguous trace. Require lossless display observation of replaced
  pending frames and a newer visible frame while tearing is disabled.

Renderer algorithms, frame pacing, host and decoder lifecycle, cache eviction,
and asset residency remain owned above RHI.
