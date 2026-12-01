# Core Design

`fluxel-rhi-core` is the contract layer between a renderer that has already planned GPU work and a concrete GPU backend. It defines the portable object model, validates facts that can be checked without a driver, and presents one typed API for execution, surfaces, synchronization, and completion.

It is not a portable GPU implementation. DX12, Vulkan, GL, WebGPU, and Metal keep their native objects, API calls, threading rules, and feature limits in their own crates. Core makes those differences visible as capabilities and structured errors rather than flattening them into a false common denominator.

Core is designed first for RenderGraph and rendering-pipeline implementations.
It keeps the shared execution contract thin and low-cost, preserving native
capabilities and exposing execution facts needed for graph planning.
Application-level developer convenience is secondary to predictable execution
of already planned work.

## Position in the RHI

```text
RenderGraph / Renderer
  owns scheduling, hazards, transitions, frame policy, and retirement
                              |
                              v
                        fluxel-rhi-core
  typed API, validation, object provenance, execution protocol, completion
                              |
                              v
                          backend SPI
  associated native types and lowering traits implemented by each backend
                              |
                              v
             DX12 / Vulkan / GL family / WebGPU / Metal
```

The facade crate only selects and reexports concrete backends. Core does not perform runtime backend dispatch: `Device<B>`, `Buffer<B>`, `Texture<B>`, and encoders retain the backend type `B`, so hot paths use static dispatch and do not require a backend enum, `Any`, or downcasts.

## What Core owns

The public namespace, [`src/api/`](src/api/), contains the API a renderer uses:

- **Foundation and handles** define instances, adapters, devices, lanes, capabilities, errors, and typed wrappers for GPU objects.
- **Creation, resources, shaders, pipelines, and bindings** describe buffers, textures and views, layouts, shader artifacts, and pipeline construction.
- **Encoders and passes** express copies, transitions, raster and compute passes, query use, optional mesh/ray work, and capability-specific commands.
- **Submission and execution** represent the caller's ordered plan, native recording/issue protocol, partial-effect outcomes, and completion requests.
- **Surfaces, mapping, queries, and interop** expose presentation leases, asynchronous observations, and narrowly scoped backend-native access.

Core owns the common meaning of those operations and validates their portable preconditions. It does not own a window or canvas, render-graph construction, resource-use inference, hazard analysis, automatic transitions, frame pacing, or resource-retirement policy. Those are intentionally renderer or host responsibilities.

Classic raster extensions use a separate pipeline descriptor for geometry
and tessellation. Tessellation supplies the control and evaluation stages
together with the input patch size. Adjacency topology belongs to input
assembly. The opened device reports stage availability and the patch limit,
and stage visibility and synchronization use the same explicit stage names.

## Architecture inside the crate

```text
api/ facade methods
  validate typed descriptions, ownership, range and state preconditions
             |
             +--> Backend associated native object types
             |
             +--> backend/ lowering traits
                    resources | commands/passes | submission | completion
             |
             v
         backend-private native implementation
```

`api/` is public. `backend/` is `#[doc(hidden)]`, but is the implementation boundary consumed by backend crates. The split prevents native types such as COM interfaces, Vulkan handles, GL contexts, browser objects, and Objective-C objects from entering renderer-facing resource descriptions.

`Backend` in [`src/backend/foundation.rs`](src/backend/foundation.rs) assigns associated types for every native resource, encoder, surface image, completion point, and uncertainty record. A backend also chooses static adapters for optional domains such as compute, mesh, ray, raster extras, and memory observation. An unsupported domain uses the shared `Unavailable` adapter; backends do not implement a fake native route just to fail later.

`CommandBackend`, `RasterBackend`, and related traits in [`src/backend/operations.rs`](src/backend/operations.rs) lower validated portable commands. `DeferredBackend` and `CompletionBackend` in [`src/backend/submission.rs`](src/backend/submission.rs) own native submission and progress observation. Core supplies the public façade around those traits; the backend is responsible for native lifetime, synchronization, and unsafe invariants at the lowering boundary.

## Object provenance and lifecycle

Every opened device receives a `DeviceId`. Public resource wrappers retain that identity together with their backend type; plan lanes, submission indices, surface objects, and steps carry related identity. A `Buffer<B>` can never be passed to a `Device<C>` at compile time, and a `Buffer<B>` from a different `Device<B>` is rejected with `Error::WrongDevice` before a native call. Backends add their own slot/generation protection when native handle reuse makes it necessary.

The normal creation path is:

1. An `Instance<B>` enumerates adapters and opens one `Device<B>` with a required-feature request.
2. The backend returns its native device plus `DeviceCapabilities` measured for that exact device and enabled feature set.
3. `Device::from_native` derives aggregate facts and asserts that every advertised optional capability has a matching static lowering adapter.
4. API creation methods validate portable descriptions, invoke the resource SPI, and wrap the resulting native object with the device identity.

Capability values are facts about an opened device, not promises based only on a Cargo feature or backend name. They include native features, shader/artifact routes, binding shapes, and limits. `Error::Unsupported` means the selected route is absent; it is distinct from wrong-device, invalid-state/range, device-lost, and surface-lifecycle errors.

Adapter selection and diagnostic properties use the instance's adapter ID
namespace. A device opened through that instance retains the selected adapter
ID for diagnostics; resource provenance still uses its separate device ID.
Optional vendor, hardware model, driver version, and memory properties describe
the adapter. Device capabilities, including a reported subgroup width range,
come from the opened device.

Device requirements qualify a selected adapter for a workload without rewriting
the device's reported limits. Feature requirements describe device-wide facts.
Resource descriptors, shader stages, layouts, and individual commands still
have their own admission checks.

Plain creation does not guarantee initial readable bytes or texels. Staged
initialization records writes in the caller's encoder and takes effect in
GPU execution order. Partial writes initialize only the written regions.
Renderers initialize data before reading it, including after an attachment
discard or a change of aliased resource identity. Resource owners keep native
dependencies alive through recorded and submitted work.

Core cannot prove that a renderer's transition sequence is correct. It checks the declared operation shape and provenance, while the renderer keeps the graph-level resource state and hazard knowledge. This distinction allows a backend to preserve native state models without Core inventing a second one.

## Execution models and operation flow

The caller first compiles its resource and dependency decisions into a `SubmissionPlan<B>`. Each plan names lanes, ordered `StepId`s, step kinds, and predecessor waits. At execution start, Core checks plan ownership, lane membership, step order, and completion-request shape. It does not reorder steps, infer dependencies, add barriers, or turn waits into memory visibility.

```text
renderer builds SubmissionPlan + explicit transitions
                 |
                 v
Device::begin_execution(plan, completion)
                 |
                 +-- deferred backend: record native encoders, finish, submit
                 |
                 +-- immediate backend: issue each command on its context
                 |
                 v
Execution::finish() returns accepted prefix and completion evidence
                 |
                 v
renderer observes completion, then decides retirement
```

For deferred backends, `Execution` stores backend-native recordings and later hands one packet to `DeferredBackend::submit`. It never builds a portable CPU command stream for capture or replay. For immediate backends, notably GL, `ImmediateSession` validates a plan once and issues each operation in order on the current context thread. The two paths deliberately differ in when a native effect becomes irreversible, while preserving one public description of steps, errors, and completion.

`Execution::finish` is required even after a command error because an earlier prefix may already have native effects. Outcomes distinguish a clean rejection, an accepted/issued prefix, and an indeterminate native effect. Backends retain the native objects required by issued work until completion or a terminal outcome establishes their disposition. A completion observer reports progress; it neither waits implicitly nor authorizes renderer resource retirement.

Backends that report `completion_timeout` support bounding a single explicit
host wait. An expired wait gives the caller no new completion evidence, and
the same point remains available for later observation.

## Surface leases

`Surface::configuration()` exposes the successful configuration associated
with the current native generation. This snapshot also supplies the format
and extent that Core stamps on acquired image leases.

Core models an acquired presentable image as an exclusive native lease. Surface configuration publishes a new generation only after native configuration succeeds. At that point Core records the configured format and extent with the generation. A successful `Surface::acquire` rechecks the native generation after it obtains the native lease; only a match publishes a `SurfaceImage`. The image's `format()` and `extent()` are therefore facts from the successful configuration that minted that lease, not independently supplied caller metadata.

An error from `configure` does not replace Core's last successful facts. That is not a claim that the old native configuration remains usable: a backend whose failed attempt has already retired or unconfigured it must advance its native generation and reject acquisition as `Error::SurfaceOutdated`. A generation mismatch drops a newly acquired native lease and also returns `Error::SurfaceOutdated`.

Those facts allow a consumer to reject an incompatible render-target or viewport plan before native recording. They do not turn `SurfaceImage` into a `Texture` or `TextureView`, establish arbitrary attachment/usage compatibility, or prove a renderer/backend integration path. Backend-specific view creation, permitted surface usage, presentation, completion, and host resize/loss handling remain separate contracts.

`NativeImageLease` is the narrow backend contract for this rule. It combines generation validation, irreversible native handoff, and abandonment without making the host transfer ownership of its window or canvas. The host remains responsible for resize, visibility, foreground/background, and restoration; the platform adapter translates those events into surface operations.

Static HDR10 metadata is an explicit surface operation. Its write support is
queried against the current HDR10 configuration and output. Writes and clears
carry the configuration generation to the backend, and a successful
reconfiguration starts without metadata. Success reports backend acceptance.
The caller supplies content metadata and chooses when to update or clear it.

Opt-in preserved surface configuration admits explicit damage rectangles on a
`PresentBinding`. The caller fully initializes the new generation, then fully
rewrites the pixels inside its submitted damage rectangles and confines updates
to them. A binding with no damage presents the full image. The backend checks
generation and rectangle admission and performs the native present operation.
RenderGraph and Renderer choose damage, redraw, and any pixel history they use.

## Synchronization and observations

Explicit transitions and cross-lane waits are input to the plan. A wait orders execution only; it does not manufacture memory visibility or infer a missing barrier. Completion checkpoints, mapping, query publication, and CPU reads are separate operations with separate native evidence. This avoids treating a successful submit, process exit, or presentation call as proof that GPU work completed.

Devices that report acceleration queue ownership accept explicit
release/acquire barriers on an acceleration structure. Each operation covers
one allocation. The plan orders the matching pair and supplies transfers for
the BLAS dependencies it will traverse in the receiving family.

The external domain can create a shared resource and return its typed owner
and an independently owned export handle. Opening the handle does not order
GPU work or transfer resource state. The bridge supplies matching import
metadata, and the caller records state transitions and release/acquire
boundaries. Recorded work retains its native references through completion.

Explicit heap residency is an optional operation on an eligible `MemoryHeap`.
Making it resident synchronously adds a residency reference. Eviction releases
one reference and requires the caller to prove completion for all heap users
and order any later access. The renderer holds those proofs and schedules both
operations.
Backends that support explicit residency on CPU-visible heaps must keep map
leases and native residency changes mutually exclusive for the same physical
allocation. This constraint applies to every placed buffer on that heap.
Backends can separately expose the same residency references for a
`SparseAllocation`. Its references govern the physical backing memory, while
tile mappings still change only through explicit sparse operations.
Committed-resource residency qualifies a resource through the backend's
actual allocation provenance. The capability permits that query. A candidate
must own its memory to change its own residency reference.
The committed creation entry points request that ownership directly for
default buffers and textures.
Asynchronous residency produces host completion. A caller must observe
success before relying on the new reference for later work. A completion
point carries no queue-wait authority.
An explicit queue residency request returns a typed `ResidencyPoint` with
host observation and an encoder wait operation. Only an accepted residency
request can mint this point. The renderer places the wait and owns all
cross-lane dependencies and reference balancing.

`Device::stats()` is deliberately narrow: it counts successful Core requests and handoffs using atomic snapshots. It is neither a driver query nor a memory, residency, presentation, or profiling report.

Storage texture binding support qualifies one typed format, view dimension,
access and stage set by using the existing bind-group layout admission path.
Texture allocation support describes the resource from its descriptor. Shader
admission checks the exact atomic operation used by a particular shader route.

## Design constraints for new API

Add a shared operation only when it has one meaningful contract across actual consumers. Define its ownership, device identity, capability evidence, error path, and completion effect before adding backend lowering. Prefer Rust types, borrows, and exclusive leases to runtime checks. If an operation has no shared meaning, keep it optional or backend-specific instead of weakening the Core contract.
