// Cross-workgroup publication via a globallycoherent raw UAV.
//
// The dispatch has 64 workgroups of one thread. Each group publishes a
// unique marker, executes a device barrier, then takes one ticket from the
// shared counter. The group that receives ticket 63 is necessarily after all
// other publications. It executes a second device barrier and snapshots all
// markers to the ordinary output UAV. No group polls or waits for another
// group's progress.
//
// Regenerate with:
// dxc -T cs_6_0 -E main -Qstrip_debug -Qstrip_reflect -Fo publish.dxil publish.hlsl
//
// Keep the generated DXIL qualifier/barrier proof when regenerating:
// dxc -dumpbin publish.dxil
// Its !dx.resources entry for u0 has the globally-coherent flag (`i1 true`),
// while u1 is `i1 false`; main contains two `dx.op.barrier(..., i32 2)` calls.

#define GROUPS 64u
#define COUNTER_OFFSET 0u
#define SEED_OFFSET 4u
#define MARKER_OFFSET 8u
#define RESULT_WINNER_OFFSET 0u
#define RESULT_TICKET_OFFSET 4u
#define RESULT_MARKERS_OFFSET 8u
#define RESULT_COUNTER_OFFSET 264u
#define RESULT_SEED_OFFSET 268u

globallycoherent RWByteAddressBuffer published : register(u0);
RWByteAddressBuffer result : register(u1);

[numthreads(1, 1, 1)]
void main(uint3 group : SV_GroupID) {
    const uint index = group.x;
    const uint seed = published.Load(SEED_OFFSET);
    published.Store(MARKER_OFFSET + index * 4u,
                    seed ^ (0x9e3779b9u * (index + 1u)));
    DeviceMemoryBarrier();

    uint ticket;
    published.InterlockedAdd(COUNTER_OFFSET, 1u, ticket);
    if (ticket == GROUPS - 1u) {
        DeviceMemoryBarrier();
        for (uint marker = 0u; marker < GROUPS; ++marker) {
            result.Store(RESULT_MARKERS_OFFSET + marker * 4u,
                         published.Load(MARKER_OFFSET + marker * 4u));
        }
        result.Store(RESULT_TICKET_OFFSET, ticket);
        result.Store(RESULT_COUNTER_OFFSET, published.Load(COUNTER_OFFSET));
        result.Store(RESULT_WINNER_OFFSET, index);
        result.Store(RESULT_SEED_OFFSET, seed);
    }
}
