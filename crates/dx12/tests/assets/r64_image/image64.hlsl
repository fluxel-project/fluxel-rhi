// Native R64Uint typed-UAV atomics for the DX12 hardware fixture.
//
// Regenerate with:
// dxc -T cs_6_6 -E main -Qstrip_debug -Qstrip_reflect -Fo image64.dxil image64.hlsl
// dxc -T cs_6_6 -E main -Qstrip_debug -Qstrip_reflect -Fo no_atomic.dxil no_atomic.hlsl
//
// The three dispatch lanes use add, unsigned min, and unsigned max in that
// order. Rust initializes and copies the typed image, while `old_values`
// captures the values returned by the three atomics.

RWTexture2D<uint64_t> target : register(u0);
RWByteAddressBuffer old_values : register(u1);

[numthreads(3, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint2 coord = uint2(id.x, 0);
    uint64_t old;
    switch (id.x) {
        case 0: InterlockedAdd(target[coord], uint64_t(5), old); break;
        case 1: InterlockedMin(target[coord], uint64_t(17), old); break;
        case 2: InterlockedMax(target[coord], uint64_t(1ull << 63), old); break;
    }
    old_values.Store2(id.x * 8, uint2(old, old >> 32));
}
