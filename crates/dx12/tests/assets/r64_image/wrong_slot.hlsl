// Deliberately puts the R64Uint atomic operation in u2 instead of u0.
//
// This retains a global typed-resource Int64 atomic marker while u0 only has
// an ordinary typed-UAV load. It proves that the DX12 gate requires per-slot
// PSV0 metadata rather than accepting any shader with the global SFI0 flag.
// Regenerate with:
// dxc -T cs_6_6 -E main -Qstrip_debug -Qstrip_reflect -Fo wrong_slot.dxil wrong_slot.hlsl

RWTexture2D<uint64_t> declared_target : register(u0);
RWByteAddressBuffer output : register(u1);
RWTexture2D<uint64_t> atomic_target : register(u2);

[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint64_t declared_value = declared_target[uint2(0, 0)];
    uint64_t old;
    InterlockedAdd(atomic_target[uint2(0, 0)], uint64_t(1), old);
    output.Store2(0, uint2(declared_value, declared_value >> 32));
}
