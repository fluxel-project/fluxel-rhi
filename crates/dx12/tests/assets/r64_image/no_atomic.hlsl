// Same register layout as image64.hlsl but without a 64-bit atomic operation.
// This keeps `target` in the typed-UAV table while omitting the atomic PSV0
// usage metadata required by the Fluxel R64Uint route.

RWTexture2D<uint64_t> target : register(u0);
RWByteAddressBuffer output : register(u1);

[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint64_t value = target[uint2(0, 0)];
    output.Store2(0, uint2(value, value >> 32));
}
