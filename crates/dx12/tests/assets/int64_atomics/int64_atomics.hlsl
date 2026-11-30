// Shader Model 6.6 native 64-bit atomic conformance workload.
// Compile once for each DOMAIN_* define. Every dispatch has eleven lanes:
// add, signed min, signed max, unsigned min, unsigned max, and, or, xor,
// exchange, compare-exchange success, compare-exchange failure.
//
// dxc -T cs_6_6 -E main -D DOMAIN_RAW=1 -Qstrip_debug -Qstrip_reflect -Fo raw.dxil int64_atomics.hlsl
// dxc -T cs_6_6 -E main -D DOMAIN_STRUCTURED=1 -Qstrip_debug -Qstrip_reflect -Fo structured.dxil int64_atomics.hlsl
// dxc -T cs_6_6 -E main -D DOMAIN_GROUPSHARED=1 -Qstrip_debug -Qstrip_reflect -Fo groupshared.dxil int64_atomics.hlsl

#if defined(DOMAIN_RAW)
RWByteAddressBuffer target : register(u0);
#elif defined(DOMAIN_STRUCTURED)
struct Target { int64_t signed_value; uint64_t unsigned_value; };
RWStructuredBuffer<Target> target : register(u0);
#elif defined(DOMAIN_GROUPSHARED)
groupshared int64_t group_signed[11];
groupshared uint64_t group_unsigned[11];
#else
#error Define exactly one DOMAIN_RAW, DOMAIN_STRUCTURED, or DOMAIN_GROUPSHARED.
#endif

// Raw u1 has one 64-bit old value per lane. The groupshared variant appends
// one 64-bit final value per lane at byte offset 88.
RWByteAddressBuffer results : register(u1);

static const uint64_t ADD_INITIAL = 40ull;
static const int64_t SIGNED_MIN_INITIAL = -4ll;
static const int64_t SIGNED_MAX_INITIAL = -7ll;
static const uint64_t UNSIGNED_MIN_INITIAL = 0x8000000000000009ull;
static const uint64_t UNSIGNED_MAX_INITIAL = 0x8000000000000000ull;
static const uint64_t AND_INITIAL = 0xf0f0f0f0f0f0f0f0ull;
static const uint64_t OR_INITIAL = 0x0101010101010101ull;
static const uint64_t XOR_INITIAL = 0xff00ff00ff00ff00ull;
static const uint64_t EXCHANGE_INITIAL = 0x1111111111111111ull;
static const uint64_t CAS_SUCCESS_INITIAL = 0x000000000000cafeull;
static const uint64_t CAS_FAILURE_INITIAL = 0x000000000000cafeull;

void store64(uint byte_offset, uint64_t value) { results.Store2(byte_offset, uint2(value, value >> 32)); }
int64_t signed_initial(uint lane) { return lane == 1 ? SIGNED_MIN_INITIAL : SIGNED_MAX_INITIAL; }
uint64_t unsigned_initial(uint lane) {
    switch (lane) {
        case 0: return ADD_INITIAL; case 3: return UNSIGNED_MIN_INITIAL;
        case 4: return UNSIGNED_MAX_INITIAL; case 5: return AND_INITIAL;
        case 6: return OR_INITIAL; case 7: return XOR_INITIAL;
        case 8: return EXCHANGE_INITIAL; case 9: return CAS_SUCCESS_INITIAL;
        default: return CAS_FAILURE_INITIAL;
    }
}

#if defined(DOMAIN_RAW)
void execute_raw(uint lane, out uint64_t old) {
    uint signed_offset = lane * 16u;
    uint unsigned_offset = signed_offset + 8u;
    switch (lane) {
        case 0: target.InterlockedAdd64(unsigned_offset, 5ull, old); break;
        case 1: target.InterlockedMin64(signed_offset, -9ll, old); break;
        case 2: target.InterlockedMax64(signed_offset, 12ll, old); break;
        case 3: target.InterlockedMin64(unsigned_offset, 4ull, old); break;
        case 4: target.InterlockedMax64(unsigned_offset, 0xf000000000000000ull, old); break;
        case 5: target.InterlockedAnd64(unsigned_offset, 0x0ff00ff00ff00ff0ull, old); break;
        case 6: target.InterlockedOr64(unsigned_offset, 0x1010101010101010ull, old); break;
        case 7: target.InterlockedXor64(unsigned_offset, 0x00ff00ff00ff00ffull, old); break;
        case 8: target.InterlockedExchange64(unsigned_offset, 0xdeadbeefdeadbeefull, old); break;
        case 9: target.InterlockedCompareExchange64(unsigned_offset, CAS_SUCCESS_INITIAL, 0x000000000000beefull, old); break;
        default: target.InterlockedCompareExchange64(unsigned_offset, 0x000000000000abcdull, 0x000000000000beefull, old); break;
    }
}
#elif defined(DOMAIN_STRUCTURED)
void execute_typed(uint lane, out uint64_t old) {
    switch (lane) {
        case 0: InterlockedAdd(target[lane].unsigned_value, 5ull, old); break;
        case 1: { int64_t signed_old; InterlockedMin(target[lane].signed_value, -9ll, signed_old); old = (uint64_t)signed_old; break; }
        case 2: { int64_t signed_old; InterlockedMax(target[lane].signed_value, 12ll, signed_old); old = (uint64_t)signed_old; break; }
        case 3: InterlockedMin(target[lane].unsigned_value, 4ull, old); break;
        case 4: InterlockedMax(target[lane].unsigned_value, 0xf000000000000000ull, old); break;
        case 5: InterlockedAnd(target[lane].unsigned_value, 0x0ff00ff00ff00ff0ull, old); break;
        case 6: InterlockedOr(target[lane].unsigned_value, 0x1010101010101010ull, old); break;
        case 7: InterlockedXor(target[lane].unsigned_value, 0x00ff00ff00ff00ffull, old); break;
        case 8: InterlockedExchange(target[lane].unsigned_value, 0xdeadbeefdeadbeefull, old); break;
        case 9: InterlockedCompareExchange(target[lane].unsigned_value, CAS_SUCCESS_INITIAL, 0x000000000000beefull, old); break;
        default: InterlockedCompareExchange(target[lane].unsigned_value, 0x000000000000abcdull, 0x000000000000beefull, old); break;
    }
}
#endif

#if defined(DOMAIN_GROUPSHARED)
void initialize_group(uint lane) { group_signed[lane] = signed_initial(lane); group_unsigned[lane] = unsigned_initial(lane); }
void execute_group(uint lane, out uint64_t old) {
    switch (lane) {
        case 0: InterlockedAdd(group_unsigned[lane], 5ull, old); break;
        case 1: { int64_t signed_old; InterlockedMin(group_signed[lane], -9ll, signed_old); old = (uint64_t)signed_old; break; }
        case 2: { int64_t signed_old; InterlockedMax(group_signed[lane], 12ll, signed_old); old = (uint64_t)signed_old; break; }
        case 3: InterlockedMin(group_unsigned[lane], 4ull, old); break;
        case 4: InterlockedMax(group_unsigned[lane], 0xf000000000000000ull, old); break;
        case 5: InterlockedAnd(group_unsigned[lane], 0x0ff00ff00ff00ff0ull, old); break;
        case 6: InterlockedOr(group_unsigned[lane], 0x1010101010101010ull, old); break;
        case 7: InterlockedXor(group_unsigned[lane], 0x00ff00ff00ff00ffull, old); break;
        case 8: InterlockedExchange(group_unsigned[lane], 0xdeadbeefdeadbeefull, old); break;
        case 9: InterlockedCompareExchange(group_unsigned[lane], CAS_SUCCESS_INITIAL, 0x000000000000beefull, old); break;
        default: InterlockedCompareExchange(group_unsigned[lane], 0x000000000000abcdull, 0x000000000000beefull, old); break;
    }
}
uint64_t group_final(uint lane) { return (lane == 1 || lane == 2) ? (uint64_t)group_signed[lane] : group_unsigned[lane]; }
#endif

[numthreads(11, 1, 1)]
void main(uint3 id : SV_DispatchThreadID, uint group_lane : SV_GroupIndex) {
#if defined(DOMAIN_RAW)
    uint64_t old; execute_raw(id.x, old); store64(id.x * 8u, old);
#elif defined(DOMAIN_STRUCTURED)
    uint64_t old; execute_typed(id.x, old); store64(id.x * 8u, old);
#else
    initialize_group(group_lane);
    GroupMemoryBarrierWithGroupSync();
    uint64_t old; execute_group(group_lane, old);
    GroupMemoryBarrierWithGroupSync();
    store64(group_lane * 8u, old);
    store64(88u + group_lane * 8u, group_final(group_lane));
#endif
}
