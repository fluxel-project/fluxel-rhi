// Native image-atomic matrix for the DX12 hardware fixture.
//
// Compile once as unsigned and once with SIGNED_TEXTURE=1.  One invocation
// operates on each x coordinate and records the value observed before the
// atomic operation. The Rust fixture initializes and copies the texture, so
// the source has no hidden setup dependency.
//
// dxc -T cs_6_0 -E main -Qstrip_debug -Qstrip_reflect -Fo native_uint.dxil native_matrix.hlsl
// dxc -T cs_6_0 -E main -D SIGNED_TEXTURE=1 -Qstrip_debug -Qstrip_reflect -Fo native_sint.dxil native_matrix.hlsl

#if SIGNED_TEXTURE
RWTexture2D<int> target : register(u0);
#define VALUE int
#define AS_UINT asuint
#define MIN_VALUE -25
#define MAX_VALUE -10
#define BIT_AND asint(0x0ff00ff0)
#define BIT_OR asint(0xf000f000)
#define BIT_XOR asint(0xffff0000)
#define EXCHANGE_VALUE -99
#define CAS_SUCCESS_VALUE -77
#define CAS_FAILURE_VALUE -88
#else
RWTexture2D<uint> target : register(u0);
#define VALUE uint
#define AS_UINT identity
#define MIN_VALUE 15
#define MAX_VALUE 40
#define BIT_AND 0x0ff00ff0
#define BIT_OR 0x00ff00ff
#define BIT_XOR 0xffff0000
#define EXCHANGE_VALUE 99
#define CAS_SUCCESS_VALUE 77
#define CAS_FAILURE_VALUE 88
uint identity(uint value) { return value; }
#endif

RWByteAddressBuffer old_values : register(u1);

[numthreads(9, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint index = id.x;
    uint2 coord = uint2(index, 0);
    VALUE old;

    switch (index) {
        case 0: InterlockedAdd(target[coord], VALUE(5), old); break;
        case 1: InterlockedMin(target[coord], MIN_VALUE, old); break;
        case 2: InterlockedMax(target[coord], MAX_VALUE, old); break;
        case 3: InterlockedAnd(target[coord], BIT_AND, old); break;
        case 4: InterlockedOr(target[coord], BIT_OR, old); break;
        case 5: InterlockedXor(target[coord], BIT_XOR, old); break;
        case 6: InterlockedExchange(target[coord], EXCHANGE_VALUE, old); break;
        case 7: InterlockedCompareExchange(target[coord], VALUE(7), CAS_SUCCESS_VALUE, old); break;
        case 8: InterlockedCompareExchange(target[coord], VALUE(8), CAS_FAILURE_VALUE, old); break;
    }
    old_values.Store(index * 4, AS_UINT(old));
}
