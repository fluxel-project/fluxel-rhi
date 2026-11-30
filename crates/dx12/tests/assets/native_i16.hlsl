// dxc -T cs_6_2 -E main -enable-16bit-types -Qstrip_debug -Fo native_i16.dxil native_i16.hlsl
struct PackedValues {
    int16_t signed_left;
    uint16_t unsigned_left;
    int16_t signed_right;
    uint16_t unsigned_right;
};

RWStructuredBuffer<PackedValues> values : register(u0);
RWByteAddressBuffer raw : register(u1);

[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    PackedValues entry = values[id.x];
    int16_t signed_sum = int16_t(entry.signed_left + entry.signed_right);
    uint16_t unsigned_sum = uint16_t(entry.unsigned_left + entry.unsigned_right);
    entry.signed_left = signed_sum;
    entry.unsigned_left = unsigned_sum;
    values[id.x] = entry;

    uint offset = 12 * id.x;
    int16_t raw_signed = raw.Load<int16_t>(offset);
    uint16_t raw_unsigned = raw.Load<uint16_t>(offset + 2);
    raw.Store<int16_t>(offset + 6, int16_t(raw_signed + (signed_sum >> 1)));
    raw.Store<uint16_t>(offset + 8, uint16_t(raw_unsigned + unsigned_sum));
}
