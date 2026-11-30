// dxc -T cs_6_0 -E main -Qstrip_debug -Fo native_int64.dxil native_int64.hlsl
struct WideValues {
    int64_t signed_left;
    int64_t signed_right;
    uint64_t unsigned_left;
    uint64_t unsigned_right;
};

RWStructuredBuffer<WideValues> values : register(u0);
RWByteAddressBuffer report : register(u1);

[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    WideValues row = values[id.x];
    int64_t signed_sum = row.signed_left + row.signed_right;
    uint64_t unsigned_sum = row.unsigned_left + row.unsigned_right;
    row.signed_left = signed_sum >> 5;
    row.unsigned_left = unsigned_sum ^ (row.unsigned_left >> 33);
    values[id.x] = row;
    report.Store2(id.x * 8, uint2(uint(signed_sum < 0), uint(row.unsigned_left >> 32)));
}
