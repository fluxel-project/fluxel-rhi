// dxc -T cs_6_0 -E main -Qstrip_debug -Fo native_f64.dxil native_f64.hlsl
// dxc -T cs_6_0 -E divide_exact -Qstrip_debug -Fo native_f64_divide.dxil native_f64.hlsl
RWByteAddressBuffer values : register(u0);

double load_double(uint offset) {
    uint2 bits = values.Load2(offset);
    return asdouble(bits.x, bits.y);
}

void store_double(uint offset, double value) {
    uint low, high;
    asuint(value, low, high);
    values.Store2(offset, uint2(low, high));
}

[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint row = 32 * id.x;
    double large = load_double(row);
    double small = load_double(row + 8);
    precise double sum = large + small;
    precise double recovered = sum - large;
    // 1 + 2^-30 is exactly representable as a double and rounds to one as a float.
    precise double product = small * asdouble(0x00400000u, 0x3ff00000u);
    store_double(row + 16, recovered);
    store_double(row + 24, product);
}

[numthreads(1, 1, 1)]
void divide_exact(uint3 id : SV_DispatchThreadID) {
    uint row = 32 * id.x;
    precise double quotient = load_double(row) / load_double(row + 8);
    store_double(row + 16, quotient);
}
