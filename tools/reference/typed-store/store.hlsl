RWTexture3D<uint> output : register(u2);

[RootSignature("DescriptorTable(UAV(u0,numDescriptors=3))")]
[numthreads(4, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    // Only the first and last groups of the oversized dispatch write in bounds.
    bool last = id.z == 65535;
    uint3 position = uint3(id.xy, last ? 1u : id.z * 2u);
    output[position] = (last ? 0xc0000001u : 0xbf800001u) + id.x;
}
