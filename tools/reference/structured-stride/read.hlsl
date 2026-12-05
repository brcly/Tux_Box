StructuredBuffer<uint4> inputData : register(t2);
RWStructuredBuffer<uint> result : register(u0);

[RootSignature("DescriptorTable(SRV(t2,numDescriptors=1)),DescriptorTable(UAV(u0,numDescriptors=1))")]
[numthreads(4, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.z == 0 || id.z == 65535)
        result[(id.z == 0 ? 0 : 4) + id.x] = inputData[id.x].x;
}
