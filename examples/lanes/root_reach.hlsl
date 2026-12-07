// A root SRV has no size: the program reads the word at the view and one past
// the 4 MiB boundary that follows it.
ByteAddressBuffer source : register(t0);
RWByteAddressBuffer output : register(u0);

[numthreads(1, 1, 1)]
void main() {
    output.Store2(0, uint2(source.Load(0), source.Load(0x200)));
}
