//! The DXBC container a D3D12 driver takes: a header with the validator's
//! digest, then parts named by four characters. A compute program has its
//! feature flags (SFI0), empty input and output signatures (ISG1, OSG1), the
//! state the runtime checks a pipeline against (PSV0) and the program (DXIL).

/// Shader kinds as DXIL numbers them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// A pixel shader.
    Pixel = 0,
    /// A vertex shader.
    Vertex = 1,
    /// A compute shader.
    Compute = 5,
    /// A mesh shader.
    Mesh = 13,
}

/// A resource the program binds, as PSV0 lists it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Binding {
    /// `PSVResourceType`: 1 sampler, 2 CBV, 3 SRV typed, 4 SRV raw, 5 SRV structured,
    /// 6 UAV typed, 7 UAV raw, 8 UAV structured.
    pub class: u32,
    /// Its register space.
    pub space: u32,
    /// Its first register.
    pub lower: u32,
    /// Its last register.
    pub upper: u32,
    /// `DXIL::ResourceKind`, such as 11 for a raw buffer.
    pub kind: u32,
    /// `PSVResourceFlags`.
    pub flags: u32,
}

/// What a compute container states about its program.
pub struct Compute {
    /// Thread group size.
    pub threads: [u32; 3],
    /// The lane counts the program needs, 0 and `u32::MAX` for any.
    pub wave: (u32, u32),
    /// The resources it binds.
    pub bindings: Vec<Binding>,
    /// SFI0 shader feature flags.
    pub features: u64,
}

const DXBC: &[u8; 4] = b"DXBC";
const DXIL: u32 = u32::from_le_bytes(*b"DXIL");

fn part(name: &[u8; 4], data: &[u8]) -> (u32, Vec<u8>) {
    (u32::from_le_bytes(*name), data.to_vec())
}

/// `PSVRuntimeInfo` version 3 and the tables after it, for a compute program.
fn psv0(compute: &Compute, entry: &str) -> Vec<u8> {
    let mut d = Vec::new();
    let word = |d: &mut Vec<u8>, value: u32| d.extend(value.to_le_bytes());
    word(&mut d, 52);
    // Info0: the stage union (16 bytes, unused for compute) and the wave range.
    d.extend([0u8; 16]);
    word(&mut d, compute.wave.0);
    word(&mut d, compute.wave.1);
    // Info1: stage, view ID use, a stage field, and no signature elements.
    d.extend([Kind::Compute as u8, 0, 0, 0]);
    d.extend([0u8; 8]);
    // Info2: thread counts.
    for count in compute.threads {
        word(&mut d, count);
    }
    // Info3: the entry name's offset in the string table, after its empty string.
    word(&mut d, 1);
    word(&mut d, u32::try_from(compute.bindings.len()).expect("few bindings"));
    if !compute.bindings.is_empty() {
        word(&mut d, 24);
        for b in &compute.bindings {
            for value in [b.class, b.space, b.lower, b.upper, b.kind, b.flags] {
                word(&mut d, value);
            }
        }
    }
    let mut strings = vec![0u8];
    strings.extend(entry.bytes());
    strings.push(0);
    strings.resize(strings.len().next_multiple_of(4), 0);
    word(&mut d, u32::try_from(strings.len()).expect("a short table"));
    d.extend(strings);
    // No semantic indices.
    word(&mut d, 0);
    d
}

/// An empty input or output signature: no elements, at offset 8.
fn empty_signature() -> Vec<u8> {
    [0u32, 8].iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// The DXIL part: the program header (kind, shader model, size in words),
/// the bitcode header (magic, DXIL version, offset, size) and the bitcode.
fn dxil(kind: Kind, model: (u32, u32), version: (u32, u32), bitcode: &[u8]) -> Vec<u8> {
    let mut d = Vec::new();
    let total = 24 + bitcode.len().next_multiple_of(4);
    let word = |d: &mut Vec<u8>, value: u32| d.extend(value.to_le_bytes());
    word(&mut d, (kind as u32) << 16 | model.0 << 4 | model.1);
    word(&mut d, u32::try_from(total / 4).expect("a program under 16 GiB"));
    word(&mut d, DXIL);
    word(&mut d, version.0 << 8 | version.1);
    word(&mut d, 16);
    word(&mut d, u32::try_from(bitcode.len()).expect("a program under 4 GiB"));
    d.extend(bitcode);
    d.resize(total, 0);
    d
}

/// A compute container around `bitcode`, its digest left for the validator.
#[must_use]
pub fn compute(bitcode: &[u8], model: (u32, u32), compute: &Compute, entry: &str) -> Vec<u8> {
    let parts = [
        part(b"SFI0", &compute.features.to_le_bytes()),
        part(b"ISG1", &empty_signature()),
        part(b"OSG1", &empty_signature()),
        part(b"PSV0", &psv0(compute, entry)),
        part(b"DXIL", &dxil(Kind::Compute, model, model, bitcode)),
    ];
    assemble(&parts)
}

fn assemble(parts: &[(u32, Vec<u8>)]) -> Vec<u8> {
    let header = 32 + 4 * parts.len();
    let mut offsets = Vec::new();
    let mut at = header;
    for (_, data) in parts {
        offsets.push(at);
        at += 8 + data.len();
    }
    let mut out = Vec::with_capacity(at);
    out.extend(DXBC);
    out.extend([0u8; 16]);
    out.extend(1u16.to_le_bytes());
    out.extend(0u16.to_le_bytes());
    out.extend(u32::try_from(at).expect("a container under 4 GiB").to_le_bytes());
    out.extend(u32::try_from(parts.len()).expect("few parts").to_le_bytes());
    for offset in offsets {
        out.extend(u32::try_from(offset).expect("a container under 4 GiB").to_le_bytes());
    }
    for (name, data) in parts {
        out.extend(name.to_le_bytes());
        out.extend(u32::try_from(data.len()).expect("a part under 4 GiB").to_le_bytes());
        out.extend(data);
    }
    out
}

#[cfg(test)]
#[path = "tests/container.rs"]
mod tests;
