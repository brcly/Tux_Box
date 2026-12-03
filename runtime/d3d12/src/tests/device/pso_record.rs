//! The record formats a replay reads back. `pso_replay_guest.cpp` decodes
//! `layout.bin` and `so.bin` field by field, so these tests pin the order and
//! width of those fields as well as the values.

use super::*;
use windows::Win32::Graphics::Direct3D12::{
    D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, D3D12_INPUT_ELEMENT_DESC, D3D12_SO_DECLARATION_ENTRY,
};
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32G32B32_FLOAT;
use windows::core::PCSTR;

struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, at: 0 }
    }

    fn u32(&mut self) -> u32 {
        let value = u32::from_le_bytes(self.bytes[self.at..self.at + 4].try_into().unwrap());
        self.at += 4;
        value
    }

    fn u8(&mut self) -> u8 {
        let value = self.bytes[self.at];
        self.at += 1;
        value
    }

    fn name(&mut self) -> &'a [u8] {
        let length = self.u32() as usize;
        let name = &self.bytes[self.at..self.at + length];
        self.at += length;
        name
    }
}

fn element(name: &'static std::ffi::CStr, index: u32, slot: u32, offset: u32) -> D3D12_INPUT_ELEMENT_DESC {
    D3D12_INPUT_ELEMENT_DESC {
        SemanticName: PCSTR(name.as_ptr().cast()),
        SemanticIndex: index,
        Format: DXGI_FORMAT_R32G32B32_FLOAT,
        InputSlot: slot,
        AlignedByteOffset: offset,
        InputSlotClass: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
        InstanceDataStepRate: 0,
    }
}

#[test]
fn a_layout_record_keeps_every_field_the_device_reads() {
    let elements = [element(c"POSITION", 0, 0, 0), element(c"TEXCOORD", 1, 1, 12)];
    let layout = D3D12_INPUT_LAYOUT_DESC { pInputElementDescs: elements.as_ptr(), NumElements: elements.len() as u32 };
    let bytes = encode_layout(&layout);
    let mut reader = Reader::new(&bytes);
    assert_eq!(reader.u32(), 2);
    for (expected, name) in elements.iter().zip([&b"POSITION"[..], &b"TEXCOORD"[..]]) {
        assert_eq!(reader.name(), name);
        assert_eq!(reader.u32(), expected.SemanticIndex);
        assert_eq!(reader.u32(), expected.Format.0 as u32);
        assert_eq!(reader.u32(), expected.InputSlot);
        assert_eq!(reader.u32(), expected.AlignedByteOffset);
        assert_eq!(reader.u32(), expected.InputSlotClass.0 as u32);
        assert_eq!(reader.u32(), expected.InstanceDataStepRate);
    }
    assert_eq!(reader.at, bytes.len());
}

#[test]
fn a_stream_output_record_keeps_the_names_and_strides() {
    let declarations = [D3D12_SO_DECLARATION_ENTRY {
        Stream: 0,
        SemanticName: PCSTR(c"SV_POSITION".as_ptr().cast()),
        SemanticIndex: 0,
        StartComponent: 0,
        ComponentCount: 4,
        OutputSlot: 0,
    }];
    let strides = [16u32];
    let output = D3D12_STREAM_OUTPUT_DESC {
        pSODeclaration: declarations.as_ptr(),
        NumEntries: 1,
        pBufferStrides: strides.as_ptr(),
        NumStrides: 1,
        RasterizedStream: 0,
    };
    let bytes = encode_stream_output(&output);
    let mut reader = Reader::new(&bytes);
    assert_eq!(reader.u32(), 1);
    assert_eq!(reader.u32(), 0);
    assert_eq!(reader.name(), b"SV_POSITION");
    assert_eq!(reader.u32(), 0);
    assert_eq!([reader.u8(), reader.u8(), reader.u8()], [0, 4, 0]);
    assert_eq!(reader.u32(), 1);
    assert_eq!(reader.u32(), 16);
    assert_eq!(reader.at, bytes.len());
}

#[test]
#[cfg_attr(miri, ignore = "calls BCryptHash, which Miri cannot emulate")]
fn a_name_ignores_the_addresses_its_stream_holds() {
    let code = b"translated";
    let mut first = vec![0u8; 64];
    let mut second = first.clone();
    first[8..16].copy_from_slice(&0x1234_5678usize.to_le_bytes());
    second[8..16].copy_from_slice(&0xdead_beefusize.to_le_bytes());
    let stages = [(0usize, 8usize, &code[..])];
    assert_eq!(
        fingerprint(&first, &stages, &[8]),
        fingerprint(&second, &stages, &[8]),
        "two runs that record one pipeline must share its record"
    );
    let other = b"different";
    assert_ne!(
        fingerprint(&first, &stages, &[8]),
        fingerprint(&first, &[(0, 8, &other[..])], &[8]),
        "a changed shader must get its own record"
    );
}

/// A record folder of a known size, with a known age.
fn written(directory: &std::path::Path, name: &str, bytes: usize, age: u64) -> std::path::PathBuf {
    let folder = directory.join(name);
    std::fs::create_dir_all(&folder).unwrap();
    std::fs::write(folder.join("recipe.txt"), vec![b'x'; bytes]).unwrap();
    std::fs::File::options()
        .write(true)
        .open(folder.join("recipe.txt"))
        .unwrap()
        .set_times(
            std::fs::FileTimes::new()
                .set_modified(std::time::SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(age)),
        )
        .unwrap();
    folder
}

#[test]
#[cfg_attr(miri, ignore = "calls CreateFileW, which Miri cannot emulate")]
fn a_folder_over_its_budget_keeps_the_newest_records() {
    let temp = std::env::temp_dir().join(format!("pso-trim-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&temp);
    std::fs::create_dir_all(&temp).unwrap();
    let oldest = written(&temp, "oldest", 400, 1_000);
    let middle = written(&temp, "middle", 400, 2_000);
    let newest = written(&temp, "newest", 400, 3_000);
    // 900 of the 1,200 bytes are kept: the two newest records.
    super::trim_to(&temp, 1_000);
    assert!(!oldest.exists(), "the oldest record goes first");
    assert!(middle.exists() && newest.exists(), "the newest records stay");
    let _ = std::fs::remove_dir_all(&temp);
}

#[test]
#[cfg_attr(miri, ignore = "calls CreateFileW, which Miri cannot emulate")]
fn a_folder_under_its_budget_keeps_every_record() {
    let temp = std::env::temp_dir().join(format!("pso-keep-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&temp);
    std::fs::create_dir_all(&temp).unwrap();
    let folder = written(&temp, "only", 100, 1_000);
    super::trim_to(&temp, 1_000);
    assert!(folder.exists());
    let _ = std::fs::remove_dir_all(&temp);
}

#[test]
#[cfg_attr(miri, ignore = "calls CreateFileW, which Miri cannot emulate")]
fn the_root_signature_cache_is_not_a_record() {
    let temp = std::env::temp_dir().join(format!("pso-roots-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&temp);
    std::fs::create_dir_all(&temp).unwrap();
    let roots = temp.join("roots");
    std::fs::create_dir_all(&roots).unwrap();
    std::fs::write(roots.join("one.bin"), vec![b'r'; 4_000]).unwrap();
    written(&temp, "record", 100, 1_000);
    // The roots folder is shared by records and outlives any one of them.
    super::trim_to(&temp, 100);
    assert!(roots.join("one.bin").is_file(), "the root cache was trimmed away");
    let _ = std::fs::remove_dir_all(&temp);
}

/// A one-stage container whose DXIL part holds `bitcode` behind `tag`, laid out
/// as the runtime's stage check reads it.
fn container(stage: u32, tag: &[u8; 4], bitcode: &[u8; 4]) -> Vec<u8> {
    let mut program = Vec::new();
    for word in [stage << 16 | 0x60, 8] {
        program.extend_from_slice(&word.to_le_bytes());
    }
    program.extend_from_slice(b"DXIL");
    for word in [0u32, 20, 4] {
        program.extend_from_slice(&word.to_le_bytes());
    }
    program.extend_from_slice(tag);
    program.extend_from_slice(bitcode);
    let mut data = b"DXBC".to_vec();
    data.extend_from_slice(&[0; 20]);
    let total = u32::try_from(36 + 8 + program.len()).expect("small container");
    for word in [total, 1, 36] {
        data.extend_from_slice(&word.to_le_bytes());
    }
    data.extend_from_slice(b"DXIL");
    data.extend_from_slice(&u32::try_from(program.len()).expect("small part").to_le_bytes());
    data.extend_from_slice(&program);
    data
}

#[test]
fn a_stage_left_as_console_code_is_not_recorded() {
    let console = container(1, b"XDAT", b"NOBC");
    let portable = container(0, b"\0\0\0\0", b"BC\xc0\xde");
    // A failed translation sends the title's console code to the driver as it
    // is; replaying such a record crashed vkd3d-proton.
    assert!(holds_console_code(&[(0, 24, console.as_slice()), (1, 48, portable.as_slice())]));
    assert!(!holds_console_code(&[(0, 24, portable.as_slice()), (1, 48, portable.as_slice())]));
}
