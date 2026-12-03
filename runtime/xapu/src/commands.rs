use super::{Arena, BAD_STREAM, INVALID, opus};
use std::ptr;
use windows_sys::Win32::System::Performance::{QueryPerformanceCounter, QueryPerformanceFrequency};

const ALREADY_ACTIVE: i32 = 0x8ac8_1005u32.cast_signed();
const TOO_SMALL: i32 = 0x8ac8_1006u32.cast_signed();
const BAD_PACKET: i32 = 0x8ac8_1008u32.cast_signed();

#[derive(Default)]
pub(super) struct Stream {
    pub(super) pending: usize,
    pub(super) decoder: Option<opus::Decoder>,
    channels: usize,
    pcm: Vec<f32>,
}

pub(super) struct Completion {
    bytes: [u8; 80],
    result: i32,
}

impl Completion {
    pub(super) fn kind(&self) -> u32 {
        self.word(0)
    }
    pub(super) fn stream(&self) -> usize {
        self.word(4) as usize
    }

    fn word(&self, offset: usize) -> u32 {
        u32::from_le_bytes(self.bytes[offset..offset + 4].try_into().expect("a 4-byte range"))
    }

    /// # Safety
    ///
    /// `out` must be valid for writes of the completion record: 80 bytes for a
    /// process command (kind 3), 48 bytes otherwise.
    pub(super) unsafe fn write_to(&self, out: *mut u8) -> i32 {
        // Non-process completions echo the 24-byte command header. Bytes between
        // the header and the two timing fields belong to the caller.
        if self.kind() == 3 {
            // SAFETY: the caller provides 80 writable bytes for a process completion;
            // `self.bytes` is a separate 80-byte array.
            unsafe { ptr::copy_nonoverlapping(self.bytes.as_ptr(), out, 80) };
        } else {
            // SAFETY: the caller provides at least 48 writable bytes; both copies stay
            // inside them and inside `self.bytes`.
            unsafe {
                ptr::copy_nonoverlapping(self.bytes.as_ptr(), out, 24);
                ptr::copy_nonoverlapping(self.bytes.as_ptr().add(36), out.add(36), 12);
            }
        }
        self.result
    }
}

fn timestamp() -> u64 {
    let mut ticks = 0;
    let mut frequency = 0;
    // SAFETY: both calls only write the integer each is given a pointer to.
    unsafe {
        QueryPerformanceCounter(&mut ticks);
        QueryPerformanceFrequency(&mut frequency);
    }
    if frequency <= 0 {
        return 0;
    }
    u128::try_from(ticks).map_or(u64::MAX, |ticks| {
        u64::try_from(ticks * 10_000_000 / u128::from(frequency.cast_unsigned())).unwrap_or(u64::MAX)
    })
}

impl Stream {
    /// # Safety
    ///
    /// `input` must point to a command packet of the size its command code
    /// specifies: at least 24 bytes, 28 for kind 1 and 64 for kind 3.
    pub(super) unsafe fn submit(&mut self, input: *const u8, arena: &Arena) -> Result<Completion, i32> {
        // SAFETY: every packet starts with its 24-byte header (see `# Safety`).
        let kind = unsafe { input.cast::<u32>().read_unaligned() };
        let mut completion = Completion { bytes: [0; 80], result: 0 };
        // SAFETY: as above; `completion.bytes` is a local 80-byte array.
        unsafe { ptr::copy_nonoverlapping(input, completion.bytes.as_mut_ptr(), 24) };
        match kind {
            1 => {
                if self.decoder.is_some() {
                    return Err(ALREADY_ACTIVE);
                }
                // SAFETY: a kind 1 packet is at least 28 bytes.
                let channels = unsafe { input.add(24).cast::<u32>().read_unaligned() } as usize;
                self.decoder = Some(opus::Decoder::new(channels).map_err(|_| INVALID)?);
                self.channels = channels;
            }
            2 if self.decoder.is_some() => {}
            5 if self.decoder.is_some() => {
                self.decoder.as_mut().expect("guarded by the match arm").reset().map_err(|_| INVALID)?;
            }
            2 | 5 => return Err(BAD_STREAM),
            3 => {
                let decoder = self.decoder.as_mut().ok_or(BAD_STREAM)?;
                // SAFETY: a kind 3 packet is 64 bytes.
                let record = unsafe { input.cast::<[u8; 64]>().read_unaligned() };
                let field =
                    |offset| u32::from_le_bytes(record[offset..][..4].try_into().expect("a 4-byte range")) as usize;
                let address = |offset| usize::from_le_bytes(record[offset..][..8].try_into().expect("a 8-byte range"));
                let packet = address(44);
                let packet_bytes = field(40);
                let output = address(56);
                let capacity = field(52);
                if !arena.contains(packet, packet_bytes) || !arena.contains(output, capacity) {
                    return Err(INVALID);
                }
                // SAFETY: the arena check above puts `packet..packet + packet_bytes` inside
                // the title's audio arena, which stays mapped while the stream runs.
                let compressed = unsafe { std::slice::from_raw_parts(packet as *const u8, packet_bytes) };
                let decoded = (|| {
                    let frames = opus::packet_samples(compressed).map_err(|_| BAD_PACKET)?;
                    let skipped = field(32).min(frames);
                    let samples = frames * self.channels;
                    if frames > field(36) || (frames - skipped) * self.channels * 4 > capacity {
                        return Err(TOO_SMALL);
                    }
                    self.pcm.resize(samples, 0.0);
                    let frames = decoder.decode_interleaved(compressed, &mut self.pcm).map_err(|_| BAD_PACKET)?;
                    let output_frames = frames - skipped;
                    Ok((
                        skipped * self.channels,
                        output_frames * self.channels * 4,
                        u32::try_from(output_frames).map_err(|_| BAD_PACKET)?,
                    ))
                })();
                match decoded {
                    Ok((first_sample, bytes, output_frames)) => {
                        // Decode into stream-owned PCM so overlapping guest regions are safe.
                        // SAFETY: `bytes` is at most `capacity`, and `output..output + capacity`
                        // was checked to lie in the arena; the source is the first `bytes` of
                        // decoded samples from `first_sample`, inside `self.pcm`.
                        unsafe {
                            ptr::copy_nonoverlapping(
                                self.pcm.as_ptr().add(first_sample).cast::<u8>(),
                                output as *mut u8,
                                bytes,
                            )
                        };
                        completion.bytes[48..52].copy_from_slice(&output_frames.to_le_bytes());
                        completion.bytes[52..56].copy_from_slice(
                            &u32::try_from(bytes).expect("at most `capacity`, a 32-bit field").to_le_bytes(),
                        );
                        completion.bytes[56..64].copy_from_slice(&output.to_le_bytes());
                        completion.bytes[68..72]
                            .copy_from_slice(&u32::try_from(packet_bytes).expect("a 32-bit field").to_le_bytes());
                        completion.bytes[72..80].copy_from_slice(&packet.to_le_bytes());
                    }
                    Err(status) => {
                        completion.result = status;
                        completion.bytes[44..48].copy_from_slice(&status.to_le_bytes());
                    }
                }
            }
            _ => return Err(INVALID),
        }
        completion.bytes[36..44].copy_from_slice(&timestamp().to_le_bytes());
        Ok(completion)
    }
}

#[cfg(test)]
#[path = "tests/commands.rs"]
mod tests;
