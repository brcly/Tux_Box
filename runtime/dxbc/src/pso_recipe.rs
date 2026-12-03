//! Recipes written by the provider's `TUXBOX_RECORD_PSOS`.
//!
//! A record names the files a replay needs and where each stage's bytecode
//! pointer sits in the subobject stream. The provider writes it; nothing here
//! touches a device, so the format can be checked on any host.
//!
//! Graphics recipe:
//!
//! ```text
//! size 1234
//! stage VS 96 vs.bin 512
//! stage PS 240 ps.bin 768
//! replayable 1
//! title 1
//! rooted VS PS
//! root_at 48 128
//! layout_at 200 32
//! so_at 232 48
//! ```
//!
//! `replayable 1` says the recorder replaced the addresses the stream held, so
//! the device can follow the ones a replay writes. `title 1` says the stage files hold the title's own bytecode rather than what
//! the translator emitted, so preparation can translate them again; `rooted`
//! names the stages the pipeline's root belongs to.
//!
//! The `*_at` lines give the offset of a subobject whose payload is an address,
//! and the length of the file holding what a replay rebuilds it from: the root
//! signature bytes, the input-layout elements, the stream-output declaration.
//! A record written before those existed has `root ../roots/<digest>.bin`
//! instead, a path relative to the record's parent.
//!
//! Compute recipe:
//!
//! ```text
//! compute
//! node_mask 0
//! flags 0
//! shader cs.bin 4096
//! guest guest.bin 4096
//! root root.bin 4096
//! key <shader cache digest>
//! ```
//!
//! `key` is the shader-cache key the provider compiled the pipeline with, so
//! preparation can reuse the same cache entry and slow markers.

/// One stage's bytecode inside a recorded stream.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Stage {
    /// `VS`, `PS`, `DS`, `HS`, `GS`, `CS`, `AS` or `MS`.
    pub name: String,
    /// Byte offset of the `D3D12_SHADER_BYTECODE` in the stream.
    pub offset: usize,
    /// File holding the bytecode, relative to the recipe.
    pub file: String,
    /// Bytecode length in bytes.
    pub len: usize,
}

/// A recorded pipeline a replay can create again.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Recipe {
    /// A pipeline state stream.
    Graphics {
        /// `SizeInBytes` of the recorded stream.
        size: u32,
        /// The stream's shader stages.
        stages: Vec<Stage>,
        /// The root signature a replay creates and points the stream at.
        root: Option<Rebuilt>,
        /// The input-layout elements a replay rebuilds.
        layout: Option<Rebuilt>,
        /// The stream-output declaration a replay rebuilds.
        stream_output: Option<Rebuilt>,
        /// Whether the recorder replaced the stream's addresses, which a replay
        /// must have before it can create the pipeline at all.
        replayable: bool,
        /// Whether the stage files hold the title's bytecode, not a translation.
        title: bool,
        /// Stages the pipeline's root was translated against.
        rooted: Vec<String>,
    },
    /// A compute pipeline.
    Compute {
        /// `NodeMask` of the description.
        node_mask: u32,
        /// `D3D12_PIPELINE_STATE_FLAGS` of the description.
        flags: i32,
        /// The compute stage.
        shader: Stage,
        /// The title's own bytecode, when the record kept it. Preparation
        /// translates this with the current translator, so a record outlives a
        /// translator rebuild; `shader` is what that translator emitted when the
        /// record was written.
        guest: Option<Stage>,
        /// The root signature's serialized bytes, when the run created it.
        root: Option<String>,
        /// The shader-cache key the pipeline was compiled with, when recorded.
        key: Option<String>,
    },
}

/// A subobject whose payload a replay has to rebuild, and where it sits.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Rebuilt {
    /// Byte offset of the subobject's payload in the stream.
    pub offset: usize,
    /// Length of the file holding what the replay rebuilds it from.
    pub len: usize,
}

/// Parse a recipe. Rejects a stream whose stage pointer would fall outside it,
/// since a replay would otherwise write past the buffer it allocates.
///
/// # Errors
///
/// Returns a message for an empty recipe, an unknown or malformed field, a missing required field, a digest
/// that is not SHA-256, or a stream size or stage pointer out of range.
///
/// # Panics
///
/// Never: each `expect` converts a value the function has already bounded.
pub fn parse(text: &str) -> Result<Recipe, String> {
    let mut lines = text.lines().map(str::trim).filter(|line| !line.is_empty());
    let Some(first) = lines.next() else {
        return Err("empty recipe".into());
    };
    if first == "compute" {
        let mut node_mask = None;
        let mut flags = None;
        let mut shader = None;
        let mut guest = None;
        let mut root = None;
        let mut key = None;
        for line in lines {
            let mut parts = line.split_whitespace();
            match parts.next() {
                Some("node_mask") => node_mask = Some(number(parts.next(), "node_mask")?),
                Some("flags") => flags = Some(number(parts.next(), "flags")?),
                Some("shader") => {
                    let file = parts.next().ok_or("shader needs a file")?.to_owned();
                    let len = number(parts.next(), "shader length")?;
                    shader = Some(Stage { name: "CS".into(), offset: 0, file, len });
                }
                Some("guest") => {
                    let file = parts.next().ok_or("guest needs a file")?.to_owned();
                    let len = number(parts.next(), "guest length")?;
                    guest = Some(Stage { name: "CS".into(), offset: 0, file, len });
                }
                Some("root") => root = Some(parts.next().ok_or("root needs a file")?.to_owned()),
                Some("key") => {
                    let value = parts.next().ok_or("key needs a digest")?;
                    if !value.bytes().all(|b| b.is_ascii_hexdigit()) || value.len() != 64 {
                        return Err(format!("key {value} is not a sha256 digest"));
                    }
                    key = Some(value.to_owned());
                }
                Some(other) => return Err(format!("unknown compute field {other}")),
                None => {}
            }
        }
        return Ok(Recipe::Compute {
            node_mask: node_mask.ok_or("compute recipe without node_mask")?,
            flags: flags.ok_or("compute recipe without flags")?,
            shader: shader.ok_or("compute recipe without a shader")?,
            guest,
            root,
            key,
        });
    }
    let mut parts = first.split_whitespace();
    if parts.next() != Some("size") {
        return Err(format!("expected size or compute, found {first}"));
    }
    let size: u64 = number(parts.next(), "size")?;
    if size == 0 || size > 64 << 20 {
        return Err(format!("stream size {size} is out of range"));
    }
    let size = u32::try_from(size).expect("at most 64 MiB (checked above)");
    let mut stages = Vec::new();
    let mut root = None;
    let mut layout = None;
    let mut stream_output = None;
    let mut replayable = false;
    let mut title = false;
    let mut rooted = Vec::new();
    for line in lines {
        let mut parts = line.split_whitespace();
        let field = parts.next();
        // A subobject payload is an address in the stream, so a replay writes
        // its own there; the offset has to fall inside the recorded stream.
        if let Some(at) = match field {
            Some("root_at") => Some(&mut root),
            Some("layout_at") => Some(&mut layout),
            Some("so_at") => Some(&mut stream_output),
            _ => None,
        } {
            let offset = number::<usize>(parts.next(), "rebuilt offset")?;
            let len = number(parts.next(), "rebuilt length")?;
            if offset.checked_add(8).is_none_or(|end| end > size as usize) {
                return Err(format!("rebuilt payload at {offset} does not fit a {size}-byte stream"));
            }
            *at = Some(Rebuilt { offset, len });
            continue;
        }
        if field == Some("replayable") {
            replayable = number::<u64>(parts.next(), "replayable")? == 1;
            continue;
        }
        if field == Some("title") {
            title = number::<u64>(parts.next(), "title")? == 1;
            continue;
        }
        if field == Some("rooted") {
            rooted = parts.map(str::to_owned).collect();
            if rooted.is_empty() {
                return Err("rooted needs a stage".into());
            }
            continue;
        }
        if field != Some("stage") {
            return Err(format!("unknown graphics field {line}"));
        }
        let name = parts.next().ok_or("stage needs a name")?.to_owned();
        let offset = number::<usize>(parts.next(), "stage offset")?;
        let file = parts.next().ok_or("stage needs a file")?.to_owned();
        let len = number(parts.next(), "stage length")?;
        if offset.checked_add(8).is_none_or(|end| end > size as usize) {
            return Err(format!("stage {name} at {offset} does not fit a {size}-byte stream"));
        }
        stages.push(Stage { name, offset, file, len });
    }
    if stages.is_empty() {
        return Err("graphics recipe without stages".into());
    }
    Ok(Recipe::Graphics { size, stages, root, layout, stream_output, replayable, title, rooted })
}

fn number<T: TryFrom<u64>>(value: Option<&str>, what: &str) -> Result<T, String> {
    let value: u64 =
        value.ok_or_else(|| format!("{what} is missing"))?.parse().map_err(|_| format!("{what} is not a number"))?;
    T::try_from(value).map_err(|_| format!("{what} {value} is out of range"))
}

#[cfg(test)]
#[path = "tests/pso_recipe.rs"]
mod tests;
