//! Memory access order in the disassembly of an executable DXIL compute module.

use std::collections::HashMap;

/// Whether DXC's disassembly of the executable program describes a single-thread
/// entry point which only loads textures, computes, and then stores to a raw UAV.
/// Only the straight-line subset and static handles below are recognized.
#[must_use]
pub fn reads_image_before_buffer_store(listing: &str) -> bool {
    let mut functions = listing.lines().filter(|line| line.starts_with("define "));
    let Some(definition) = functions.next() else { return false };
    let Some(name) = definition.strip_prefix("define void @").and_then(|s| s.strip_suffix("() {")) else {
        return false;
    };
    if name.is_empty() || !name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') || functions.next().is_some() {
        return false;
    }
    let mut lines = listing.lines().skip_while(|&line| line != definition).skip(1);
    let ordered = ordered_body(lines.by_ref().take_while(|&line| line != "}"));
    ordered && singleton_entry(lines, name).is_some()
}

fn singleton_entry<'a>(metadata: impl Iterator<Item = &'a str>, name: &str) -> Option<()> {
    let nodes: HashMap<_, _> = metadata
        .filter_map(|line| {
            let (id, operands) = line.split_once(" = !{")?;
            Some((id, operands.strip_suffix('}')?))
        })
        .collect();
    let entry = nodes.get(nodes.get("!dx.entryPoints")?)?;
    let fields: Vec<_> = entry.split(", ").collect();
    let [function, _, "null", resources, properties] = fields.as_slice() else { return None };
    if function.strip_prefix("void ()* @")? != name || nodes.get("!dx.resources")? != resources {
        return None;
    }
    // Tag 4 is the actual NumThreads entry property. Restrict the other tags
    // to ShaderFlags so new entry-point execution modes fail closed.
    let mut group = None;
    let mut properties = nodes.get(properties)?.split(", ");
    while let Some(tag) = properties.next() {
        let value = properties.next()?;
        match tag {
            "i32 0" if value.starts_with("i64 ") => {}
            "i32 4" if group.is_none() => group = nodes.get(value),
            _ => return None,
        }
    }
    if *group? != "i32 1, i32 1, i32 1" {
        return None;
    }
    // BufferStore is used for both raw and typed buffers in SM 6.0. Require
    // the entry's sole UAV to be a raw buffer (ResourceKind 11) without counters.
    let classes: Vec<_> = nodes.get(resources)?.split(", ").collect();
    let [_, uavs, "null", "null"] = classes.as_slice() else { return None };
    let uav = nodes.get(nodes.get(uavs)?)?;
    uav.ends_with(", i32 11, i1 false, i1 false, i1 false, null").then_some(())
}

fn ordered_body<'a>(body: impl Iterator<Item = &'a str>) -> bool {
    let mut load = false;
    let mut store = false;
    let mut returned = false;
    for line in body {
        let instruction = line.split(';').next().unwrap_or_default().trim();
        if instruction.is_empty() {
            continue;
        }
        if returned {
            return false;
        }
        let op = if let Some((result, rhs)) = instruction.split_once(" = ") {
            if !result
                .strip_prefix('%')
                .is_some_and(|name| !name.is_empty() && name.bytes().all(|b| b.is_ascii_digit()))
            {
                return false;
            }
            rhs
        } else {
            instruction
        };
        if (op.starts_with("call %dx.types.ResRet.i32 @dx.op.textureLoad.i32(i32 66, ")
            || op.starts_with("call %dx.types.ResRet.f32 @dx.op.textureLoad.f32(i32 66, "))
            && !store
        {
            load = true;
        } else if (op.starts_with("call void @dx.op.bufferStore.i32(i32 69, ")
            || op.starts_with("call void @dx.op.rawBufferStore.i32(i32 140, "))
            && load
        {
            store = true;
        } else if op == "ret void" {
            returned = true;
        } else if !(static_handle(op)
            || matches!(
                op.split_ascii_whitespace().next(),
                Some(
                    "extractvalue"
                        | "add"
                        | "sub"
                        | "mul"
                        | "shl"
                        | "lshr"
                        | "ashr"
                        | "or"
                        | "xor"
                        | "and"
                        | "trunc"
                        | "zext"
                        | "sext"
                        | "bitcast"
                        | "icmp"
                        | "select"
                )
            ))
        {
            return false;
        }
    }
    load && store && returned
}

/// The single SRV/UAV ranges use a fixed descriptor index. Direct resource
/// heap lookups and dynamic indices require a different binding proof.
fn static_handle(op: &str) -> bool {
    let Some(args) = op.strip_prefix("call %dx.types.Handle @dx.op.createHandle(i32 57, i8 ") else { return false };
    let Some((class, args)) = args.split_once(", i32 0, i32 ") else { return false };
    matches!(class, "0" | "1") && args.strip_suffix(", i1 false)").is_some_and(|index| index.parse::<u32>().is_ok())
}

#[cfg(test)]
#[path = "tests/ordered_dxil.rs"]
mod tests;
