//! Runs of paired lane blocks that only compute, with one EXEC test per lane per run.
//!
//! `paired_wave64::emit` gives each vector instruction a block of its own, expanded
//! once for each console lane the thread holds, and every statement in it tests the
//! lane's EXEC bit. A block marked `TB_P` (see [`guarded`]) only reads scalars and
//! writes its own lane's vector registers. Next to another such block, nothing
//! between them can change a scalar or a mask, so one lane may run both instructions
//! before the other lane runs either: each lane still runs them in program order and
//! sees the same EXEC bit throughout. [`merge`] writes such a run as one block that
//! tests the bit once. DXC otherwise builds a branch per instruction per lane, which
//! made the large paired programs slow to optimise.

/// Whether a lane's expansion (after `lane_registers`) is only copies of mask bits
/// followed by single statements each guarded by the lane's EXEC bit.
pub(super) fn guarded(lane: &str) -> bool {
    let mut statements = 0;
    for line in lane.lines().map(str::trim) {
        if let Some(statement) = line.strip_prefix(GUARD) {
            // One statement: a block or a second statement would change meaning under one test.
            if statement.contains(['{', '}']) || statement.find(';') != Some(statement.len() - 1) {
                return false;
            }
            statements += 1;
        } else if statements > 0 || shadow_name(line).is_none() {
            return false;
        }
    }
    statements > 0
}

const GUARD: &str = "if (exec_lo & 1u) ";

/// The mask a lane copy line declares: `uint m = (tbx_m[tb_h] >> tb_pair) & 1u;`,
/// optionally declaring the mask's upper word as zero.
fn shadow_name(line: &str) -> Option<&str> {
    let rest = line.strip_prefix("uint ")?;
    let (name, rest) = rest.split_once(" = ")?;
    let tail = rest.strip_prefix("(tbx_")?.strip_prefix(name)?.strip_prefix("[tb_h] >> tb_pair) & 1u")?;
    (tail == ";" || (tail.starts_with(", ") && tail.ends_with(" = 0u;"))).then_some(name)
}

struct Block<'a> {
    copies: Vec<&'a str>,
    shadows: Vec<&'a str>,
    statements: Vec<&'a str>,
}

/// The `TB_P` block starting at `lines[at]`, and the line after it.
fn block<'a>(lines: &[&'a str], at: usize) -> Option<(Block<'a>, usize)> {
    if lines.get(at)?.trim() != "{" {
        return None;
    }
    let mut next = at + 1;
    let mut copies = Vec::new();
    while let Some(line) = lines.get(next).map(|line| line.trim())
        && line.starts_with("uint tbx_")
    {
        copies.push(line);
        next += 1;
    }
    let name = lines.get(next)?.trim().strip_prefix("#define ")?.strip_suffix("(tb_h) { \\")?;
    if !name.starts_with("TB_P") || copies.is_empty() {
        return None;
    }
    next += 1;
    let (mut shadows, mut statements) = (Vec::new(), Vec::new());
    while let Some(line) = lines.get(next).and_then(|line| line.trim().strip_suffix(" \\")) {
        if let Some(statement) = line.strip_prefix(GUARD) {
            statements.push(statement);
        } else {
            shadows.push(line);
        }
        next += 1;
    }
    let expand = format!("{name}(0u) {name}(1u)");
    let tail = [lines.get(next)?.trim(), lines.get(next + 1)?.trim(), lines.get(next + 2)?.trim()];
    (tail == ["}", expand.as_str(), "}"] && !statements.is_empty())
        .then_some((Block { copies, shadows, statements }, next + 3))
}

/// Whether `block` can join a run that already copies and shadows these masks:
/// a mask both copy under one name with different lines would be declared twice.
fn fits(run: &Block<'_>, block: &Block<'_>) -> bool {
    let clash = |have: &[&str], add: &[&str], key: fn(&str) -> Option<&str>| {
        add.iter().any(|line| have.iter().any(|old| old != line && key(old).is_some() && key(old) == key(line)))
    };
    !clash(&run.copies, &block.copies, |line| line.split_once('[').map(|(name, _)| name))
        && !clash(&run.shadows, &block.shadows, shadow_name)
}

/// `body` with each run of adjacent `TB_P` blocks written as one block.
pub(super) fn merge(body: &str) -> String {
    let lines: Vec<&str> = body.lines().collect();
    let mut out = String::with_capacity(body.len());
    let mut at = 0;
    while at < lines.len() {
        let Some((mut run, mut end)) = block(&lines, at) else {
            out.push_str(lines[at]);
            out.push('\n');
            at += 1;
            continue;
        };
        let name = lines[at + 1 + run.copies.len()].trim()["#define ".len()..].split_once('(').map(|(n, _)| n);
        let name = name.unwrap_or("TB_P");
        let mut comments = Vec::new();
        loop {
            // Instruction comments between two blocks move above the run.
            let mut next = end;
            while lines.get(next).is_some_and(|line| line.trim_start().starts_with("//")) {
                next += 1;
            }
            let Some((more, after)) = block(&lines, next) else { break };
            if !fits(&run, &more) {
                break;
            }
            comments.extend_from_slice(&lines[end..next]);
            for line in more.copies {
                if !run.copies.contains(&line) {
                    run.copies.push(line);
                }
            }
            for line in more.shadows {
                if !run.shadows.contains(&line) {
                    run.shadows.push(line);
                }
            }
            run.statements.extend(more.statements);
            end = after;
        }
        for line in comments {
            out.push_str(line);
            out.push('\n');
        }
        let indent = &lines[at][..lines[at].len() - lines[at].trim_start().len()];
        let mut line = |text: &str| {
            out.push_str(indent);
            out.push_str(text);
            out.push('\n');
        };
        line("{");
        for copy in &run.copies {
            line(copy);
        }
        line(&format!("#define {name}(tb_h) {{ \\"));
        for shadow in &run.shadows {
            line(&format!("    {shadow} \\"));
        }
        line(&format!("    {GUARD}{{ \\"));
        for statement in &run.statements {
            line(&format!("    {statement} \\"));
        }
        line("    } \\");
        line("}");
        line(&format!("{name}(0u) {name}(1u)"));
        line("}");
        at = end;
    }
    if !body.ends_with('\n') {
        out.pop();
    }
    out
}

#[cfg(test)]
#[path = "../tests/hlsl/paired_runs.rs"]
mod tests;
