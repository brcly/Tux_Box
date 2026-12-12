//! Replace guarded pure VGPR write blocks and lines with HLSL `select()`.

use std::fmt::Write;

use super::{LineKind, is_pure_expr, is_sdwa_temp, is_vgpr_name, parse_guarded, parse_temp_decl, speculable};

enum InnerItem<'a> {
    Comment(&'a str),
    TempDecl(&'a str),
    Write { dest: &'a str, expr: &'a str },
}

fn parse_unwrapped_write(line: &str) -> Option<(&str, &str)> {
    let stmt = line.trim_start_matches(' ');
    let (dest, expr) = stmt.strip_suffix(';')?.split_once(" = ")?;
    ((is_vgpr_name(dest) || is_sdwa_temp(dest)) && is_pure_expr(expr) && speculable(expr)).then_some((dest, expr))
}

/// True when `expr` is provably HLSL `uint`, so `select(cond, expr, dest)` needs no `(uint)(...)` cast.
fn is_uint_expr(expr: &str) -> bool {
    let e = expr.trim();
    if e.is_empty() {
        return false;
    }
    // Unsigned integer literal: `0x...u` or `[0-9]+u`.
    if let Some(num) = e.strip_suffix('u') {
        if let Some(hex) = num.strip_prefix("0x").or_else(|| num.strip_prefix("0X")) {
            if !hex.is_empty() && hex.bytes().all(|b| b.is_ascii_hexdigit()) {
                return true;
            }
        } else if !num.is_empty() && num.bytes().all(|b| b.is_ascii_digit()) {
            return true;
        }
    }
    // Known `uint` registers / temporaries.
    if matches!(e, "vcc_lo" | "vcc_hi" | "exec_lo" | "exec_hi" | "scc" | "m0" | "nul" | "tb_lane_bit" | "tb_wave_tid") {
        return true;
    }
    if let Some(tail) = e.strip_prefix("tb_s").or_else(|| e.strip_prefix(['v', 's', 'q']))
        && !tail.is_empty()
        && tail.bytes().all(|b| b.is_ascii_digit())
    {
        return true;
    }
    // Single balanced call to a `uint`-returning intrinsic/helper covering the whole expression.
    if let Some(open) = e.find('(') {
        let callee = &e[..open];
        let known_uint_fn = matches!(
            callee,
            "asuint"
                | "uint"
                | "f32tof16"
                | "tb_mulhi_u32"
                | "tb_mulhi_i32"
                | "tb_perm"
                | "tb_bfe_i32"
                | "tb_f16_rne"
                | "tb_f16_rtz"
                | "tb_f16_cvt"
                | "tb_mode_half"
                | "tb_trig_f16"
                | "tb_repack_half"
                | "tb_dot4_i8"
                | "tb_sad_u8"
                | "tb_msad_u8"
                | "tb_frexp_exp_f32"
                | "tb_mad24_sat"
                | "tb_f32_relation"
                | "tb_f32_relation_ftz"
                | "dot4add_i8packed"
        );
        if (known_uint_fn || callee == "select") && e.ends_with(')') {
            let mut depth = 0i32;
            let mut commas = [0usize; 2];
            let mut ncommas = 0usize;
            for (idx, b) in e.bytes().enumerate().skip(open) {
                match b {
                    b'(' => depth += 1,
                    b')' => {
                        depth -= 1;
                        if depth == 0 {
                            if idx + 1 != e.len() {
                                return false;
                            }
                            if known_uint_fn {
                                return true;
                            }
                            // `select(cond, a, b)` is `uint` iff both branches are `uint`.
                            return ncommas == 2
                                && is_uint_expr(&e[commas[0] + 1..commas[1]])
                                && is_uint_expr(&e[commas[1] + 1..idx]);
                        }
                    }
                    b',' if depth == 1 => {
                        if ncommas < 2 {
                            commas[ncommas] = idx;
                        }
                        ncommas += 1;
                    }
                    _ => {}
                }
            }
        }
    }
    false
}

fn select_rhs(expr: &str) -> String {
    if is_uint_expr(expr) { expr.to_owned() } else { format!("(uint)({expr})") }
}

/// Turn guarded single pure VGPR writes into non-branching `select()`s, and guarded
/// groups of them into one `[branch] if ((g) != 0u) { v = e; ... }`.
///
/// A lone write evaluated in every lane, keeping the prior value when inactive, is
/// cheaper than a branch diamond. A group keeps its branch: one `v_cndmask` per write
/// cost more GPU time than the branch saved in DXC and `dxil-spirv`.
/// Integer `/` and `%` stay guarded so inactive lanes never trigger zero-divisor UB.
pub(in crate::hlsl) fn predicate(body: &str) -> String {
    if body.is_empty() {
        return String::new();
    }
    let lines: Vec<&str> = body.lines().collect();
    let trailing_newline = body.ends_with('\n');
    let mut out = String::with_capacity(body.len() + body.len() / 4);
    let mut i = 0;

    let push_line = |buf: &mut String, text: &str, more: bool| {
        buf.push_str(text);
        if more || trailing_newline {
            buf.push('\n');
        }
    };

    while i < lines.len() {
        let line = lines[i];
        let trimmed = line.trim_start_matches(' ');
        let indent = &line[..line.len() - trimmed.len()];
        let guard = ["exec_lo & 1u", "exec_lo & tb_lane_bit"].into_iter().find(|g| trimmed == format!("if ({g}) {{"));

        if let Some(g) = guard {
            let close = format!("{indent}}}");
            let mut items = Vec::new();
            let mut has_temp_decl = false;
            let mut write_count = 0usize;
            let mut j = i + 1;
            let mut ok = true;

            while j < lines.len() && lines[j] != close {
                let inner = lines[j];
                if inner.trim_start().starts_with("//") {
                    items.push(InnerItem::Comment(inner));
                } else if let Some(LineKind::TempDecl { decls, .. }) = parse_temp_decl(inner) {
                    if decls.iter().all(|(_, rhs)| speculable(rhs)) {
                        has_temp_decl = true;
                        items.push(InnerItem::TempDecl(inner));
                    } else {
                        ok = false;
                        break;
                    }
                } else if let Some((dest, expr)) = parse_unwrapped_write(inner) {
                    write_count += 1;
                    items.push(InnerItem::Write { dest, expr });
                } else {
                    ok = false;
                    break;
                }
                j += 1;
            }

            if ok && j < lines.len() && write_count > 0 {
                let has_more = j + 1 < lines.len();
                if !has_temp_decl && write_count == 1 {
                    for (idx, item) in items.iter().enumerate() {
                        let more = has_more || idx + 1 < items.len();
                        match item {
                            InnerItem::Comment(c) => push_line(&mut out, c, more),
                            InnerItem::Write { dest, expr } => {
                                let _ =
                                    write!(out, "{indent}{dest} = select(({g}) != 0u, {}, {dest});", select_rhs(expr));
                                if more || trailing_newline {
                                    out.push('\n');
                                }
                            }
                            InnerItem::TempDecl(_) => unreachable!(),
                        }
                    }
                } else {
                    // A select per write costs a v_cndmask each in every lane; a
                    // uniform-EXEC branch skips the whole group for one test (run 553).
                    let _ = writeln!(out, "{indent}[branch] if (({g}) != 0u) {{");
                    for item in &items {
                        match item {
                            InnerItem::Comment(c) | InnerItem::TempDecl(c) => {
                                let _ = writeln!(out, "{c}");
                            }
                            InnerItem::Write { dest, expr } => {
                                let _ = writeln!(out, "{indent}    {dest} = {expr};");
                            }
                        }
                    }
                    push_line(&mut out, &close, has_more);
                }
                i = j + 1;
                continue;
            }
        } else if let Some(LineKind::Guarded { indent, guard, stmt, expr }) = parse_guarded(line)
            && speculable(expr)
            && let Some((dest, _)) = stmt.split_once(" = ")
        {
            let _ = write!(out, "{indent}{dest} = select(({}) != 0u, {}, {dest});", guard.expr(), select_rhs(expr));
            if i + 1 < lines.len() || trailing_newline {
                out.push('\n');
            }
            i += 1;
            continue;
        }

        push_line(&mut out, line, i + 1 < lines.len());
        i += 1;
    }

    out
}
