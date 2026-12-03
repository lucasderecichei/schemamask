//! Regex (`pattern`) and JSON Schema `format` compiler to byte-level JSON string NFAs.

use regex_syntax::ast::{
    self, Ast, ClassAscii, ClassAsciiKind, ClassBracketed, ClassSet, ClassSetItem, ClassSetUnion,
    Span,
};
use regex_syntax::hir::translate::TranslatorBuilder;
use regex_syntax::hir::{Class, ClassBytes, ClassUnicode, Hir, HirKind, Look};
use regex_syntax::utf8::Utf8Sequences;

use crate::byteset::ByteSet;
use crate::error::SchemaError;
use crate::nfa::{emit_single_json_char, Nfa};
use crate::schema::CompileOptions;

/// Built-in JSON Schema string `format` validators compiled as regular languages.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum StringFormat {
    Uuid,
    Date,
    DateTime,
    Email,
    Ipv4,
}

impl StringFormat {
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "uuid" => Some(Self::Uuid),
            "date" => Some(Self::Date),
            "date-time" => Some(Self::DateTime),
            "email" => Some(Self::Email),
            "ipv4" => Some(Self::Ipv4),
            _ => None,
        }
    }

    pub fn regex_pattern(self) -> &'static str {
        // RFC 3339 date with exact Gregorian calendar month lengths & leap-year Feb 29 (years 0001..=9999).
        match self {
            Self::Uuid => {
                r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
            }
            Self::Date => concat!(
                r"^(?:",
                r"(?:000[1-9]|00[1-9][0-9]|0[1-9][0-9]{2}|[1-9][0-9]{3})-",
                r"(?:(?:0[13578]|1[02])-(?:0[1-9]|[12][0-9]|3[01])|(?:0[469]|11)-(?:0[1-9]|[12][0-9]|30)|02-(?:0[1-9]|1[0-9]|2[0-8]))",
                r"|",
                r"(?:(?:00(?:0[48]|[2468][048]|[13579][26])|(?:0[1-9]|[1-9][0-9])(?:0[48]|[2468][048]|[13579][26]))|(?:0[48]|[2468][048]|[13579][26])00)-02-29",
                r")$"
            ),
            Self::DateTime => concat!(
                r"^(?:",
                r"(?:000[1-9]|00[1-9][0-9]|0[1-9][0-9]{2}|[1-9][0-9]{3})-",
                r"(?:(?:0[13578]|1[02])-(?:0[1-9]|[12][0-9]|3[01])|(?:0[469]|11)-(?:0[1-9]|[12][0-9]|30)|02-(?:0[1-9]|1[0-9]|2[0-8]))",
                r"|",
                r"(?:(?:00(?:0[48]|[2468][048]|[13579][26])|(?:0[1-9]|[1-9][0-9])(?:0[48]|[2468][048]|[13579][26]))|(?:0[48]|[2468][048]|[13579][26])00)-02-29",
                r")[Tt](?:[01][0-9]|2[0-3]):[0-5][0-9]:[0-5][0-9](?:\.[0-9]+)?(?:[Zz]|[+-](?:[01][0-9]|2[0-3]):[0-5][0-9])$"
            ),
            Self::Email => {
                r"^[A-Za-z0-9!#$%&'*+/=?^_`{|}~-]+(?:\.[A-Za-z0-9!#$%&'*+/=?^_`{|}~-]+)*@(?:[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?\.)+[A-Za-z]{2,}$"
            }
            Self::Ipv4 => {
                r"^(?:0|[1-9][0-9]?|1[0-9]{2}|2[0-4][0-9]|25[0-5])(?:\.(?:0|[1-9][0-9]?|1[0-9]{2}|2[0-4][0-9]|25[0-5])){3}$"
            }
        }
    }
}

/// A string pattern constraint (`pattern` regex or built-in `format`).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum StringPattern {
    Regex(String),
    Format(StringFormat),
}

impl StringPattern {
    pub fn as_regex_str(&self) -> &str {
        match self {
            Self::Regex(s) => s.as_str(),
            Self::Format(fmt) => fmt.regex_pattern(),
        }
    }
}

/// Validates and parses an ECMA-262-compatible regex string into `Hir`.
pub(crate) fn parse_regex_hir(pattern: &str) -> Result<Hir, SchemaError> {
    let mut ast_parser = ast::parse::ParserBuilder::new().build();
    let mut parsed_ast = ast_parser
        .parse(pattern)
        .map_err(|e| SchemaError::InvalidSchema(format!("invalid regex pattern `{pattern}`: {e}")))?;

    // Normalize `\d`/`\w`/`\s` (and negated forms) to ECMA-262 ASCII classes so they
    // don't pull in hundreds of non-ASCII Unicode script ranges and blow up DFAs.
    normalize_ecma_perl_classes(&mut parsed_ast);

    let mut translator = TranslatorBuilder::new()
        .unicode(true)
        .utf8(true)
        .dot_matches_new_line(false)
        .build();
    translator
        .translate(pattern, &parsed_ast)
        .map_err(|e| SchemaError::InvalidSchema(format!("invalid regex pattern `{pattern}`: {e}")))
}

fn perl_to_ascii_bracketed(perl: &ast::ClassPerl) -> ClassBracketed {
    let kind = match perl.kind {
        ast::ClassPerlKind::Digit => ClassAsciiKind::Digit,
        ast::ClassPerlKind::Space => ClassAsciiKind::Space,
        ast::ClassPerlKind::Word => ClassAsciiKind::Word,
    };
    let span: Span = perl.span;
    ClassBracketed {
        span,
        negated: perl.negated,
        kind: ClassSet::Item(ClassSetItem::Ascii(ClassAscii {
            span,
            kind,
            negated: false,
        })),
    }
}

fn normalize_ecma_perl_classes(node: &mut Ast) {
    match node {
        Ast::ClassPerl(perl) => {
            *node = Ast::ClassBracketed(Box::new(perl_to_ascii_bracketed(perl)));
        }
        Ast::ClassBracketed(bracketed) => normalize_class_set(&mut bracketed.kind),
        Ast::Repetition(rep) => normalize_ecma_perl_classes(&mut rep.ast),
        Ast::Group(grp) => normalize_ecma_perl_classes(&mut grp.ast),
        Ast::Alternation(alt) => {
            for item in &mut alt.asts {
                normalize_ecma_perl_classes(item);
            }
        }
        Ast::Concat(cat) => {
            for item in &mut cat.asts {
                normalize_ecma_perl_classes(item);
            }
        }
        Ast::Empty(_) | Ast::Flags(_) | Ast::Literal(_) | Ast::Dot(_) | Ast::Assertion(_)
        | Ast::ClassUnicode(_) => {}
    }
}

fn normalize_class_set(set: &mut ClassSet) {
    match set {
        ClassSet::Item(item) => normalize_class_set_item(item),
        ClassSet::BinaryOp(op) => {
            normalize_class_set(&mut op.lhs);
            normalize_class_set(&mut op.rhs);
        }
    }
}

fn normalize_class_set_item(item: &mut ClassSetItem) {
    match item {
        ClassSetItem::Perl(perl) => {
            *item = ClassSetItem::Ascii(ClassAscii {
                span: perl.span,
                kind: match perl.kind {
                    ast::ClassPerlKind::Digit => ClassAsciiKind::Digit,
                    ast::ClassPerlKind::Space => ClassAsciiKind::Space,
                    ast::ClassPerlKind::Word => ClassAsciiKind::Word,
                },
                negated: perl.negated,
            });
        }
        ClassSetItem::Bracketed(b) => normalize_class_set(&mut b.kind),
        ClassSetItem::Union(ClassSetUnion { items, .. }) => {
            for sub in items {
                normalize_class_set_item(sub);
            }
        }
        ClassSetItem::Empty(_)
        | ClassSetItem::Literal(_)
        | ClassSetItem::Range(_)
        | ClassSetItem::Ascii(_)
        | ClassSetItem::Unicode(_) => {}
    }
}

/// Emits an NFA accepting JSON-encoded strings (`"..."`) matching `pattern`.
pub(crate) fn emit_pattern_json_string(
    nfa: &mut Nfa,
    pattern: &StringPattern,
    from: u32,
    to: u32,
    options: &CompileOptions,
) -> Result<(), SchemaError> {
    let hir = parse_regex_hir(pattern.as_regex_str())?;
    let body_start = nfa.new_state();
    let body_end = nfa.new_state();
    nfa.add_byte(from, b'"', body_start);
    emit_hir_top(nfa, &hir, body_start, body_end, true, true, options)?;
    nfa.add_byte(body_end, b'"', to);
    Ok(())
}

/// Top-level recursive compiler handling JSON Schema unanchored search semantics
/// (`^` / `\A` and `$` / `\z` anchors across alternations, captures, and concatenations).
fn emit_hir_top(
    nfa: &mut Nfa,
    hir: &Hir,
    from: u32,
    to: u32,
    prefix_free: bool,
    suffix_free: bool,
    options: &CompileOptions,
) -> Result<(), SchemaError> {
    match hir.kind() {
        HirKind::Capture(cap) => {
            emit_hir_top(nfa, &cap.sub, from, to, prefix_free, suffix_free, options)
        }
        HirKind::Alternation(branches) => {
            for b in branches {
                emit_hir_top(nfa, b, from, to, prefix_free, suffix_free, options)?;
            }
            Ok(())
        }
        HirKind::Concat(parts) => {
            // Peel leading start anchors and trailing end anchors.
            let mut start_idx = 0usize;
            let mut end_idx = parts.len();
            let mut anchored_start = false;
            let mut anchored_end = false;

            while start_idx < end_idx {
                if let Some(is_start) = as_boundary_anchor(&parts[start_idx]) {
                    if is_start {
                        anchored_start = true;
                        start_idx += 1;
                        continue;
                    }
                }
                break;
            }

            while end_idx > start_idx {
                if let Some(is_start) = as_boundary_anchor(&parts[end_idx - 1]) {
                    if !is_start {
                        anchored_end = true;
                        end_idx -= 1;
                        continue;
                    }
                }
                break;
            }

            let eff_prefix_free = prefix_free && !anchored_start;
            let eff_suffix_free = suffix_free && !anchored_end;
            let middle = &parts[start_idx..end_idx];

            if middle.is_empty() {
                if !eff_prefix_free && !eff_suffix_free {
                    nfa.add_epsilon(from, to);
                } else {
                    // `.*` matches any string
                    emit_any_json_chars_star(nfa, from, to);
                }
                return Ok(());
            }

            if middle.len() == 1 {
                if matches!(
                    middle[0].kind(),
                    HirKind::Alternation(_) | HirKind::Capture(_) | HirKind::Concat(_)
                ) {
                    return emit_hir_top(
                        nfa,
                        &middle[0],
                        from,
                        to,
                        eff_prefix_free,
                        eff_suffix_free,
                        options,
                    );
                }
            }

            let mut cur = from;
            if eff_prefix_free {
                let after_prefix = nfa.new_state();
                emit_any_json_chars_star(nfa, cur, after_prefix);
                cur = after_prefix;
            }

            let body_end = if eff_suffix_free {
                nfa.new_state()
            } else {
                to
            };

            for (i, part) in middle.iter().enumerate() {
                let next = if i + 1 == middle.len() {
                    body_end
                } else {
                    nfa.new_state()
                };
                emit_hir_body(nfa, part, cur, next, options)?;
                cur = next;
            }

            if eff_suffix_free {
                emit_any_json_chars_star(nfa, body_end, to);
            }
            Ok(())
        }
        HirKind::Look(look) => match look {
            Look::Start => {
                if !suffix_free {
                    nfa.add_epsilon(from, to);
                } else {
                    emit_any_json_chars_star(nfa, from, to);
                }
                Ok(())
            }
            Look::End => {
                if !prefix_free {
                    nfa.add_epsilon(from, to);
                } else {
                    emit_any_json_chars_star(nfa, from, to);
                }
                Ok(())
            }
            other => Err(SchemaError::InvalidSchema(format!(
                "unsupported regex lookaround assertion {other:?}"
            ))),
        },
        _ => {
            let mut cur = from;
            if prefix_free {
                let after_prefix = nfa.new_state();
                emit_any_json_chars_star(nfa, cur, after_prefix);
                cur = after_prefix;
            }
            let body_end = if suffix_free { nfa.new_state() } else { to };
            emit_hir_body(nfa, hir, cur, body_end, options)?;
            if suffix_free {
                emit_any_json_chars_star(nfa, body_end, to);
            }
            Ok(())
        }
    }
}

/// Returns `Some(true)` for start anchor (`^`/`\A`), `Some(false)` for end anchor (`$`/`\z`),
/// unwrapping `Capture`.
fn as_boundary_anchor(hir: &Hir) -> Option<bool> {
    match hir.kind() {
        HirKind::Look(Look::Start) => Some(true),
        HirKind::Look(Look::End) => Some(false),
        HirKind::Capture(cap) => as_boundary_anchor(&cap.sub),
        _ => None,
    }
}

fn emit_any_json_chars_star(nfa: &mut Nfa, from: u32, to: u32) {
    let loop_st = nfa.new_state();
    nfa.add_epsilon(from, loop_st);
    emit_single_json_char(nfa, loop_st, loop_st);
    nfa.add_epsilon(loop_st, to);
}

fn emit_hir_body(
    nfa: &mut Nfa,
    hir: &Hir,
    from: u32,
    to: u32,
    options: &CompileOptions,
) -> Result<(), SchemaError> {
    match hir.kind() {
        HirKind::Empty => {
            nfa.add_epsilon(from, to);
            Ok(())
        }
        HirKind::Literal(lit) => {
            let text = std::str::from_utf8(&lit.0).map_err(|_| {
                SchemaError::InvalidSchema(
                    "non-UTF-8 byte literal in regex pattern is unsupported".to_string(),
                )
            })?;
            let mut cur = from;
            let mut chars = text.chars().peekable();
            if chars.peek().is_none() {
                nfa.add_epsilon(from, to);
                return Ok(());
            }
            while let Some(ch) = chars.next() {
                let next = if chars.peek().is_none() {
                    to
                } else {
                    nfa.new_state()
                };
                emit_json_escaped_char(nfa, ch, cur, next);
                cur = next;
            }
            Ok(())
        }
        HirKind::Class(Class::Unicode(cls)) => {
            emit_unicode_class_json(nfa, cls, from, to);
            Ok(())
        }
        HirKind::Class(Class::Bytes(cls)) => {
            emit_bytes_class_json(nfa, cls, from, to)?;
            Ok(())
        }
        HirKind::Look(look) => match look {
            // An inner start/end anchor inside a non-boundary position cannot match unless empty,
            // so emit no transitions (dead path) rather than silently ignoring the anchor.
            Look::Start | Look::End => Ok(()),
            other => Err(SchemaError::InvalidSchema(format!(
                "unsupported regex lookaround assertion {other:?}"
            ))),
        },
        HirKind::Capture(cap) => emit_hir_body(nfa, &cap.sub, from, to, options),
        HirKind::Concat(parts) => {
            if parts.is_empty() {
                nfa.add_epsilon(from, to);
                return Ok(());
            }
            let mut cur = from;
            for (idx, part) in parts.iter().enumerate() {
                let next = if idx + 1 == parts.len() {
                    to
                } else {
                    nfa.new_state()
                };
                emit_hir_body(nfa, part, cur, next, options)?;
                cur = next;
            }
            Ok(())
        }
        HirKind::Alternation(branches) => {
            for b in branches {
                emit_hir_body(nfa, b, from, to, options)?;
            }
            Ok(())
        }
        HirKind::Repetition(rep) => {
            let min = rep.min as usize;
            let max = rep.max.map(|m| m as usize);
            let check = max.unwrap_or(min);
            if check > 4096 || min > options.max_dfa_states {
                return Err(SchemaError::InvalidSchema(format!(
                    "regex repetition bound ({check}) is too large for finite-state compilation"
                )));
            }
            if let Some(mx) = max {
                if mx < min {
                    return Ok(());
                }
            }

            let mut cur = from;
            for _ in 0..min {
                let next = nfa.new_state();
                emit_hir_body(nfa, &rep.sub, cur, next, options)?;
                cur = next;
            }

            match max {
                Some(mx) => {
                    for _ in min..mx {
                        nfa.add_epsilon(cur, to);
                        let next = nfa.new_state();
                        emit_hir_body(nfa, &rep.sub, cur, next, options)?;
                        cur = next;
                    }
                    nfa.add_epsilon(cur, to);
                }
                None => {
                    let loop_head = nfa.new_state();
                    let loop_tail = nfa.new_state();
                    nfa.add_epsilon(cur, to);
                    nfa.add_epsilon(cur, loop_head);
                    emit_hir_body(nfa, &rep.sub, loop_head, loop_tail, options)?;
                    nfa.add_epsilon(loop_tail, loop_head);
                    nfa.add_epsilon(loop_tail, to);
                }
            }
            Ok(())
        }
    }
}

fn emit_json_escaped_char(nfa: &mut Nfa, ch: char, from: u32, to: u32) {
    match ch {
        '"' => nfa.emit_literal(from, br#"\""#, to),
        '\\' => nfa.emit_literal(from, br#"\\"#, to),
        '\x08' => nfa.emit_literal(from, br"\b", to),
        '\x0C' => nfa.emit_literal(from, br"\f", to),
        '\n' => nfa.emit_literal(from, br"\n", to),
        '\r' => nfa.emit_literal(from, br"\r", to),
        '\t' => nfa.emit_literal(from, br"\t", to),
        c if (c as u32) < 0x20 => {
            let escaped = format!("\\u{:04x}", c as u32);
            nfa.emit_literal(from, escaped.as_bytes(), to);
        }
        c => {
            let mut buf = [0u8; 4];
            let s = c.encode_utf8(&mut buf);
            nfa.emit_literal(from, s.as_bytes(), to);
        }
    }
}

fn emit_unicode_class_json(nfa: &mut Nfa, cls: &ClassUnicode, from: u32, to: u32) {
    let mut direct_ascii = ByteSet::EMPTY;
    let mut ctrl_bytes = ByteSet::EMPTY;
    let mut need_quote = false;
    let mut need_backslash = false;
    let mut need_b = false;
    let mut need_f = false;
    let mut need_n = false;
    let mut need_r = false;
    let mut need_t = false;

    for range in cls.iter() {
        let start = range.start() as u32;
        let end = range.end() as u32;

        // 1. Control characters (0x00..=0x1F)
        if start <= 0x1F {
            let c_end = end.min(0x1F);
            for code in start..=c_end {
                match code as u8 {
                    0x08 => need_b = true,
                    0x0C => need_f = true,
                    b'\n' => need_n = true,
                    b'\r' => need_r = true,
                    b'\t' => need_t = true,
                    other => ctrl_bytes.insert(other),
                }
            }
        }

        // 2. ASCII printable (0x20..=0x7F)
        if start <= 0x7F && end >= 0x20 {
            let a_start = start.max(0x20) as u8;
            let a_end = end.min(0x7F) as u8;
            for b in a_start..=a_end {
                match b {
                    b'"' => need_quote = true,
                    b'\\' => need_backslash = true,
                    _ => direct_ascii.insert(b),
                }
            }
        }

        // 3. Non-ASCII Unicode scalar values (>= 0x80) -> valid UTF-8 byte sequences
        if end >= 0x80 {
            let u_start = char::from_u32(start.max(0x80)).unwrap_or('\u{80}');
            let u_end = char::from_u32(end).unwrap_or(char::MAX);
            if u_start <= u_end {
                for seq in Utf8Sequences::new(u_start, u_end) {
                    let slice = seq.as_slice();
                    let mut cur = from;
                    for (idx, r) in slice.iter().enumerate() {
                        let next = if idx + 1 == slice.len() {
                            to
                        } else {
                            nfa.new_state()
                        };
                        nfa.add_transition(cur, ByteSet::range(r.start, r.end), next);
                        cur = next;
                    }
                }
            }
        }
    }

    if !direct_ascii.is_empty() {
        nfa.add_transition(from, direct_ascii, to);
    }

    if need_quote
        || need_backslash
        || need_b
        || need_f
        || need_n
        || need_r
        || need_t
        || !ctrl_bytes.is_empty()
    {
        let esc = nfa.new_state();
        nfa.add_byte(from, b'\\', esc);
        if need_quote {
            nfa.add_byte(esc, b'"', to);
        }
        if need_backslash {
            nfa.add_byte(esc, b'\\', to);
        }
        if need_b {
            nfa.add_byte(esc, b'b', to);
        }
        if need_f {
            nfa.add_byte(esc, b'f', to);
        }
        if need_n {
            nfa.add_byte(esc, b'n', to);
        }
        if need_r {
            nfa.add_byte(esc, b'r', to);
        }
        if need_t {
            nfa.add_byte(esc, b't', to);
        }
        if !ctrl_bytes.is_empty() {
            // Emit `\u00XX` for any remaining control characters in `0x00..=0x1F`.
            let u1 = nfa.new_state();
            let z1 = nfa.new_state();
            let z2 = nfa.new_state();
            nfa.add_byte(esc, b'u', u1);
            nfa.add_byte(u1, b'0', z1);
            nfa.add_byte(z1, b'0', z2);

            let mut hi0_lo = ByteSet::EMPTY;
            let mut hi1_lo = ByteSet::EMPTY;
            for b in ctrl_bytes.iter() {
                let lo_nib = b & 0x0F;
                let lo_char = if lo_nib < 10 {
                    b'0' + lo_nib
                } else {
                    b'a' + (lo_nib - 10)
                };
                let hi_char = if lo_nib < 10 {
                    lo_char
                } else {
                    b'A' + (lo_nib - 10)
                };
                if (b >> 4) == 0 {
                    hi0_lo.insert(lo_char);
                    hi0_lo.insert(hi_char);
                } else {
                    hi1_lo.insert(lo_char);
                    hi1_lo.insert(hi_char);
                }
            }
            if !hi0_lo.is_empty() {
                let d0 = nfa.new_state();
                nfa.add_byte(z2, b'0', d0);
                nfa.add_transition(d0, hi0_lo, to);
            }
            if !hi1_lo.is_empty() {
                let d1 = nfa.new_state();
                nfa.add_byte(z2, b'1', d1);
                nfa.add_transition(d1, hi1_lo, to);
            }
        }
    }
}

fn emit_bytes_class_json(
    nfa: &mut Nfa,
    cls: &ClassBytes,
    from: u32,
    to: u32,
) -> Result<(), SchemaError> {
    let mut unicode = ClassUnicode::empty();
    for range in cls.iter() {
        if range.end() > 0x7F {
            return Err(SchemaError::InvalidSchema(
                "non-ASCII raw byte class in regex pattern is unsupported".to_string(),
            ));
        }
        unicode.push(regex_syntax::hir::ClassUnicodeRange::new(
            range.start() as char,
            range.end() as char,
        ));
    }
    emit_unicode_class_json(nfa, &unicode, from, to);
    Ok(())
}
