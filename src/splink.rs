//! Reading and writing Splink settings / saved-model JSON
//! (`linker.misc.save_model_to_json()` or a `SettingsCreator` dict).
//!
//! Import recognises the SQL that Splink's comparison and blocking-rule
//! libraries generate for the DuckDB dialect and maps it onto ferrolink's
//! levels and key parts. Anything it cannot represent exactly is an error
//! naming the comparison, the level and the SQL text; nothing is approximated.

use anyhow::{Result, bail};
use serde_json::{Map, Value, json};

use crate::config::{
    BlockingRule, Comparison, ComparisonParams, KeyPart, Level, LevelParams, LinkType, Model, Settings, Training,
};

// ---------------------------------------------------------------------------
// A tiny SQL tokenizer: just enough to recognise the library forms regardless
// of whitespace, identifier quoting, keyword case and redundant parentheses.
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    /// Bare identifier or keyword, original spelling.
    Ident(String),
    /// `"quoted identifier"`.
    Quoted(String),
    Num(f64),
    Str(String),
    Sym(&'static str),
}

fn tokenize(sql: &str) -> Result<Vec<Tok>, String> {
    let chars: Vec<char> = sql.chars().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if c.is_whitespace() {
            i += 1;
        } else if c == '"' || c == '\'' {
            let mut text = String::new();
            i += 1;
            loop {
                match chars.get(i) {
                    None => return Err("unterminated quote".into()),
                    Some(&ch) if ch == c => {
                        if chars.get(i + 1) == Some(&c) {
                            text.push(c);
                            i += 2;
                        } else {
                            i += 1;
                            break;
                        }
                    }
                    Some(&ch) => {
                        text.push(ch);
                        i += 1;
                    }
                }
            }
            out.push(if c == '"' { Tok::Quoted(text) } else { Tok::Str(text) });
        } else if c.is_ascii_digit() || (c == '.' && chars.get(i + 1).is_some_and(|d| d.is_ascii_digit())) {
            let start = i;
            while i < chars.len() && (chars[i].is_ascii_digit() || chars[i] == '.') {
                i += 1;
            }
            if i < chars.len() && (chars[i] == 'e' || chars[i] == 'E') {
                let mut j = i + 1;
                if j < chars.len() && (chars[j] == '+' || chars[j] == '-') {
                    j += 1;
                }
                if j < chars.len() && chars[j].is_ascii_digit() {
                    while j < chars.len() && chars[j].is_ascii_digit() {
                        j += 1;
                    }
                    i = j;
                }
            }
            let text: String = chars[start..i].iter().collect();
            out.push(Tok::Num(text.parse::<f64>().map_err(|_| format!("bad number {text:?}"))?));
        } else if c.is_alphabetic() || c == '_' {
            let start = i;
            while i < chars.len() && (chars[i].is_alphanumeric() || chars[i] == '_') {
                i += 1;
            }
            out.push(Tok::Ident(chars[start..i].iter().collect()));
        } else {
            let two: String = chars[i..(i + 2).min(chars.len())].iter().collect();
            let sym = match two.as_str() {
                "<=" => "<=",
                ">=" => ">=",
                "<>" => "<>",
                "!=" => "!=",
                "->" => "->",
                "::" => "::",
                "||" => "||",
                _ => match c {
                    '(' => "(",
                    ')' => ")",
                    ',' => ",",
                    '.' => ".",
                    '=' => "=",
                    '<' => "<",
                    '>' => ">",
                    '-' => "-",
                    '+' => "+",
                    '*' => "*",
                    '/' => "/",
                    '[' => "[",
                    ']' => "]",
                    '%' => "%",
                    _ => return Err(format!("unexpected character {c:?}")),
                },
            };
            i += sym.len();
            out.push(Tok::Sym(sym));
        }
    }
    Ok(out)
}

fn is_kw(t: &Tok, word: &str) -> bool {
    matches!(t, Tok::Ident(s) if s.eq_ignore_ascii_case(word))
}

/// Removes parentheses that wrap the whole expression.
fn strip_parens(mut toks: &[Tok]) -> &[Tok] {
    loop {
        if toks.len() < 2 || toks[0] != Tok::Sym("(") || toks[toks.len() - 1] != Tok::Sym(")") {
            return toks;
        }
        let mut depth = 0i32;
        for (i, t) in toks.iter().enumerate() {
            match t {
                Tok::Sym("(") => depth += 1,
                Tok::Sym(")") => {
                    depth -= 1;
                    if depth == 0 && i != toks.len() - 1 {
                        return toks;
                    }
                }
                _ => {}
            }
        }
        toks = &toks[1..toks.len() - 1];
    }
}

/// Splits on a keyword at parenthesis depth zero.
fn split_top<'a>(toks: &'a [Tok], word: &str) -> Vec<&'a [Tok]> {
    let mut parts = Vec::new();
    let (mut depth, mut start) = (0i32, 0usize);
    for (i, t) in toks.iter().enumerate() {
        match t {
            Tok::Sym("(") => depth += 1,
            Tok::Sym(")") => depth -= 1,
            t if depth == 0 && is_kw(t, word) => {
                parts.push(&toks[start..i]);
                start = i + 1;
            }
            _ => {}
        }
    }
    parts.push(&toks[start..]);
    parts
}

/// Cursor over tokens for the hand-written recognisers.
struct Cur<'a> {
    toks: &'a [Tok],
    pos: usize,
}

impl<'a> Cur<'a> {
    fn new(toks: &'a [Tok]) -> Self {
        Cur { toks, pos: 0 }
    }
    fn done(&self) -> bool {
        self.pos == self.toks.len()
    }
    fn sym(&mut self, s: &str) -> Option<()> {
        match self.toks.get(self.pos) {
            Some(Tok::Sym(x)) if *x == s => {
                self.pos += 1;
                Some(())
            }
            _ => None,
        }
    }
    fn kw(&mut self, word: &str) -> Option<()> {
        if self.toks.get(self.pos).is_some_and(|t| is_kw(t, word)) {
            self.pos += 1;
            Some(())
        } else {
            None
        }
    }
    fn name(&mut self) -> Option<String> {
        match self.toks.get(self.pos) {
            Some(Tok::Ident(s)) | Some(Tok::Quoted(s)) => {
                self.pos += 1;
                Some(s.clone())
            }
            _ => None,
        }
    }
    fn num(&mut self) -> Option<f64> {
        match self.toks.get(self.pos) {
            Some(Tok::Num(x)) => {
                self.pos += 1;
                Some(*x)
            }
            _ => None,
        }
    }
    /// `"col_l"` / `"col_r"` as used in comparison levels: `(column, side)`.
    fn level_col(&mut self) -> Option<(String, char)> {
        let name = self.name()?;
        if let Some(col) = name.strip_suffix("_l") {
            Some((col.to_string(), 'l'))
        } else {
            name.strip_suffix("_r").map(|col| (col.to_string(), 'r'))
        }
    }
    /// `X_l <sep> X_r` (either order): the column both sides refer to.
    fn level_col_pair(&mut self, sep: &str) -> Option<String> {
        let (a, sa) = self.level_col()?;
        self.sym(sep)?;
        let (b, sb) = self.level_col()?;
        (a == b && sa != sb).then_some(a)
    }
    /// `try_strptime("col_l", '%Y-%m-%d')`: `(column, side)`.
    fn parsed_date(&mut self) -> Option<(String, char)> {
        self.kw("try_strptime")?;
        self.sym("(")?;
        let col = self.level_col()?;
        self.sym(",")?;
        match self.toks.get(self.pos) {
            Some(Tok::Str(f)) if f == DATE_FORMAT => self.pos += 1,
            _ => return None,
        }
        self.sym(")")?;
        Some(col)
    }
    /// `l.col` / `r."col"` as used in blocking rules: `(column, side)`.
    fn rule_col(&mut self) -> Option<(String, char)> {
        let side = self.name()?;
        let side = match side.as_str() {
            "l" | "L" => 'l',
            "r" | "R" => 'r',
            _ => return None,
        };
        self.sym(".")?;
        Some((self.name()?, side))
    }
}

// ---------------------------------------------------------------------------
// Comparison levels
// ---------------------------------------------------------------------------

#[derive(Debug, PartialEq)]
enum Cond {
    Else,
    Null(String),
    /// `try_strptime(c, '%Y-%m-%d') IS NULL` on either side.
    NullUnlessDate(String),
    Level(String, Level),
    /// Absolute difference in seconds between the two values parsed as dates.
    DateDiff(String, f64),
}

/// The only date format the strict parser reproduces.
const DATE_FORMAT: &str = "%Y-%m-%d";

fn whole_u32(x: f64) -> Option<u32> {
    (x >= 0.0 && x.fract() == 0.0 && x <= u32::MAX as f64).then_some(x as u32)
}

fn recognise_level(toks: &[Tok]) -> Option<Cond> {
    let toks = strip_parens(toks);
    if toks.len() == 1 && is_kw(&toks[0], "else") {
        return Some(Cond::Else);
    }
    // "c_l" IS NULL OR "c_r" IS NULL
    {
        let mut c = Cur::new(toks);
        let parsed = (|| {
            let (a, sa) = c.level_col()?;
            c.kw("is")?;
            c.kw("null")?;
            c.kw("or")?;
            let (b, sb) = c.level_col()?;
            c.kw("is")?;
            c.kw("null")?;
            (a == b && sa != sb && c.done()).then_some(a)
        })();
        if let Some(col) = parsed {
            return Some(Cond::Null(col));
        }
    }
    // try_strptime("c_l", fmt) IS NULL OR try_strptime("c_r", fmt) IS NULL
    {
        let mut c = Cur::new(toks);
        let parsed = (|| {
            let (a, sa) = c.parsed_date()?;
            c.kw("is")?;
            c.kw("null")?;
            c.kw("or")?;
            let (b, sb) = c.parsed_date()?;
            c.kw("is")?;
            c.kw("null")?;
            (a == b && sa != sb && c.done()).then_some(a)
        })();
        if let Some(col) = parsed {
            return Some(Cond::NullUnlessDate(col));
        }
    }
    // ABS(EPOCH(try_strptime("c_l", fmt)) - EPOCH(try_strptime("c_r", fmt))) <= seconds
    {
        let mut c = Cur::new(toks);
        let parsed = (|| {
            c.kw("abs")?;
            c.sym("(")?;
            c.kw("epoch")?;
            c.sym("(")?;
            let (a, sa) = c.parsed_date()?;
            c.sym(")")?;
            c.sym("-")?;
            c.kw("epoch")?;
            c.sym("(")?;
            let (b, sb) = c.parsed_date()?;
            c.sym(")")?;
            c.sym(")")?;
            c.sym("<=")?;
            let secs = c.num()?;
            (a == b && sa != sb && c.done()).then_some(Cond::DateDiff(a, secs))
        })();
        if parsed.is_some() {
            return parsed;
        }
    }
    // "c_l" = "c_r"
    {
        let mut c = Cur::new(toks);
        if let Some(col) = c.level_col_pair("=") {
            if c.done() {
                return Some(Cond::Level(col, Level::Exact));
            }
        }
    }
    // fn("c_l", "c_r") <op> threshold
    {
        let mut c = Cur::new(toks);
        let parsed = (|| {
            let func = c.name()?.to_ascii_lowercase();
            c.sym("(")?;
            let col = c.level_col_pair(",")?;
            c.sym(")")?;
            let op = if c.sym("<=").is_some() {
                "<="
            } else if c.sym(">=").is_some() {
                ">="
            } else {
                return None;
            };
            let x = c.num()?;
            if !c.done() {
                return None;
            }
            let level = match (func.as_str(), op) {
                ("levenshtein", "<=") => Level::Levenshtein(whole_u32(x)?),
                ("damerau_levenshtein", "<=") => Level::DamerauLevenshtein(whole_u32(x)?),
                ("jaro_similarity", ">=") => Level::Jaro(x),
                ("jaro_winkler_similarity", ">=") => Level::JaroWinkler(x),
                _ => return None,
            };
            Some(Cond::Level(col, level))
        })();
        if parsed.is_some() {
            return parsed;
        }
    }
    // ABS("c_l" - "c_r") <= x
    {
        let mut c = Cur::new(toks);
        let parsed = (|| {
            c.kw("abs")?;
            c.sym("(")?;
            let col = c.level_col_pair("-")?;
            c.sym(")")?;
            c.sym("<=")?;
            let x = c.num()?;
            c.done().then_some(Cond::Level(col, Level::AbsDiff(x)))
        })();
        if parsed.is_some() {
            return parsed;
        }
    }
    None
}

/// Why a level's SQL has no ferrolink counterpart, as specifically as the
/// tokens allow.
fn explain_unsupported(toks: &[Tok]) -> &'static str {
    let has = |name: &str| toks.iter().any(|t| is_kw(t, name));
    if has("try_strptime") || has("epoch") || has("strptime") {
        "date/time parsing other than try_strptime(col, '%Y-%m-%d') on a text column (native DATE/TIMESTAMP columns, \
         other formats and time-of-day differences are not reproduced)"
    } else if has("regexp_extract") {
        "regexp_extract() column transform (EmailComparison / PostcodeComparison / valid_string_pattern)"
    } else if has("jaccard") {
        "jaccard() has no ferrolink level"
    } else if has("list_intersect") || has("array_intersect") || has("array_length") || has("list_transform") {
        "array comparison (ArrayIntersect / ArraySubset / pairwise string distance); ferrolink has no array columns"
    } else if has("array_cosine_similarity") {
        "cosine similarity on embedding arrays"
    } else if has("radians") || has("acos") {
        "geographic distance (DistanceInKM)"
    } else if has("hamming") {
        "hamming() has no ferrolink level"
    } else if has("lower") || has("upper") || has("substring") || has("substr") || has("cast") || has("nullif") {
        "column transform (lower / substring / cast / nullif) inside a comparison level"
    } else if has("and") || has("or") || has("not") {
        "composed condition (AND / OR / NOT, ColumnsReversed, ForenameSurnameComparison, LiteralMatch); a ferrolink \
         level tests one column with one metric"
    } else if has("case") {
        "CASE expression (PercentageDifference or custom SQL)"
    } else {
        "not one of the SQL forms Splink's comparison library generates that ferrolink can evaluate"
    }
}

fn f64_field(obj: &Map<String, Value>, key: &str) -> Option<f64> {
    obj.get(key).and_then(Value::as_f64)
}

/// What to do with a level that has no `m_probability` / `u_probability`.
/// Splink omits them from the saved JSON when training never observed the
/// level, and then scores it differently before and after a save/load.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum Missing {
    /// Refuse: the model is not fully trained.
    Error,
    /// 1e-6, what only the Splink session that trained the model predicts
    /// with ("level not observed in training dataset"), before saving it.
    Unobserved,
    /// Splink's built-in defaults by level position, what a Linker built from
    /// the saved JSON predicts with: this reproduces a saved model's output.
    Defaults,
}

/// Splink's default `(m, u)` for the level with comparison vector value `cv`
/// out of `n` non-null levels (0 is ELSE, `n - 1` the top level).
fn splink_default(cv: usize, n: usize) -> (f64, f64) {
    let m = if cv == n - 1 { 0.95 } else { (1.0 - 0.95) / (n - 1) as f64 };
    let weight = if cv == n - 1 {
        10.0
    } else if n == 2 {
        -5.0
    } else {
        // interpolate(-5, 3, n - 1)
        -5.0 + cv as f64 * (8.0 / (n - 2) as f64)
    };
    (m, m / weight.exp2())
}

/// One Splink comparison -> ferrolink comparison (+ parameters when trained).
fn import_comparison(
    c: &Value,
    index: usize,
    missing: Missing,
    errors: &mut Vec<String>,
    notes: &mut Vec<String>,
) -> Option<(Comparison, Option<ComparisonParams>)> {
    let name = c.get("output_column_name").and_then(Value::as_str).map(str::to_string).unwrap_or(format!("#{index}"));
    let Some(levels) = c.get("comparison_levels").and_then(Value::as_array) else {
        errors.push(format!("comparison {name:?}: no comparison_levels"));
        return None;
    };
    let before = errors.len();
    let mut column: Option<String> = None;
    let mut out_levels: Vec<Level> = Vec::new();
    // (label, m, u) per non-null level in order; ELSE is kept apart.
    type Raw = (String, Option<f64>, Option<f64>);
    let mut raw: Vec<Raw> = Vec::new();
    let (mut seen_null, mut seen_else) = (false, false);
    let mut else_raw: Option<Raw> = None;
    let mut tf: Option<(f64, Option<f64>)> = None; // (weight, minimum u)
    let (mut strict_dates, mut invalid_dates_as_null) = (false, false);

    for (i, level) in levels.iter().enumerate() {
        let Some(obj) = level.as_object() else {
            errors.push(format!("comparison {name:?}, level {i}: not an object"));
            continue;
        };
        let sql = obj.get("sql_condition").and_then(Value::as_str).unwrap_or("");
        let label = obj.get("label_for_charts").and_then(Value::as_str).unwrap_or("").to_string();
        let place = format!("comparison {name:?}, level {i} ({label:?})");
        let toks = match tokenize(sql) {
            Ok(t) => t,
            Err(e) => {
                errors.push(format!("{place}: cannot read sql_condition `{sql}`: {e}"));
                continue;
            }
        };
        let Some(cond) = recognise_level(&toks) else {
            errors.push(format!("{place}: unsupported sql_condition `{}`: {}", sql.trim(), explain_unsupported(&toks)));
            continue;
        };
        if seen_else {
            errors.push(format!("{place}: level after ELSE"));
        }
        let declared_null = obj.get("is_null_level").and_then(Value::as_bool).unwrap_or(false);
        let mut set_column = |col: &str, errors: &mut Vec<String>| match &column {
            Some(existing) if existing != col => errors.push(format!(
                "{place}: reads column {col:?} but earlier levels read {existing:?}; a ferrolink comparison uses one column"
            )),
            Some(_) => {}
            None => column = Some(col.to_string()),
        };
        let has_tf = obj.get("tf_adjustment_column").is_some_and(|v| !v.is_null());
        let lp = || -> Raw { (label.clone(), f64_field(obj, "m_probability"), f64_field(obj, "u_probability")) };
        // Date levels are ordinary levels once the date reading is recorded.
        let cond = match cond {
            Cond::NullUnlessDate(col) => {
                strict_dates = true;
                invalid_dates_as_null = true;
                Cond::Null(col)
            }
            Cond::DateDiff(col, secs) => {
                strict_dates = true;
                Cond::Level(col, Level::DaysWithin(secs / 86_400.0))
            }
            other => other,
        };
        match cond {
            Cond::NullUnlessDate(_) | Cond::DateDiff(..) => unreachable!(),
            Cond::Null(col) => {
                if !declared_null {
                    errors.push(format!(
                        "{place}: tests for NULL but is not flagged is_null_level, so Splink gives it its own m/u; \
                         ferrolink's null level is always neutral"
                    ));
                }
                if seen_null {
                    errors.push(format!("{place}: second null level"));
                }
                seen_null = true;
                set_column(&col, errors);
            }
            Cond::Else => {
                if declared_null {
                    errors.push(format!("{place}: ELSE flagged is_null_level"));
                }
                seen_else = true;
                else_raw = Some(lp());
                if has_tf {
                    errors.push(format!("{place}: term-frequency adjustment on the ELSE level"));
                }
            }
            Cond::Level(col, lvl) => {
                if declared_null {
                    errors.push(format!("{place}: flagged is_null_level but its SQL is not a null test"));
                }
                set_column(&col, errors);
                if has_tf {
                    let tf_col = obj.get("tf_adjustment_column").and_then(Value::as_str).unwrap_or("");
                    let weight = f64_field(obj, "tf_adjustment_weight").unwrap_or(1.0);
                    let min_u = f64_field(obj, "tf_minimum_u_value").filter(|&x| x != 0.0);
                    if obj.get("disable_tf_exact_match_detection").and_then(Value::as_bool).unwrap_or(false) {
                        errors.push(format!("{place}: disable_tf_exact_match_detection is not supported"));
                    }
                    if weight == 0.0 {
                        // Splink applies no adjustment at weight 0.
                    } else if lvl != Level::Exact {
                        errors.push(format!(
                            "{place}: term-frequency adjustment on a non-exact level (Splink scales it by \
                             u_exact / max(tf_l, tf_r)); ferrolink adjusts exact matches only"
                        ));
                    } else if tf_col != col {
                        errors.push(format!(
                            "{place}: tf_adjustment_column {tf_col:?} differs from the compared column {col:?}"
                        ));
                    } else if !out_levels.is_empty() {
                        errors.push(format!(
                            "{place}: term-frequency adjustment needs the exact level to be the first non-null level"
                        ));
                    } else {
                        tf = Some((weight, min_u));
                    }
                }
                out_levels.push(lvl);
                raw.push(lp());
            }
        }
    }
    if !seen_null {
        errors.push(format!(
            "comparison {name:?}: no null level. Splink would send pairs with a missing value to ELSE; ferrolink always \
             scores them as neutral (weight 0)"
        ));
    }
    if !seen_else {
        errors.push(format!("comparison {name:?}: no ELSE level"));
    }
    if out_levels.is_empty() && errors.len() == before {
        errors.push(format!("comparison {name:?}: no levels besides null and ELSE"));
    }
    if errors.len() > before {
        return None;
    }
    let column = column?;
    let comparison = Comparison {
        // Splink names its gamma column after output_column_name.
        output_column_name: c.get("output_column_name").and_then(Value::as_str).filter(|n| !n.is_empty() && *n != column).map(str::to_string),
        column: column.clone(),
        levels: out_levels,
        term_frequency: tf.is_some(),
        tf_minimum_u_value: tf.and_then(|t| t.1),
        tf_adjustment_weight: tf.map(|t| t.0).filter(|&w| w != 1.0),
        strict_dates,
        invalid_dates_as_null,
    };
    raw.push(else_raw?);
    let n = raw.len();
    let mut trained = true;
    let mut untrained_labels: Vec<String> = Vec::new();
    let mut params = Vec::new();
    for (i, (label, m, u)) in raw.into_iter().enumerate() {
        let cv = n - 1 - i;
        let mut level_missing = false;
        let mut fill = |value: Option<f64>, which: &str, default: f64| -> f64 {
            if let Some(x) = value {
                return x;
            }
            let filled = match missing {
                Missing::Error => {
                    level_missing = true;
                    return f64::NAN;
                }
                Missing::Unobserved => 1e-6,
                Missing::Defaults => default,
            };
            notes.push(format!("comparison {name:?}, level {label:?}: no {which}_probability in the JSON, using {filled}"));
            filled
        };
        let (dm, du) = if n >= 2 { splink_default(cv, n) } else { (f64::NAN, f64::NAN) };
        let m = fill(m, "m", dm);
        let u = fill(u, "u", du);
        if level_missing {
            trained = false;
            untrained_labels.push(label.clone());
        }
        params.push(LevelParams { label, m, u });
    }
    if !untrained_labels.is_empty() {
        notes.push(format!(
            "comparison {name:?}: {} of {n} levels have no m or u probability ({}); Splink leaves them out of the JSON when \
             a level is untrained or was never observed in training",
            untrained_labels.len(),
            untrained_labels.iter().map(|l| format!("{l:?}")).collect::<Vec<_>>().join(", ")
        ));
    }
    let params = trained.then_some(ComparisonParams { column, levels: params });
    Some((comparison, params))
}

// ---------------------------------------------------------------------------
// Blocking rules
// ---------------------------------------------------------------------------

/// One conjunct of a blocking rule: `l.c = r.c` or
/// `SUBSTRING(l.c, start, len) = SUBSTRING(r.c, start, len)`.
fn recognise_key_part(toks: &[Tok]) -> Option<KeyPart> {
    let toks = strip_parens(toks);
    {
        let mut c = Cur::new(toks);
        let parsed = (|| {
            let (a, sa) = c.rule_col()?;
            c.sym("=")?;
            let (b, sb) = c.rule_col()?;
            (a == b && sa != sb && c.done()).then_some(KeyPart::Column(a))
        })();
        if parsed.is_some() {
            return parsed;
        }
    }
    let mut c = Cur::new(toks);
    let side = |c: &mut Cur| -> Option<(String, char, u32, u32)> {
        let func = c.name()?.to_ascii_lowercase();
        if func != "substring" && func != "substr" {
            return None;
        }
        c.sym("(")?;
        let (col, s) = c.rule_col()?;
        c.sym(",")?;
        let start = whole_u32(c.num()?)?;
        c.sym(",")?;
        let len = whole_u32(c.num()?)?;
        c.sym(")")?;
        Some((col, s, start, len))
    };
    let (a, sa, start_a, len_a) = side(&mut c)?;
    c.sym("=")?;
    let (b, sb, start_b, len_b) = side(&mut c)?;
    if !(a == b && sa != sb && start_a == start_b && len_a == len_b && c.done()) || start_a == 0 || len_a == 0 {
        return None;
    }
    // SQL substrings are 1-based.
    Some(if start_a == 1 {
        KeyPart::Expr { column: a, prefix: Some(len_a as usize), substr: None }
    } else {
        KeyPart::Expr { column: a, prefix: None, substr: Some((start_a as usize - 1, len_a as usize)) }
    })
}

fn import_rule(rule: &Value, index: usize, errors: &mut Vec<String>, notes: &mut Vec<String>) -> Option<BlockingRule> {
    let (sql, obj) = match rule {
        Value::String(s) => (s.as_str(), None),
        Value::Object(o) => (o.get("blocking_rule").and_then(Value::as_str).unwrap_or(""), Some(o)),
        _ => ("", None),
    };
    let place = format!("blocking rule {index} `{sql}`");
    if let Some(o) = obj {
        if o.get("arrays_to_explode").is_some_and(|v| v.as_array().is_some_and(|a| !a.is_empty())) {
            errors.push(format!("{place}: arrays_to_explode is not supported (ferrolink has no array columns)"));
            return None;
        }
        if o.get("salting_partitions").and_then(Value::as_u64).is_some_and(|n| n > 1) {
            notes.push(format!("{place}: salting_partitions ignored (it only spreads Spark work; the pairs are the same)"));
        }
    }
    let toks = match tokenize(sql) {
        Ok(t) => t,
        Err(e) => {
            errors.push(format!("{place}: cannot read SQL: {e}"));
            return None;
        }
    };
    let mut parts = Vec::new();
    for conjunct in split_top(strip_parens(&toks), "and") {
        match recognise_key_part(conjunct) {
            Some(part) => parts.push(part),
            None => {
                errors.push(format!(
                    "{place}: only conjunctions of `l.col = r.col` and `SUBSTRING(l.col, s, n) = SUBSTRING(r.col, s, n)` \
                     can be turned into a blocking key"
                ));
                return None;
            }
        }
    }
    Some(parts)
}

// ---------------------------------------------------------------------------
// Whole documents
// ---------------------------------------------------------------------------

/// True when the JSON looks like Splink settings rather than a ferrolink model.
pub fn is_splink(v: &Value) -> bool {
    v.get("blocking_rules_to_generate_predictions").is_some()
        || v.get("comparisons")
            .and_then(Value::as_array)
            .is_some_and(|a| a.iter().any(|c| c.get("comparison_levels").is_some()))
}

pub struct Imported {
    pub settings: Settings,
    /// Present when every level carries m and u and the prior is set.
    pub model: Option<Model>,
    /// What was dropped or needs the user's attention (never scoring changes).
    pub notes: Vec<String>,
}

pub fn import(v: &Value, missing: Missing) -> Result<Imported> {
    let mut errors: Vec<String> = Vec::new();
    let mut notes: Vec<String> = Vec::new();
    let Some(root) = v.as_object() else { bail!("Splink settings must be a JSON object") };

    if let Some(d) = root.get("sql_dialect").and_then(Value::as_str) {
        if d != "duckdb" {
            errors.push(format!(
                "sql_dialect is {d:?}: only DuckDB-dialect SQL is recognised (function names and semantics differ per backend)"
            ));
        }
    }
    let link_type = match root.get("link_type").and_then(Value::as_str) {
        Some("dedupe_only") | None => LinkType::DedupeOnly,
        Some("link_only") => LinkType::LinkOnly,
        Some("link_and_dedupe") => LinkType::LinkAndDedupe,
        Some(other) => {
            errors.push(format!("unknown link_type {other:?}"));
            LinkType::DedupeOnly
        }
    };
    if link_type != LinkType::DedupeOnly {
        notes.push(
            "link_type is not dedupe_only: ferrolink takes each source from its own --input file, where Splink takes it \
             from the input table (or from the source dataset column, so an input that has that column is refused)"
                .into(),
        );
    }
    let unique_id = root.get("unique_id_column_name").and_then(Value::as_str).unwrap_or("unique_id").to_string();
    // Splink reads the sources from this column when the input has it; the
    // name is kept so that such an input can be refused (see `check_raw_input`).
    let source_dataset_column = root
        .get("source_dataset_column_name")
        .and_then(Value::as_str)
        .filter(|name| link_type != LinkType::DedupeOnly && *name != "source_dataset")
        .map(String::from);

    let mut blocking_rules = Vec::new();
    match root.get("blocking_rules_to_generate_predictions").and_then(Value::as_array) {
        Some(rules) if !rules.is_empty() => {
            for (i, r) in rules.iter().enumerate() {
                if let Some(rule) = import_rule(r, i, &mut errors, &mut notes) {
                    blocking_rules.push(rule);
                }
            }
        }
        _ => errors.push(
            "no blocking_rules_to_generate_predictions: Splink would compare every pair, which ferrolink does not do".into(),
        ),
    }

    let mut comparisons = Vec::new();
    let mut params = Vec::new();
    let mut trained = true;
    match root.get("comparisons").and_then(Value::as_array) {
        Some(list) if !list.is_empty() => {
            for (i, c) in list.iter().enumerate() {
                if let Some((comparison, p)) = import_comparison(c, i, missing, &mut errors, &mut notes) {
                    comparisons.push(comparison);
                    match p {
                        Some(p) => params.push(p),
                        None => trained = false,
                    }
                }
            }
        }
        _ => errors.push("no comparisons".into()),
    }

    if root.get("additional_columns_to_retain").and_then(Value::as_array).is_some_and(|a| !a.is_empty()) {
        notes.push("additional_columns_to_retain ignored: ferrolink's pair output has ids, weight, probability and optional gammas".into());
    }
    for key in ["retain_matching_columns", "retain_intermediate_calculation_columns"] {
        if root.get(key).and_then(Value::as_bool).unwrap_or(false) {
            notes.push(format!("{key} ignored: use --gammas for comparison levels; join the ids back for column values"));
        }
    }

    if !errors.is_empty() {
        bail!(
            "this Splink model uses {} thing(s) ferrolink cannot represent exactly:\n  - {}",
            errors.len(),
            errors.join("\n  - ")
        );
    }

    let prior = root.get("probability_two_random_records_match").and_then(Value::as_f64);
    let mut training = Training { probability_two_random_records_match: prior, ..Training::default() };
    if let Some(x) = root.get("em_convergence").and_then(Value::as_f64) {
        training.em_convergence = x;
    }
    if let Some(n) = root.get("max_iterations").and_then(Value::as_u64) {
        training.em_max_iterations = n as usize;
    }
    let settings = Settings {
        unique_id,
        link_type,
        lowercase: false,
        // Splink compares the stored values as they are.
        raw_values: true,
        source_dataset_column,
        blocking_rules,
        comparisons,
        max_block_size: None,
        training,
    };
    settings.validate()?;
    let model = match (trained, prior) {
        (true, Some(p)) => {
            Some(Model { probability_two_random_records_match: p, comparisons: params, settings: settings.clone() })
        }
        _ => None,
    };
    Ok(Imported { settings, model, notes })
}

fn num(x: f64) -> String {
    format!("{x}")
}

fn rule_sql(rule: &BlockingRule) -> Result<String> {
    let mut parts = Vec::new();
    for p in rule {
        let col = p.column();
        parts.push(match p.range()? {
            None => format!("l.\"{col}\" = r.\"{col}\""),
            Some((start, len)) => {
                format!("SUBSTRING(l.\"{col}\", {s}, {len}) = SUBSTRING(r.\"{col}\", {s}, {len})", s = start + 1)
            }
        });
    }
    Ok(if parts.len() == 1 { parts.remove(0) } else { parts.iter().map(|p| format!("({p})")).collect::<Vec<_>>().join(" AND ") })
}

/// What the exported JSON cannot say about how `model` reads its data, so
/// that Splink would score the same input differently.
pub fn export_warnings(model: &Model) -> Vec<String> {
    let mut warnings = Vec::new();
    if !model.settings.raw_values {
        warnings.push(
            "this model reads values the native way (`raw_values` is off): surrounding whitespace is trimmed and an empty \
             or blank string counts as missing. Splink compares values exactly as stored and its settings cannot express \
             that, so it will score records with padded or empty values differently. Trim the columns and turn empty \
             strings into NULL in the data you give Splink (or train with `raw_values: true`)"
                .to_string(),
        );
    }
    warnings
}

/// ferrolink model -> Splink settings JSON (DuckDB dialect) that
/// `Linker(df, settings)` loads.
pub fn export(model: &Model) -> Result<Value> {
    let s = &model.settings;
    if s.lowercase {
        bail!("cannot export: `lowercase: true` has no Splink setting (lowercase the data first, or export with LOWER() transforms by hand)");
    }
    if s.max_block_size.is_some() {
        bail!("cannot export: `max_block_size` has no Splink counterpart");
    }
    let mut comparisons = Vec::new();
    let names = s.output_names();
    for ((c, p), name) in s.comparisons.iter().zip(&model.comparisons).zip(&names) {
        let col = &c.column;
        let (l, r) = (format!("\"{col}_l\""), format!("\"{col}_r\""));
        let date = |side: &str| format!("try_strptime({side}, '{DATE_FORMAT}')");
        let mut levels = vec![if c.invalid_dates_as_null {
            json!({
                "sql_condition": format!("{} IS NULL OR {} IS NULL", date(&l), date(&r)),
                "label_for_charts": format!("transformed {col} is NULL"),
                "is_null_level": true,
            })
        } else {
            json!({
                "sql_condition": format!("{l} IS NULL OR {r} IS NULL"),
                "label_for_charts": format!("{col} is NULL"),
                "is_null_level": true,
            })
        }];
        for (i, (level, lp)) in c.levels.iter().zip(&p.levels).enumerate() {
            let (sql, label) = match *level {
                Level::Exact => (format!("{l} = {r}"), format!("Exact match on {col}")),
                Level::Levenshtein(n) => {
                    (format!("levenshtein({l}, {r}) <= {n}"), format!("Levenshtein distance of {col} <= {n}"))
                }
                Level::DamerauLevenshtein(n) => (
                    format!("damerau_levenshtein({l}, {r}) <= {n}"),
                    format!("Damerau-Levenshtein distance of {col} <= {n}"),
                ),
                Level::Jaro(t) => {
                    (format!("jaro_similarity({l}, {r}) >= {}", num(t)), format!("Jaro distance of '{col} >= {}'", num(t)))
                }
                Level::JaroWinkler(t) => (
                    format!("jaro_winkler_similarity({l}, {r}) >= {}", num(t)),
                    format!("Jaro-Winkler distance of {col} >= {}", num(t)),
                ),
                Level::AbsDiff(x) => {
                    (format!("ABS({l} - {r}) <= {}", num(x)), format!("Absolute difference of '{col}' <= {}", num(x)))
                }
                Level::DaysWithin(days) if c.strict_dates => (
                    format!("ABS(EPOCH({}) - EPOCH({})) <= {}", date(&l), date(&r), num(days * 86_400.0)),
                    format!("Abs date difference <= {} days", num(days)),
                ),
                Level::DaysWithin(_) => bail!(
                    "cannot export comparison on {col:?}: days_within without `strict_dates: true` reads dates more \
                     leniently than DuckDB's try_strptime"
                ),
            };
            let mut obj = json!({
                "sql_condition": sql,
                "label_for_charts": label,
                "m_probability": lp.m,
                "u_probability": lp.u,
            });
            if i == 0 && c.term_frequency {
                obj["tf_adjustment_column"] = json!(col);
                obj["tf_adjustment_weight"] = json!(c.tf_adjustment_weight.unwrap_or(1.0));
                if let Some(min_u) = c.tf_minimum_u_value {
                    obj["tf_minimum_u_value"] = json!(min_u);
                }
            }
            levels.push(obj);
        }
        let last = p.levels.last().expect("model has an else level");
        levels.push(json!({
            "sql_condition": "ELSE",
            "label_for_charts": "All other comparisons",
            "m_probability": last.m,
            "u_probability": last.u,
        }));
        comparisons.push(json!({
            "output_column_name": name,
            "comparison_levels": levels,
            "comparison_description": "ferrolink",
        }));
    }
    let mut rules = Vec::new();
    for rule in &s.blocking_rules {
        rules.push(json!({ "blocking_rule": rule_sql(rule)?, "sql_dialect": "duckdb" }));
    }
    let link_type = match s.link_type {
        LinkType::DedupeOnly => "dedupe_only",
        LinkType::LinkOnly => "link_only",
        LinkType::LinkAndDedupe => "link_and_dedupe",
    };
    Ok(json!({
        "link_type": link_type,
        "probability_two_random_records_match": model.probability_two_random_records_match,
        "retain_matching_columns": true,
        "retain_intermediate_calculation_columns": false,
        "additional_columns_to_retain": [],
        "sql_dialect": "duckdb",
        "em_convergence": s.training.em_convergence,
        "max_iterations": s.training.em_max_iterations,
        "unique_id_column_name": s.unique_id,
        "source_dataset_column_name": s.source_dataset_column.as_deref().unwrap_or("source_dataset"),
        "blocking_rules_to_generate_predictions": rules,
        "comparisons": comparisons,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn level(sql: &str) -> Option<Cond> {
        recognise_level(&tokenize(sql).unwrap())
    }

    #[test]
    fn recognises_library_levels() {
        assert_eq!(level("ELSE"), Some(Cond::Else));
        assert_eq!(level("\"dob_l\" IS NULL OR \"dob_r\" IS NULL"), Some(Cond::Null("dob".into())));
        assert_eq!(level("\"first_name_l\" = \"first_name_r\""), Some(Cond::Level("first_name".into(), Level::Exact)));
        assert_eq!(level("( city_l  =  city_r )"), Some(Cond::Level("city".into(), Level::Exact)));
        assert_eq!(level("levenshtein(\"dob_l\", \"dob_r\") <= 2"), Some(Cond::Level("dob".into(), Level::Levenshtein(2))));
        assert_eq!(
            level("damerau_levenshtein(\"a_l\", \"a_r\") <= 1"),
            Some(Cond::Level("a".into(), Level::DamerauLevenshtein(1)))
        );
        assert_eq!(level("jaro_similarity(\"n_l\", \"n_r\") >= 0.9"), Some(Cond::Level("n".into(), Level::Jaro(0.9))));
        assert_eq!(
            level("JARO_WINKLER_SIMILARITY(\"first name_l\", \"first name_r\") >= 0.92"),
            Some(Cond::Level("first name".into(), Level::JaroWinkler(0.92)))
        );
        assert_eq!(level("ABS(\"age_l\" - \"age_r\") <= 5"), Some(Cond::Level("age".into(), Level::AbsDiff(5.0))));
        assert_eq!(
            level("ABS(EPOCH(try_strptime(\"dob_l\", '%Y-%m-%d')) - EPOCH(try_strptime(\"dob_r\", '%Y-%m-%d'))) <= 2629800.0"),
            Some(Cond::DateDiff("dob".into(), 2629800.0))
        );
        assert_eq!(
            level("try_strptime(\"dob_l\", '%Y-%m-%d') IS NULL OR try_strptime(\"dob_r\", '%Y-%m-%d') IS NULL"),
            Some(Cond::NullUnlessDate("dob".into()))
        );
    }

    #[test]
    fn rejects_what_it_cannot_represent() {
        for sql in [
            "\"a_l\" = \"b_r\"",
            "\"a_l\" = \"a_l\"",
            "jaccard(\"n_l\", \"n_r\") >= 0.9",
            "levenshtein(\"a_l\", \"a_r\") <= 1.5",
            "levenshtein(\"a_l\", \"a_r\") < 2",
            "LOWER(\"c_l\") = LOWER(\"c_r\")",
            "(\"a_l\" = \"a_r\") AND (\"b_l\" = \"b_r\")",
            "\"first_name_l\" = \"surname_r\" AND \"first_name_r\" = \"surname_l\"",
            "array_length(list_intersect(\"arr_l\", \"arr_r\")) >= 1",
            "ABS(EPOCH(try_strptime(\"dob_l\", '%d/%m/%Y')) - EPOCH(try_strptime(\"dob_r\", '%d/%m/%Y'))) <= 2629800.0",
            "ABS(EPOCH(\"dob_l\") - EPOCH(\"dob_r\")) <= 2629800.0",
            "try_strptime(\"dob_l\", '%Y-%m-%dT%H:%M:%SZ') IS NULL OR try_strptime(\"dob_r\", '%Y-%m-%dT%H:%M:%SZ') IS NULL",
            "\"c_l\" = 'M' AND \"c_r\" = 'M'",
        ] {
            assert_eq!(level(sql), None, "{sql}");
        }
    }

    #[test]
    fn recognises_blocking_rules() {
        let mut errors = Vec::new();
        let mut notes = Vec::new();
        let rule = import_rule(
            &json!({"blocking_rule": "(l.\"first_name\" = r.\"first_name\") AND (l.\"surname\" = r.\"surname\") AND (SUBSTRING(l.dob, 1, 4) = SUBSTRING(r.dob, 1, 4))"}),
            0,
            &mut errors,
            &mut notes,
        )
        .unwrap();
        assert_eq!(crate::config::describe_rule(&rule), "first_name + surname + substr(dob,0,4)");
        let rule = import_rule(&json!("substr(l.pc, 3, 2) = substr(r.pc, 3, 2)"), 0, &mut errors, &mut notes).unwrap();
        assert_eq!(crate::config::describe_rule(&rule), "substr(pc,2,2)");
        assert!(errors.is_empty());
        for bad in ["l.a = r.b", "levenshtein(l.a, r.a) < 2", "l.a = r.a OR l.b = r.b", "l.a = l.a"] {
            assert!(import_rule(&json!(bad), 0, &mut errors, &mut notes).is_none(), "{bad}");
        }
    }

    #[test]
    fn export_then_import_round_trips() {
        let settings: Settings = serde_json::from_value(json!({
            "blocking_rules": [["a", {"column": "b", "prefix": 3}], [{"column": "b", "substr": [2, 2]}]],
            "comparisons": [
                {"column": "a", "term_frequency": true, "tf_minimum_u_value": 0.001,
                 "levels": ["exact", {"jaro_winkler": 0.9}, {"jaro": 0.8}]},
                {"column": "b", "levels": ["exact", {"levenshtein": 1}, {"damerau_levenshtein": 2}, {"abs_diff": 3.5}]}
            ]
        }))
        .unwrap();
        let params = settings
            .comparisons
            .iter()
            .map(|c| ComparisonParams {
                column: c.column.clone(),
                levels: (0..=c.levels.len())
                    .map(|i| LevelParams { label: String::new(), m: 0.1 + i as f64 * 0.01, u: 0.2 + i as f64 * 0.01 })
                    .collect(),
            })
            .collect();
        let model = Model { probability_two_random_records_match: 1e-4, comparisons: params, settings };
        let back = import(&export(&model).unwrap(), Missing::Error).unwrap().model.unwrap();
        assert_eq!(back.probability_two_random_records_match, 1e-4);
        for (a, b) in model.settings.comparisons.iter().zip(&back.settings.comparisons) {
            assert_eq!(a.column, b.column);
            assert_eq!(a.levels, b.levels);
            assert_eq!(a.term_frequency, b.term_frequency);
            assert_eq!(a.tf_minimum_u_value, b.tf_minimum_u_value);
        }
        for (a, b) in model.comparisons.iter().zip(&back.comparisons) {
            for (x, y) in a.levels.iter().zip(&b.levels) {
                assert_eq!((x.m, x.u), (y.m, y.u));
            }
        }
        let rules: Vec<String> = back.settings.blocking_rules.iter().map(crate::config::describe_rule).collect();
        assert_eq!(rules, ["a + substr(b,0,3)", "substr(b,2,2)"]);

        // A native model trims values and reads '' as missing, which the
        // Splink JSON cannot say: exporting warns. A raw model exports cleanly.
        let warnings = export_warnings(&model);
        assert_eq!(warnings.len(), 1);
        assert!(warnings[0].contains("raw_values") && warnings[0].contains("empty"), "{}", warnings[0]);
        let mut raw = model.clone();
        raw.settings.raw_values = true;
        assert!(export_warnings(&raw).is_empty());
    }

    /// Two comparisons of one column keep distinct output names through an
    /// import, an export and the gamma columns.
    #[test]
    fn comparisons_of_one_column_keep_distinct_names() {
        let level = |sql: &str| json!({"sql_condition": sql, "label_for_charts": sql, "m_probability": 0.5, "u_probability": 0.5});
        let null_level = json!({"sql_condition": "\"first_name_l\" IS NULL OR \"first_name_r\" IS NULL", "label_for_charts": "null", "is_null_level": true});
        let splink = json!({
            "link_type": "dedupe_only",
            "probability_two_random_records_match": 0.001,
            "sql_dialect": "duckdb",
            "unique_id_column_name": "unique_id",
            "blocking_rules_to_generate_predictions": [{"blocking_rule": "l.\"surname\" = r.\"surname\"", "sql_dialect": "duckdb"}],
            "comparisons": [
                {"output_column_name": "fn_exact", "comparison_levels": [null_level.clone(), level("\"first_name_l\" = \"first_name_r\""), level("ELSE")]},
                {"output_column_name": "fn_lev", "comparison_levels": [null_level.clone(), level("levenshtein(\"first_name_l\", \"first_name_r\") <= 2"), level("ELSE")]},
                {"output_column_name": "first_name", "comparison_levels": [null_level, level("\"first_name_l\" = \"first_name_r\""), level("ELSE")]},
            ],
        });
        let model = import(&splink, Missing::Error).unwrap().model.unwrap();
        let columns: Vec<&str> = model.settings.comparisons.iter().map(|c| c.column.as_str()).collect();
        assert_eq!(columns, ["first_name"; 3]);
        assert_eq!(model.settings.output_names(), ["fn_exact", "fn_lev", "first_name"]);
        // The name equal to the column is not stored.
        assert_eq!(model.settings.comparisons[2].output_column_name, None);
        let exported = export(&model).unwrap();
        let names: Vec<&str> = exported["comparisons"].as_array().unwrap().iter().map(|c| c["output_column_name"].as_str().unwrap()).collect();
        assert_eq!(names, ["fn_exact", "fn_lev", "first_name"]);

        // Native settings without names: later comparisons of a column get a suffix.
        let native: Settings = serde_json::from_value(json!({
            "blocking_rules": [["a"]],
            "comparisons": [
                {"column": "a", "levels": ["exact"]},
                {"column": "a", "levels": [{"levenshtein": 1}]},
                {"column": "b", "output_column_name": "a_2", "levels": ["exact"]},
                {"column": "a", "levels": [{"jaro": 0.9}]},
            ],
        }))
        .unwrap();
        native.validate().unwrap();
        assert_eq!(native.output_names(), ["a", "a_2", "a_2_2", "a_3"]);
    }
}
