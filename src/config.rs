//! Settings (what to block on, how to compare) and the trained model file.

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LinkType {
    /// Find duplicates within the input (all inputs are treated as one table).
    #[default]
    DedupeOnly,
    /// Only compare records that come from different `--input` files.
    LinkOnly,
    /// Compare everything with everything, remembering each record's source.
    LinkAndDedupe,
}

/// One component of a blocking key: a column, optionally reduced to a
/// substring (e.g. year of birth, postcode area).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum KeyPart {
    Column(String),
    Expr {
        column: String,
        /// First `n` characters.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        prefix: Option<usize>,
        /// `[start, length]`, zero-based, in characters.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        substr: Option<(usize, usize)>,
    },
}

impl KeyPart {
    pub fn column(&self) -> &str {
        match self {
            KeyPart::Column(c) => c,
            KeyPart::Expr { column, .. } => column,
        }
    }

    /// `(start, length)` of the substring to take, or `None` for the whole value.
    pub fn range(&self) -> Result<Option<(usize, usize)>> {
        match self {
            KeyPart::Column(_) => Ok(None),
            KeyPart::Expr { prefix: Some(_), substr: Some(_), column } => {
                bail!("blocking key on {column:?}: give `prefix` or `substr`, not both")
            }
            KeyPart::Expr { prefix: Some(n), .. } => Ok(Some((0, *n))),
            KeyPart::Expr { substr: Some(r), .. } => Ok(Some(*r)),
            KeyPart::Expr { .. } => Ok(None),
        }
    }

    pub fn is_plain_column(&self) -> bool {
        matches!(self.range(), Ok(None))
    }
}

/// Records are candidate pairs under a rule when every key part is non-null
/// and equal. A rule is the AND of its parts; the list of rules is an OR.
pub type BlockingRule = Vec<KeyPart>;

pub fn describe_rule(rule: &BlockingRule) -> String {
    let parts: Vec<String> = rule
        .iter()
        .map(|p| match p.range() {
            Ok(Some((s, n))) => format!("substr({},{s},{n})", p.column()),
            _ => p.column().to_string(),
        })
        .collect();
    parts.join(" + ")
}

/// A comparison level. Levels are tried in the order listed and the first one
/// that holds wins; anything else falls into the implicit "else" level, and a
/// null on either side is its own neutral level.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Level {
    Exact,
    /// Edit distance `<= n`.
    Levenshtein(u32),
    /// Edit distance with adjacent transpositions `<= n`.
    DamerauLevenshtein(u32),
    /// Similarity `>= t`.
    Jaro(f64),
    /// Similarity `>= t`.
    JaroWinkler(f64),
    /// Both values parse as numbers and differ by `<= x`.
    AbsDiff(f64),
    /// Both values are ISO dates (`YYYY-MM-DD`) at most `n` days apart.
    DaysWithin(f64),
}

impl Level {
    pub fn label(&self) -> String {
        match self {
            Level::Exact => "exact".into(),
            Level::Levenshtein(n) => format!("levenshtein <= {n}"),
            Level::DamerauLevenshtein(n) => format!("damerau_levenshtein <= {n}"),
            Level::Jaro(t) => format!("jaro >= {t}"),
            Level::JaroWinkler(t) => format!("jaro_winkler >= {t}"),
            Level::AbsDiff(x) => format!("abs_diff <= {x}"),
            Level::DaysWithin(n) => format!("days_within <= {n}"),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Comparison {
    pub column: String,
    /// Name of this comparison in the output (`gamma_<name>`); the column
    /// name when absent. Needed to tell two comparisons of one column apart.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_column_name: Option<String>,
    pub levels: Vec<Level>,
    /// Make exact matches on rare values count for more than exact matches on
    /// common ones (requires `exact` as the first level).
    #[serde(default)]
    pub term_frequency: bool,
    /// Floor for a value's frequency when `term_frequency` is on, so a one-off
    /// typo'd value cannot produce an enormous weight.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tf_minimum_u_value: Option<f64>,
    /// Scales the term-frequency adjustment (Splink's `tf_adjustment_weight`);
    /// 1 when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tf_adjustment_weight: Option<f64>,
    /// Read dates for `days_within` the way DuckDB's
    /// `try_strptime(value, '%Y-%m-%d')` does: the whole value must be a real
    /// calendar date (surrounding whitespace and unpadded month/day allowed).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub strict_dates: bool,
    /// With `strict_dates`: a value that is not a date counts as missing for
    /// this comparison (Splink's `invalid_dates_as_null`).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub invalid_dates_as_null: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct Training {
    /// Random pairs sampled to estimate the u probabilities.
    pub u_max_pairs: u64,
    /// One EM session runs per rule; defaults to `blocking_rules`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub em_blocking_rules: Option<Vec<BlockingRule>>,
    /// Cap on pairs per EM session (blocks are sampled beyond it).
    pub em_max_pairs: u64,
    pub em_max_iterations: usize,
    pub em_convergence: f64,
    /// Prior that two random records match. If absent it is estimated from
    /// `deterministic_rules` + `recall`, or failing that from the EM sessions.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub probability_two_random_records_match: Option<f64>,
    /// Rules that (almost) only true matches satisfy.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub deterministic_rules: Option<Vec<BlockingRule>>,
    /// Share of true matches the deterministic rules are expected to find.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub recall: Option<f64>,
    pub seed: u64,
}

impl Default for Training {
    fn default() -> Self {
        Training {
            u_max_pairs: 5_000_000,
            em_blocking_rules: None,
            em_max_pairs: 50_000_000,
            em_max_iterations: 25,
            em_convergence: 1e-4,
            probability_two_random_records_match: None,
            deterministic_rules: None,
            recall: None,
            seed: 1,
        }
    }
}

fn default_unique_id() -> String {
    "unique_id".into()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Settings {
    #[serde(default = "default_unique_id")]
    pub unique_id: String,
    #[serde(default)]
    pub link_type: LinkType,
    /// Lowercase every value on load.
    #[serde(default)]
    pub lowercase: bool,
    /// Compare values exactly as stored: no trimming, and an empty string is
    /// a value rather than a missing one (what Splink/DuckDB do).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub raw_values: bool,
    /// The input column Splink would read each record's source from when
    /// the link type is not `dedupe_only` (`source_dataset` when absent).
    /// ferrolink takes the source from the `--input` file, so with
    /// `raw_values` an input that has this column is refused.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_dataset_column: Option<String>,
    pub blocking_rules: Vec<BlockingRule>,
    pub comparisons: Vec<Comparison>,
    /// Skip blocks with more records than this (they are usually junk values
    /// such as "UNKNOWN" and cost quadratic time).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_block_size: Option<u64>,
    #[serde(default)]
    pub training: Training,
}

impl Settings {
    pub fn from_path(path: &str) -> Result<Settings> {
        let text = std::fs::read_to_string(path).with_context(|| format!("reading {path}"))?;
        // YAML is parsed into a JSON value first so enums use the same
        // `{jaro_winkler: 0.9}` shape in both formats.
        let value: serde_json::Value = if path.ends_with(".json") {
            serde_json::from_str(&text).with_context(|| format!("parsing {path}"))?
        } else {
            serde_norway::from_str(&text).with_context(|| format!("parsing {path}"))?
        };
        let settings: Settings =
            serde_json::from_value(value).with_context(|| format!("invalid settings in {path}"))?;
        settings.validate()?;
        Ok(settings)
    }

    pub fn validate(&self) -> Result<()> {
        if self.blocking_rules.is_empty() {
            bail!("settings need at least one blocking rule");
        }
        if self.comparisons.is_empty() {
            bail!("settings need at least one comparison");
        }
        let rule_sets = [
            Some(&self.blocking_rules),
            self.training.em_blocking_rules.as_ref(),
            self.training.deterministic_rules.as_ref(),
        ];
        for rule in rule_sets.into_iter().flatten().flatten() {
            if rule.is_empty() {
                bail!("a blocking rule has no key parts");
            }
            for part in rule {
                if let Some((_, 0)) = part.range()? {
                    bail!("blocking key on {:?} takes a zero-length substring", part.column());
                }
            }
        }
        for c in &self.comparisons {
            if c.levels.is_empty() {
                bail!("comparison on {:?} has no levels", c.column);
            }
            if c.output_column_name.as_ref().is_some_and(|n| n.is_empty()) {
                bail!("comparison on {:?}: output_column_name is empty", c.column);
            }
            if c.levels.len() > 250 {
                bail!("comparison on {:?} has too many levels", c.column);
            }
            if c.strict_dates && c.levels.iter().any(|l| matches!(l, Level::AbsDiff(_))) {
                bail!("comparison on {:?}: strict_dates cannot be combined with abs_diff", c.column);
            }
            if c.invalid_dates_as_null && !c.strict_dates {
                bail!("comparison on {:?}: invalid_dates_as_null needs strict_dates", c.column);
            }
            if c.tf_adjustment_weight.is_some_and(|w| !w.is_finite()) {
                bail!("comparison on {:?}: tf_adjustment_weight must be a number", c.column);
            }
            if c.term_frequency && c.levels[0] != Level::Exact {
                bail!("comparison on {:?}: term_frequency needs `exact` as the first level", c.column);
            }
        }
        if let Some(p) = self.training.probability_two_random_records_match {
            if !(p > 0.0 && p < 1.0) {
                bail!("probability_two_random_records_match must be strictly between 0 and 1");
            }
        }
        if self.training.deterministic_rules.is_some() != self.training.recall.is_some() {
            bail!("training.deterministic_rules and training.recall must be given together");
        }
        if let Some(r) = self.training.recall {
            if !(r > 0.0 && r <= 1.0) {
                bail!("training.recall must be in (0, 1]");
            }
        }
        Ok(())
    }

    /// Name of each comparison in the output, all different: its
    /// `output_column_name`, or else its column; a name that is already taken
    /// gets `_2`, `_3`, ... appended.
    pub fn output_names(&self) -> Vec<String> {
        let mut names: Vec<String> = Vec::new();
        for c in &self.comparisons {
            let base = c.output_column_name.as_deref().unwrap_or(&c.column);
            let mut name = base.to_string();
            let mut n = 2;
            while names.contains(&name) {
                name = format!("{base}_{n}");
                n += 1;
            }
            names.push(name);
        }
        names
    }

    /// Every input column the settings refer to, deduplicated, comparison
    /// columns first (their position is the comparison index).
    pub fn columns(&self) -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        let mut push = |c: &str| {
            if !out.iter().any(|x| x == c) {
                out.push(c.to_string());
            }
        };
        for c in &self.comparisons {
            push(&c.column);
        }
        let rule_sets = [
            Some(&self.blocking_rules),
            self.training.em_blocking_rules.as_ref(),
            self.training.deterministic_rules.as_ref(),
        ];
        for rule in rule_sets.into_iter().flatten().flatten() {
            for part in rule {
                push(part.column());
            }
        }
        out
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LevelParams {
    pub label: String,
    /// P(level | records match).
    pub m: f64,
    /// P(level | records do not match).
    pub u: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ComparisonParams {
    pub column: String,
    /// One entry per configured level, in order, followed by "else".
    pub levels: Vec<LevelParams>,
}

/// A trained model: the settings it was trained with plus its parameters.
/// Plain JSON, so it can be inspected and edited by hand.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Model {
    pub probability_two_random_records_match: f64,
    pub comparisons: Vec<ComparisonParams>,
    pub settings: Settings,
}

impl Model {
    pub fn from_path(path: &str) -> Result<Model> {
        let text = std::fs::read_to_string(path).with_context(|| format!("reading {path}"))?;
        let value: serde_json::Value = serde_json::from_str(&text).with_context(|| format!("parsing {path}"))?;
        if crate::splink::is_splink(&value) {
            // A Splink saved model is accepted wherever a ferrolink model is.
            let imported = crate::splink::import(&value, crate::splink::Missing::Error).with_context(|| format!("importing Splink model {path}"))?;
            for note in &imported.notes {
                crate::log!("note: {note}");
            }
            return imported.model.ok_or_else(|| {
                anyhow::anyhow!(
                    "{path}: the Splink model is not fully trained (m/u probabilities or the prior are missing: {}); \
                     convert it with `ferrolink import-splink --missing defaults`, which fills them the way Splink does \
                     when it predicts from this JSON (see `ferrolink import-splink --help` for the alternative)",
                    imported.notes.join("; ")
                )
            });
        }
        let model: Model = serde_json::from_value(value).with_context(|| format!("parsing {path}"))?;
        model.settings.validate()?;
        if model.comparisons.len() != model.settings.comparisons.len() {
            bail!("{path}: parameters do not match the settings (comparison count differs)");
        }
        for (p, c) in model.comparisons.iter().zip(&model.settings.comparisons) {
            if p.levels.len() != c.levels.len() + 1 {
                bail!("{path}: parameters for {:?} do not match its levels", c.column);
            }
        }
        Ok(model)
    }

    pub fn save(&self, path: &str) -> Result<()> {
        let text = serde_json::to_string_pretty(self)?;
        std::fs::write(path, text).with_context(|| format!("writing {path}"))
    }
}
