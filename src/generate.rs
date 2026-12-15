//! Synthetic people data with known duplicates, for testing and benchmarking.
//!
//! Each entity gets one or more records; every record is an independently
//! corrupted copy (typos, missing values, changed city/email/surname). The
//! `cluster` column holds the true entity so accuracy can be measured.

use std::sync::Arc;

use anyhow::Result;
use arrow_array::{ArrayRef, Int64Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};

use crate::blocking::mix64;
use crate::sink::Sink;

const FIRST_NAMES: &str = "james mary john patricia robert jennifer michael linda william elizabeth david barbara \
richard susan joseph jessica thomas sarah charles karen christopher nancy daniel lisa matthew betty anthony margaret \
mark sandra donald ashley steven kimberly paul emily andrew donna joshua michelle kenneth carol kevin amanda brian \
dorothy george melissa edward deborah ronald stephanie timothy rebecca jason sharon jeffrey laura ryan cynthia jacob \
kathleen gary amy nicholas shirley eric angela jonathan helen stephen anna larry brenda justin pamela scott nicole \
brandon emma benjamin samantha samuel katherine gregory christine frank debra alexander rachel raymond catherine \
patrick carolyn jack janet dennis ruth jerry maria tyler heather aaron diane jose virginia adam julie henry joyce";

const SURNAMES: &str = "smith johnson williams brown jones garcia miller davis rodriguez martinez hernandez lopez \
gonzalez wilson anderson thomas taylor moore jackson martin lee perez thompson white harris sanchez clark ramirez \
lewis robinson walker young allen king wright scott torres nguyen hill flores green adams nelson baker hall rivera \
campbell mitchell carter roberts gomez phillips evans turner diaz parker cruz edwards collins reyes stewart morris \
morales murphy cook rogers gutierrez ortiz morgan cooper peterson bailey reed kelly howard ramos kim cox ward \
richardson watson brooks chavez wood james bennett gray mendoza ruiz hughes price alvarez castillo sanders patel";

const CITIES: &str = "london birmingham manchester leeds glasgow liverpool newcastle sheffield bristol edinburgh \
leicester coventry bradford cardiff belfast nottingham hull stoke southampton derby portsmouth brighton plymouth \
wolverhampton reading aberdeen northampton luton swindon york";

const DOMAINS: [&str; 8] =
    ["gmail.com", "yahoo.com", "hotmail.com", "outlook.com", "icloud.com", "aol.com", "proton.me", "mail.com"];

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = mix64(self.0);
        self.0
    }

    fn below(&mut self, n: u64) -> u64 {
        ((self.next() >> 32) * n) >> 32
    }

    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// A vocabulary sampled with Zipf-distributed popularity, like real names.
struct Vocabulary {
    words: Vec<String>,
    cumulative: Vec<f64>,
}

impl Vocabulary {
    /// `seed_words` take the most popular ranks; the rest are pronounceable
    /// made-up words until there are `size` in total.
    fn new(seed_words: &str, size: usize, rng: &mut Rng) -> Vocabulary {
        const ONSETS: [&str; 20] =
            ["b", "c", "d", "f", "g", "h", "j", "k", "l", "m", "n", "p", "r", "s", "t", "v", "w", "br", "st", "ch"];
        const VOWELS: [&str; 8] = ["a", "e", "i", "o", "u", "ia", "ou", "ee"];
        const CODAS: [&str; 10] = ["", "", "n", "r", "s", "l", "son", "ton", "man", "ley"];
        let mut words: Vec<String> = seed_words.split_whitespace().map(String::from).collect();
        let mut seen: std::collections::HashSet<String> = words.iter().cloned().collect();
        while words.len() < size {
            let mut w = String::new();
            for _ in 0..2 + rng.below(2) {
                w.push_str(ONSETS[rng.below(20) as usize]);
                w.push_str(VOWELS[rng.below(8) as usize]);
            }
            w.push_str(CODAS[rng.below(10) as usize]);
            if seen.insert(w.clone()) {
                words.push(w);
            }
        }
        words.truncate(size);
        let mut total = 0.0;
        let cumulative = (0..words.len())
            .map(|rank| {
                total += 1.0 / (rank as f64 + 1.0);
                total
            })
            .collect();
        Vocabulary { words, cumulative }
    }

    fn sample(&self, rng: &mut Rng) -> &str {
        let x = rng.unit() * self.cumulative[self.cumulative.len() - 1];
        let i = self.cumulative.partition_point(|&c| c < x);
        &self.words[i.min(self.words.len() - 1)]
    }
}

/// One random edit: substitute, delete, insert or swap adjacent characters.
fn typo(s: &str, alphabet: &[u8], rng: &mut Rng) -> String {
    let mut b: Vec<u8> = s.as_bytes().to_vec();
    if b.is_empty() {
        return s.to_string();
    }
    let i = rng.below(b.len() as u64) as usize;
    let c = alphabet[rng.below(alphabet.len() as u64) as usize];
    match rng.below(4) {
        0 => b[i] = c,
        1 if b.len() > 1 => {
            b.remove(i);
        }
        2 => b.insert(i, c),
        _ if i + 1 < b.len() => b.swap(i, i + 1),
        _ => b[i] = c,
    }
    String::from_utf8(b).unwrap_or_else(|_| s.to_string())
}

fn date_from_days(days: i64) -> String {
    // Inverse of the civil-days conversion (Howard Hinnant's algorithm).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + if m <= 2 { 1 } else { 0 };
    format!("{y:04}-{m:02}-{d:02}")
}

struct Record {
    cluster: i64,
    fields: [Option<String>; 5],
}

pub const COLUMNS: [&str; 5] = ["first_name", "surname", "dob", "city", "email"];

pub fn generate(rows: usize, seed: u64, output: &str) -> Result<()> {
    let mut rng = Rng(seed);
    let first_names = Vocabulary::new(FIRST_NAMES, 4_000.min(rows.max(200)), &mut rng);
    let surnames = Vocabulary::new(SURNAMES, 40_000.min(rows.max(200)), &mut rng);
    let cities = Vocabulary::new(CITIES, 400.min(rows.max(30)), &mut rng);
    let handles = Vocabulary::new("", 20_000, &mut rng);
    const LETTERS: &[u8] = b"abcdefghijklmnopqrstuvwxyz";
    const DIGITS: &[u8] = b"0123456789";

    let mut records: Vec<Record> = Vec::with_capacity(rows);
    let mut cluster = 0i64;
    while records.len() < rows {
        let first = first_names.sample(&mut rng).to_string();
        let last = surnames.sample(&mut rng).to_string();
        let dob = date_from_days(-10_957 + rng.below(24_000) as i64); // 1940 .. 2005
        let city = cities.sample(&mut rng).to_string();
        // Handles are unrelated to the name: an email derived from the name
        // would make the email and name comparisons agree together on
        // non-matches, which the model assumes does not happen.
        let handle = |rng: &mut Rng| {
            format!("{}{}@{}", handles.sample(rng), rng.below(100_000), DOMAINS[rng.below(8) as usize])
        };
        let email = handle(&mut rng);

        let copies = match rng.unit() {
            x if x < 0.55 => 1,
            x if x < 0.83 => 2,
            x if x < 0.94 => 3,
            x if x < 0.98 => 4,
            _ => 5,
        };
        for _ in 0..copies {
            if records.len() == rows {
                break;
            }
            let first_name = match rng.unit() {
                x if x < 0.03 => None,
                x if x < 0.11 => Some(typo(&first, LETTERS, &mut rng)),
                _ => Some(first.clone()),
            };
            let surname = match rng.unit() {
                x if x < 0.02 => None,
                x if x < 0.08 => Some(typo(&last, LETTERS, &mut rng)),
                x if x < 0.11 => Some(surnames.sample(&mut rng).to_string()), // changed name
                _ => Some(last.clone()),
            };
            let dob = match rng.unit() {
                x if x < 0.03 => None,
                x if x < 0.07 => {
                    // Mistype one digit, leaving the dashes alone.
                    let mut b = dob.clone().into_bytes();
                    let i = [0, 1, 2, 3, 5, 6, 8, 9][rng.below(8) as usize];
                    b[i] = DIGITS[rng.below(10) as usize];
                    Some(String::from_utf8(b).unwrap())
                }
                _ => Some(dob.clone()),
            };
            let city = match rng.unit() {
                x if x < 0.08 => None,
                x if x < 0.16 => Some(cities.sample(&mut rng).to_string()), // moved
                _ => Some(city.clone()),
            };
            let email = match rng.unit() {
                x if x < 0.20 => None,
                x if x < 0.25 => Some(typo(&email, LETTERS, &mut rng)),
                x if x < 0.32 => Some(handle(&mut rng)), // a second address
                _ => Some(email.clone()),
            };
            records.push(Record { cluster, fields: [first_name, surname, dob, city, email] });
        }
        cluster += 1;
    }

    // Shuffle so duplicates are not neighbours.
    for i in (1..records.len()).rev() {
        let j = rng.below(i as u64 + 1) as usize;
        records.swap(i, j);
    }

    let mut fields = vec![Field::new("unique_id", DataType::Int64, false)];
    fields.extend(COLUMNS.iter().map(|c| Field::new(*c, DataType::Utf8, true)));
    fields.push(Field::new("cluster", DataType::Int64, false));
    let schema = Arc::new(Schema::new(fields));
    let mut sink = Sink::create(output, schema.clone())?;
    for (chunk_no, chunk) in records.chunks(1 << 18).enumerate() {
        let start = (chunk_no << 18) as i64;
        let mut columns: Vec<ArrayRef> = vec![Arc::new(Int64Array::from_iter_values(start..start + chunk.len() as i64))];
        for f in 0..5 {
            columns.push(Arc::new(StringArray::from_iter(chunk.iter().map(|r| r.fields[f].as_deref()))));
        }
        columns.push(Arc::new(Int64Array::from_iter_values(chunk.iter().map(|r| r.cluster))));
        sink.write(&RecordBatch::try_new(schema.clone(), columns)?)?;
    }
    sink.finish()
}
