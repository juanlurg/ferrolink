//! String similarity metrics tuned for the short strings that dominate record
//! linkage (names, dates, postcodes, emails).
//!
//! Every metric has a generic slice implementation and a `*_str` wrapper that
//! takes the byte path for ASCII input and falls back to `char`s otherwise, so
//! results are correct for any UTF-8 text while the common case stays
//! allocation-free.

use std::cell::RefCell;

/// Jaro similarity in `[0, 1]`.
pub fn jaro<T: Copy + PartialEq>(a: &[T], b: &[T]) -> f64 {
    let (la, lb) = (a.len(), b.len());
    if la == 0 && lb == 0 {
        return 1.0;
    }
    if la == 0 || lb == 0 {
        return 0.0;
    }
    let window = (la.max(lb) / 2).saturating_sub(1);

    let (matches, transpositions) = if la <= 64 && lb <= 64 {
        // Matched-position flags fit in one machine word each.
        let (mut fa, mut fb) = (0u64, 0u64);
        for i in 0..la {
            let lo = i.saturating_sub(window);
            let hi = (i + window + 1).min(lb);
            for j in lo..hi {
                if (fb >> j) & 1 == 0 && a[i] == b[j] {
                    fa |= 1 << i;
                    fb |= 1 << j;
                    break;
                }
            }
        }
        let m = fa.count_ones();
        let mut t = 0u32;
        while fa != 0 {
            if a[fa.trailing_zeros() as usize] != b[fb.trailing_zeros() as usize] {
                t += 1;
            }
            fa &= fa - 1;
            fb &= fb - 1;
        }
        (m, t / 2)
    } else {
        let mut fa = vec![false; la];
        let mut fb = vec![false; lb];
        let mut m = 0u32;
        for i in 0..la {
            let lo = i.saturating_sub(window);
            let hi = (i + window + 1).min(lb);
            for j in lo..hi {
                if !fb[j] && a[i] == b[j] {
                    fa[i] = true;
                    fb[j] = true;
                    m += 1;
                    break;
                }
            }
        }
        let mut t = 0u32;
        let mut j = 0;
        for i in 0..la {
            if fa[i] {
                while !fb[j] {
                    j += 1;
                }
                if a[i] != b[j] {
                    t += 1;
                }
                j += 1;
            }
        }
        (m, t / 2)
    };

    if matches == 0 {
        return 0.0;
    }
    let m = matches as f64;
    (m / la as f64 + m / lb as f64 + (m - transpositions as f64) / m) / 3.0
}

/// Winkler's adjustment: boost a Jaro score by up to 4 characters of common
/// prefix (scaling 0.1), applied only when the score exceeds 0.7.
fn winkler<T: Copy + PartialEq>(j: f64, a: &[T], b: &[T]) -> f64 {
    if j <= 0.7 {
        return j;
    }
    let prefix = a.iter().zip(b).take(4).take_while(|(x, y)| x == y).count();
    // Fused, as DuckDB's jaro_winkler_similarity evaluates it: with a separate
    // multiply and add the last bit can differ, which flips `>= 0.92` for
    // scores that are exactly on a threshold.
    (prefix as f64 * 0.1).mul_add(1.0 - j, j)
}

thread_local! {
    /// Scratch table of "positions of this byte" bitmasks for the bit-parallel
    /// algorithms. Always all-zero between calls: users clear what they set.
    static MASKS: RefCell<[u64; 256]> = const { RefCell::new([0; 256]) };
}

/// Jaro for byte strings. Up to 64 bytes a side it runs without
/// data-dependent branches: `b`'s character positions become bitmasks, and
/// each character of `a` claims the lowest free matching position in its window.
pub fn jaro_bytes(a: &[u8], b: &[u8]) -> f64 {
    let (la, lb) = (a.len(), b.len());
    if la == 0 || lb == 0 || la > 64 || lb > 64 {
        return jaro(a, b);
    }
    let window = (la.max(lb) / 2).saturating_sub(1);
    let (mut fa, mut fb) = MASKS.with_borrow_mut(|masks| {
        for (j, &c) in b.iter().enumerate() {
            masks[c as usize] |= 1 << j;
        }
        let (mut fa, mut fb) = (0u64, 0u64);
        for (i, &c) in a.iter().enumerate() {
            let lo = i.saturating_sub(window);
            let hi = (i + window + 1).min(lb);
            let in_window = if lo < hi { (u64::MAX >> (64 - (hi - lo))) << lo } else { 0 };
            let candidates = masks[c as usize] & in_window & !fb;
            let lowest = candidates & candidates.wrapping_neg();
            fb |= lowest;
            fa |= ((lowest != 0) as u64) << i;
        }
        for &c in b {
            masks[c as usize] = 0;
        }
        (fa, fb)
    });
    let matches = fa.count_ones();
    if matches == 0 {
        return 0.0;
    }
    let mut out_of_order = 0u32;
    while fa != 0 {
        out_of_order += (a[fa.trailing_zeros() as usize] != b[fb.trailing_zeros() as usize]) as u32;
        fa &= fa - 1;
        fb &= fb - 1;
    }
    let m = matches as f64;
    (m / la as f64 + m / lb as f64 + (m - (out_of_order / 2) as f64) / m) / 3.0
}

/// Levenshtein distance for byte strings, capped at `max + 1`. Uses the
/// Myers/Hyyrö bit-vector algorithm when the shorter side fits in a word.
pub fn levenshtein_bounded_bytes(a: &[u8], b: &[u8], max: u32) -> u32 {
    let (a, b) = strip_common_affixes(a, b);
    let (pattern, text) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    let m = pattern.len();
    if text.len() - m > max as usize {
        return max + 1;
    }
    if m == 0 {
        return text.len() as u32;
    }
    if max <= 2 {
        return small_distance(pattern, text, max);
    }
    if m > 64 {
        return levenshtein_bounded(pattern, text, max);
    }
    let distance = MASKS.with_borrow_mut(|masks| {
        for (i, &c) in pattern.iter().enumerate() {
            masks[c as usize] |= 1 << i;
        }
        let top = 1u64 << (m - 1);
        let (mut pv, mut mv) = (u64::MAX, 0u64);
        let mut score = m as u32;
        for &c in text {
            let eq = masks[c as usize];
            let xv = eq | mv;
            let xh = ((eq & pv).wrapping_add(pv) ^ pv) | eq;
            let ph = mv | !(xh | pv);
            let mh = pv & xh;
            score += (ph & top != 0) as u32;
            score -= (mh & top != 0) as u32;
            let ph = (ph << 1) | 1;
            pv = (mh << 1) | !(xv | ph);
            mv = ph & xv;
        }
        for &c in pattern {
            masks[c as usize] = 0;
        }
        score
    });
    distance.min(max + 1)
}

/// Levenshtein distance capped at `max + 1` for `max <= 2`, by case analysis
/// instead of dynamic programming. Expects what `strip_common_affixes` leaves
/// behind: `short` is not empty and not longer than `long`, at most `max`
/// shorter, and the two differ in both their first and their last character.
///
/// With both ends mismatching, each end needs an edit of its own (unless one
/// string is a single character), so two edits can only be: both ends
/// substituted; one end substituted and a character added at the other; or a
/// character added at each end of the longer string (dropping one end of the
/// shorter and adding one to the other, when the lengths are equal).
#[inline]
fn small_distance(short: &[u8], long: &[u8], max: u32) -> u32 {
    let (m, n) = (short.len(), long.len());
    // The first characters differ, so the distance is at least 1.
    if max == 0 {
        return 1;
    }
    if n == 1 {
        // One character against another.
        return 1;
    }
    // From here the distance is at least 2: one edit is a single substitution
    // or insertion, and stripping would have left at most one character.
    if max == 1 {
        return 2;
    }
    let two = match n - m {
        0 => short[1..m - 1] == long[1..m - 1] || short[1..] == long[..m - 1] || short[..m - 1] == long[1..],
        1 => short[..m - 1] == long[1..m] || short[1..] == long[1..m],
        _ => short == &long[1..m + 1],
    };
    if two { 2 } else { 3 }
}

fn strip_common_affixes<'a, T: PartialEq>(mut a: &'a [T], mut b: &'a [T]) -> (&'a [T], &'a [T]) {
    let p = a.iter().zip(b).take_while(|(x, y)| x == y).count();
    a = &a[p..];
    b = &b[p..];
    let s = a.iter().rev().zip(b.iter().rev()).take_while(|(x, y)| x == y).count();
    (&a[..a.len() - s], &b[..b.len() - s])
}

/// Levenshtein distance, capped: returns `max + 1` as soon as the distance is
/// known to exceed `max`.
pub fn levenshtein_bounded<T: Copy + PartialEq>(a: &[T], b: &[T], max: u32) -> u32 {
    let (a, b) = strip_common_affixes(a, b);
    // `a` is the shorter side and indexes the DP row.
    let (a, b) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    let (la, lb) = (a.len(), b.len());
    if lb - la > max as usize {
        return max + 1;
    }
    if la == 0 {
        return lb as u32;
    }

    let mut stack = [0u32; 64];
    let mut heap;
    let row: &mut [u32] = if la < 64 {
        &mut stack[..=la]
    } else {
        heap = vec![0u32; la + 1];
        &mut heap
    };
    for (i, r) in row.iter_mut().enumerate() {
        *r = i as u32;
    }
    for (j, &cb) in b.iter().enumerate() {
        let mut diag = row[0];
        row[0] = j as u32 + 1;
        let mut row_min = row[0];
        for i in 0..la {
            let sub = diag + (a[i] != cb) as u32;
            diag = row[i + 1];
            let v = sub.min(row[i] + 1).min(diag + 1);
            row[i + 1] = v;
            row_min = row_min.min(v);
        }
        if row_min > max {
            return max + 1;
        }
    }
    row[la].min(max + 1)
}

thread_local! {
    static DL_SCRATCH: RefCell<(Vec<u32>, Vec<u32>)> = const { RefCell::new((Vec::new(), Vec::new())) };
}

/// True (unrestricted) Damerau-Levenshtein distance: insertions, deletions,
/// substitutions and transpositions of adjacent characters. `index` maps a
/// symbol to a slot in `0..alphabet`.
fn damerau_impl<T: Copy + PartialEq>(
    a: &[T],
    b: &[T],
    alphabet: usize,
    index: impl Fn(T) -> usize,
) -> u32 {
    let (a, b) = strip_common_affixes(a, b);
    let (la, lb) = (a.len(), b.len());
    if la == 0 {
        return lb as u32;
    }
    if lb == 0 {
        return la as u32;
    }
    DL_SCRATCH.with(|cell| {
        let (d, last_row) = &mut *cell.borrow_mut();
        let w = lb + 2;
        d.clear();
        d.resize((la + 2) * w, 0);
        last_row.clear();
        last_row.resize(alphabet, 0);
        let inf = (la + lb) as u32;
        d[0] = inf;
        for i in 0..=la {
            d[(i + 1) * w] = inf;
            d[(i + 1) * w + 1] = i as u32;
        }
        for j in 0..=lb {
            d[j + 1] = inf;
            d[w + j + 1] = j as u32;
        }
        for i in 1..=la {
            let mut last_col = 0usize;
            for j in 1..=lb {
                let k = last_row[index(b[j - 1])] as usize;
                let l = last_col;
                let cost = if a[i - 1] == b[j - 1] {
                    last_col = j;
                    0
                } else {
                    1
                };
                let sub = d[i * w + j] + cost;
                let ins = d[(i + 1) * w + j] + 1;
                let del = d[i * w + j + 1] + 1;
                let trans = d[k * w + l] + (i - k - 1) as u32 + 1 + (j - l - 1) as u32;
                d[(i + 1) * w + j + 1] = sub.min(ins).min(del).min(trans);
            }
            last_row[index(a[i - 1])] = i as u32;
        }
        d[(la + 1) * w + lb + 1]
    })
}

/// Jaro-Winkler for byte strings where one byte is one character.
pub fn jaro_winkler_bytes(a: &[u8], b: &[u8]) -> f64 {
    winkler(jaro_bytes(a, b), a, b)
}

/// Damerau-Levenshtein for byte strings where one byte is one character.
pub fn damerau_levenshtein_bytes(a: &[u8], b: &[u8]) -> u32 {
    damerau_impl(a, b, 256, |c| c as usize)
}

pub fn jaro_str(a: &str, b: &str) -> f64 {
    if a.is_ascii() && b.is_ascii() {
        jaro_bytes(a.as_bytes(), b.as_bytes())
    } else {
        let (a, b): (Vec<char>, Vec<char>) = (a.chars().collect(), b.chars().collect());
        jaro(&a, &b)
    }
}

/// Jaro-Winkler similarity in `[0, 1]`.
pub fn jaro_winkler_str(a: &str, b: &str) -> f64 {
    if a.is_ascii() && b.is_ascii() {
        jaro_winkler_bytes(a.as_bytes(), b.as_bytes())
    } else {
        let (a, b): (Vec<char>, Vec<char>) = (a.chars().collect(), b.chars().collect());
        winkler(jaro(&a, &b), &a, &b)
    }
}

/// Levenshtein distance, or `max + 1` if it is larger than `max`.
pub fn levenshtein_bounded_str(a: &str, b: &str, max: u32) -> u32 {
    if a.is_ascii() && b.is_ascii() {
        levenshtein_bounded_bytes(a.as_bytes(), b.as_bytes(), max)
    } else {
        let (a, b): (Vec<char>, Vec<char>) = (a.chars().collect(), b.chars().collect());
        levenshtein_bounded(&a, &b, max)
    }
}

pub fn damerau_levenshtein_str(a: &str, b: &str) -> u32 {
    if a.is_ascii() && b.is_ascii() {
        damerau_levenshtein_bytes(a.as_bytes(), b.as_bytes())
    } else {
        // Map the symbols of `a` to dense slots; anything else shares one
        // extra slot that is never written, which is what the algorithm needs.
        let (a, b): (Vec<char>, Vec<char>) = (a.chars().collect(), b.chars().collect());
        let mut alphabet: Vec<char> = a.clone();
        alphabet.sort_unstable();
        alphabet.dedup();
        let n = alphabet.len();
        damerau_impl(&a, &b, n + 1, |c| alphabet.binary_search(&c).unwrap_or(n))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Small deterministic generator so the tests need no extra dependency.
    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            self.0 >> 33
        }
        fn word(&mut self, alphabet: &[char], max_len: u64) -> String {
            let len = self.next() % (max_len + 1);
            (0..len).map(|_| alphabet[(self.next() % alphabet.len() as u64) as usize]).collect()
        }
    }

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-12
    }

    #[test]
    fn known_values() {
        assert!(close(jaro_str("martha", "marhta"), 0.9444444444444445));
        assert!(close(jaro_winkler_str("martha", "marhta"), 0.9611111111111111));
        assert!(close(jaro_winkler_str("dixon", "dicksonx"), 0.8133333333333332));
        assert_eq!(levenshtein_bounded_str("kitten", "sitting", 10), 3);
        assert_eq!(levenshtein_bounded_str("kitten", "sitting", 1), 2);
        assert_eq!(damerau_levenshtein_str("ca", "abc"), 2);
        assert_eq!(damerau_levenshtein_str("smith", "simth"), 1);
        assert_eq!(levenshtein_bounded_str("josé", "jose", 5), 1);
        assert_eq!(damerau_levenshtein_str("joés", "josé", ), 1);
    }

    #[test]
    fn agrees_with_reference_implementation() {
        let ascii: Vec<char> = "abcde".chars().collect();
        let unicode: Vec<char> = "abñé日".chars().collect();
        let mut rng = Lcg(42);
        for round in 0..200_000 {
            let (alphabet, max_len) = match round % 4 {
                0 => (&ascii, 8),
                1 => (&ascii, 80), // straddles the 64-symbol limit of the fast paths
                2 => (&unicode, 8),
                _ => (&ascii, 3),
            };
            let a = rng.word(alphabet, max_len);
            let b = rng.word(alphabet, max_len);
            assert!(close(jaro_str(&a, &b), strsim::jaro(&a, &b)), "jaro {a:?} {b:?}");
            assert!(
                close(jaro_winkler_str(&a, &b), strsim::jaro_winkler(&a, &b)),
                "jaro_winkler {a:?} {b:?}"
            );
            let lev = strsim::levenshtein(&a, &b) as u32;
            assert_eq!(levenshtein_bounded_str(&a, &b, 1000), lev, "lev {a:?} {b:?}");
            for max in 0..4 {
                assert_eq!(levenshtein_bounded_str(&a, &b, max), lev.min(max + 1), "lev≤{max} {a:?} {b:?}");
            }
            assert_eq!(
                damerau_levenshtein_str(&a, &b),
                strsim::damerau_levenshtein(&a, &b) as u32,
                "damerau {a:?} {b:?}"
            );
        }
    }
}

#[cfg(test)]
mod small_distance_tests {
    use super::*;

    /// Every pair of strings up to six characters over a three-letter
    /// alphabet, against the plain dynamic-programming implementation.
    #[test]
    fn bounded_levenshtein_is_exact_for_small_bounds() {
        let mut words: Vec<Vec<u8>> = vec![Vec::new()];
        let mut start = 0;
        for _ in 0..6 {
            let end = words.len();
            for i in start..end {
                for c in b"abc" {
                    let mut w = words[i].clone();
                    w.push(*c);
                    words.push(w);
                }
            }
            start = end;
        }
        let mut checked = [0u64; 4];
        for a in &words {
            for b in &words {
                let exact = levenshtein_bounded(a, b, 1000);
                for max in 0..=3 {
                    assert_eq!(levenshtein_bounded_bytes(a, b, max), exact.min(max + 1), "{a:?} {b:?} max {max}");
                }
                checked[exact.min(3) as usize] += 1;
            }
        }
        assert!(checked.iter().all(|&c| c > 1000), "{checked:?}");
    }
}

#[cfg(test)]
mod timing {
    use super::*;

    /// `cargo test --release timing -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn per_call_cost() {
        let names = ["james", "patricia", "robert", "jennifer", "michael", "elizabeth", "smith", "rodriguez", "nguyen", "hernandez", "lee", "thompson"];
        let dates = ["1987-03-12", "1954-11-30", "2001-07-04", "1987-08-12", "1966-01-23", "1990-12-09"];
        let emails = ["boustia48213@gmail.com", "keechaley7731@hotmail.com", "voudeeton90112@gmail.com", "mija3@aol.com", "stouheeman55120@outlook.com"];
        let time = |label: &str, f: &dyn Fn() -> u64| {
            let start = std::time::Instant::now();
            let mut sink = 0u64;
            let rounds = 200_000;
            for _ in 0..rounds {
                sink = sink.wrapping_add(f());
            }
            println!("{label:24} {:6.1} ns/call ({sink})", start.elapsed().as_nanos() as f64 / rounds as f64);
        };
        let pairs = |set: &'static [&'static str]| -> Vec<(&'static str, &'static str)> {
            set.iter().flat_map(|a| set.iter().filter(move |b| *b != a).map(move |b| (*a, *b))).collect()
        };
        let (n, d, e) = (pairs(Box::leak(Box::new(names))), pairs(Box::leak(Box::new(dates))), pairs(Box::leak(Box::new(emails))));
        let per = |v: &Vec<(&str, &str)>| v.len() as f64;
        println!("pairs per round: names {} dates {} emails {}", per(&n), per(&d), per(&e));
        time("jaro_winkler names", &|| n.iter().map(|(a, b)| (jaro_winkler_str(std::hint::black_box(a), b) * 1e6) as u64).sum());
        time("levenshtein<=2 dates", &|| d.iter().map(|(a, b)| levenshtein_bounded_str(std::hint::black_box(a), b, 2) as u64).sum());
        time("levenshtein<=2 emails", &|| e.iter().map(|(a, b)| levenshtein_bounded_str(std::hint::black_box(a), b, 2) as u64).sum());
    }
}

#[cfg(test)]
mod small_distance_random_tests {
    use super::*;
    use crate::blocking::mix64;

    /// Random longer strings a few edits apart (lengths up to ~80, so both the
    /// short and the over-64 paths are hit), bounds 0..=4, against the plain
    /// dynamic-programming implementation; also the `&str` entry point with
    /// non-ASCII text.
    #[test]
    fn bounded_levenshtein_matches_reference_on_random_edits() {
        let mut seed = 99u64;
        let mut next = move |n: u64| {
            seed = mix64(seed);
            seed % n
        };
        let alphabets: [&[u8]; 3] = [b"ab", b"abcdefgh", b"0123456789-"];
        let wide: Vec<char> = "aébñüß日本".chars().collect();
        let mut seen = [0u64; 6];
        for round in 0..400_000u64 {
            let alpha = alphabets[(round % 3) as usize];
            let len = match next(4) {
                0 => next(4),
                1 => 5 + next(12),
                2 => 10,
                _ => 55 + next(25),
            } as usize;
            let a: Vec<u8> = (0..len).map(|_| alpha[next(alpha.len() as u64) as usize]).collect();
            let mut b = a.clone();
            for _ in 0..next(5) {
                let pos = if b.is_empty() { 0 } else { next(b.len() as u64 + 1) as usize };
                match next(4) {
                    0 => b.insert(pos.min(b.len()), alpha[next(alpha.len() as u64) as usize]),
                    1 if !b.is_empty() => {
                        b.remove(pos.min(b.len() - 1));
                    }
                    2 if b.len() >= 2 => {
                        let p = pos.min(b.len() - 2);
                        b.swap(p, p + 1);
                    }
                    _ if !b.is_empty() => {
                        let p = pos.min(b.len() - 1);
                        b[p] = alpha[next(alpha.len() as u64) as usize];
                    }
                    _ => {}
                }
            }
            let exact = levenshtein_bounded(&a, &b, 1000);
            seen[exact.min(5) as usize] += 1;
            for max in 0..=4 {
                assert_eq!(levenshtein_bounded_bytes(&a, &b, max), exact.min(max + 1), "{a:?} {b:?} max {max}");
                assert_eq!(levenshtein_bounded_bytes(&b, &a, max), exact.min(max + 1), "{b:?} {a:?} max {max}");
            }
            if round % 8 == 0 {
                // Same edit script over a non-ASCII alphabet through the &str path.
                let map = |v: &[u8]| -> String { v.iter().map(|&c| wide[c as usize % wide.len()]).collect() };
                let (sa, sb) = (map(&a), map(&b));
                let (ca, cb): (Vec<char>, Vec<char>) = (sa.chars().collect(), sb.chars().collect());
                let e = levenshtein_bounded(&ca, &cb, 1000);
                for max in 0..=3 {
                    assert_eq!(levenshtein_bounded_str(&sa, &sb, max), e.min(max + 1));
                }
            }
        }
        assert!(seen.iter().all(|&c| c > 1000), "{seen:?}");
    }
}
