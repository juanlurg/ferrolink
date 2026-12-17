//! Fine-grained stage timers: wall and process CPU seconds per named span,
//! reported under `detail` in the JSON summary.

use std::sync::Mutex;
use std::time::Instant;

static DETAIL: Mutex<Vec<(String, f64, f64)>> = Mutex::new(Vec::new());

/// User + system CPU seconds used by the whole process so far.
#[cfg(unix)]
pub fn cpu_seconds() -> f64 {
    // SAFETY: `rusage` is plain integers, for which all-zero is a valid
    // value, and getrusage only writes into the struct it is given.
    let mut ru: libc::rusage = unsafe { std::mem::zeroed() };
    if unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut ru) } != 0 {
        return 0.0;
    }
    let tv = |t: libc::timeval| t.tv_sec as f64 + t.tv_usec as f64 / 1e6;
    tv(ru.ru_utime) + tv(ru.ru_stime)
}

/// CPU seconds used by the calling thread so far.
#[cfg(unix)]
pub fn thread_cpu_seconds() -> f64 {
    let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: clock_gettime only writes into the timespec it is given.
    if unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut ts) } != 0 {
        return 0.0;
    }
    ts.tv_sec as f64 + ts.tv_nsec as f64 / 1e9
}

/// CPU time is only measured on Unix; elsewhere every CPU figure in the
/// summary reads 0 and the wall-clock figures are unaffected.
#[cfg(not(unix))]
pub fn cpu_seconds() -> f64 {
    0.0
}

#[cfg(not(unix))]
pub fn thread_cpu_seconds() -> f64 {
    0.0
}

/// Adds `wall` and `cpu` seconds to the span called `name`.
pub fn add(name: &str, wall: f64, cpu: f64) {
    let mut detail = DETAIL.lock().unwrap();
    match detail.iter_mut().find(|d| d.0 == name) {
        Some(d) => {
            d.1 += wall;
            d.2 += cpu;
        }
        None => detail.push((name.to_string(), wall, cpu)),
    }
}

/// Records wall and process CPU time from creation to drop.
pub struct Span {
    name: String,
    start: Instant,
    cpu: f64,
}

pub fn span(name: impl Into<String>) -> Span {
    Span { name: name.into(), start: Instant::now(), cpu: cpu_seconds() }
}

impl Drop for Span {
    fn drop(&mut self) {
        add(&self.name, self.start.elapsed().as_secs_f64(), cpu_seconds() - self.cpu);
    }
}

/// `{name: [wall, cpu]}` for every span recorded so far, in first-seen order.
pub fn detail() -> serde_json::Value {
    let round = |x: f64| (x * 1000.0).round() / 1000.0;
    let map: serde_json::Map<String, serde_json::Value> = DETAIL
        .lock()
        .unwrap()
        .iter()
        .map(|(name, wall, cpu)| (name.clone(), serde_json::json!([round(*wall), round(*cpu)])))
        .collect();
    serde_json::Value::Object(map)
}
