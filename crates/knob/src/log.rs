//! Log lines as src/knob.py prints them: local `HH:MM:SS ` + message, one per line on stdout (the journal).

fn now() -> libc::tm {
    let mut tm: libc::tm = unsafe { std::mem::zeroed() };
    // SAFETY: both calls only write into the locals passed to them.
    unsafe {
        let now = libc::time(std::ptr::null_mut());
        libc::localtime_r(&now, &mut tm);
    }
    tm
}

pub fn line(msg: &str) {
    let tm = now();
    println!("{:02}:{:02}:{:02} {msg}", tm.tm_hour, tm.tm_min, tm.tm_sec);
}

/// Local time as Python's `datetime.now().isoformat(timespec="seconds")`: `2027-01-02T00:36:12`.
pub fn timestamp() -> String {
    let tm = now();
    format!(
        "{:04}-{:02}-{:02}T{:02}:{:02}:{:02}",
        tm.tm_year + 1900,
        tm.tm_mon + 1,
        tm.tm_mday,
        tm.tm_hour,
        tm.tm_min,
        tm.tm_sec
    )
}

#[macro_export]
macro_rules! log {
    ($($arg:tt)*) => { $crate::log::line(&format!($($arg)*)) };
}
