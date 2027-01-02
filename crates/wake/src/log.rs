//! Log lines as the rest of RaspiDR prints them: local `HH:MM:SS ` + message, one per line on stdout (the journal).

pub fn line(msg: &str) {
    let mut tm: libc::tm = unsafe { std::mem::zeroed() };
    // SAFETY: both calls only write into the locals passed to them.
    unsafe {
        let now = libc::time(std::ptr::null_mut());
        libc::localtime_r(&now, &mut tm);
    }
    println!("{:02}:{:02}:{:02} {msg}", tm.tm_hour, tm.tm_min, tm.tm_sec);
}

#[macro_export]
macro_rules! log {
    ($($arg:tt)*) => { $crate::log::line(&format!($($arg)*)) };
}
