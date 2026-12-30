//! The processor's real clock: Windows' "% Processor Performance" times the
//! nominal clock, all cores together, once a second on a thread of its own.
//! It falls when the processor throttles by heat.

use std::sync::{
    Once,
    atomic::{AtomicU32, Ordering::Relaxed},
};

use windows_sys::{
    Win32::System::Performance::{
        PDH_FMT_COUNTERVALUE, PDH_FMT_DOUBLE, PdhAddEnglishCounterW, PdhCollectQueryData, PdhGetFormattedCounterValue,
        PdhOpenQueryW,
    },
    core::w,
};

static NOW: AtomicU32 = AtomicU32::new(0);
static NOMINAL: AtomicU32 = AtomicU32::new(0);

/// MHz now and nominal; 0 while not known. The first call starts the thread.
pub(crate) fn mhz() -> (u32, u32) {
    static START: Once = Once::new();
    START.call_once(|| {
        let _ = std::thread::Builder::new().name("ow-cpu-clock".into()).spawn(watch);
    });
    (NOW.load(Relaxed), NOMINAL.load(Relaxed))
}

fn watch() {
    let mut query = std::ptr::null_mut();
    let mut counters = [std::ptr::null_mut(); 2];
    // SAFETY: Windows' own calls; the query and its counters live as long as this thread.
    unsafe {
        if PdhOpenQueryW(std::ptr::null(), 0, &mut query) != 0
            || PdhAddEnglishCounterW(query, w!("\\Processor Information(_Total)\\% Processor Performance"), 0, &mut counters[0]) != 0
            || PdhAddEnglishCounterW(query, w!("\\Processor Information(_Total)\\Processor Frequency"), 0, &mut counters[1]) != 0
        {
            return;
        }
        loop {
            // The share is one between two collections.
            if PdhCollectQueryData(query) == 0 {
                let [share, nominal] = counters.map(|counter| {
                    let mut value: PDH_FMT_COUNTERVALUE = std::mem::zeroed();
                    let ok = PdhGetFormattedCounterValue(counter, PDH_FMT_DOUBLE, std::ptr::null_mut(), &mut value) == 0;
                    if ok && value.CStatus <= 1 { value.Anonymous.doubleValue } else { 0.0 }
                });
                if share > 0.0 && nominal > 0.0 {
                    NOMINAL.store(nominal as u32, Relaxed);
                    NOW.store((share / 100.0 * nominal) as u32, Relaxed);
                }
            }
            std::thread::sleep(std::time::Duration::from_secs(1));
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_clock_of_this_processor_is_read() {
        let end = std::time::Instant::now() + std::time::Duration::from_secs(20);
        while super::mhz().0 == 0 && std::time::Instant::now() < end {
            std::thread::sleep(std::time::Duration::from_millis(200));
        }
        let (now, nominal) = super::mhz();
        println!("{now} of {nominal} MHz");
        assert!((400..8000).contains(&now) && (400..8000).contains(&nominal));
    }
}
