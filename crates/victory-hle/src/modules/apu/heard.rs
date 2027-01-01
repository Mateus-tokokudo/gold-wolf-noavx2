//! Sound that was decoded a moment ago.
//!
//! Titles play the same few seconds over and over: the loops of engines, tyres,
//! rain and crowds, and one shot from many voices. Measured over a city drive,
//! a third of all packets came again within seconds with the same packets
//! before them, and two thirds were equal by themselves. What a packet decodes
//! to is kept for a while and copied when it comes again.
//!
//! A packet's sound depends on the packets before it. In the music form (CELT)
//! less and less: the predicted part of the band energies halves with every
//! 20 ms. There a packet is known by itself and the [`LOOK`] before it, so loops
//! are found wherever they are joined. In the speech form (SILK, and the mix of
//! both) the level is told as a step from the packet before: after a pause one
//! that started late is off by as much as the sound itself. There, and near the
//! start of a stream, a packet is known only by all that came before it.
//!
//! A copied packet does not go through the stream's decoder. When the next
//! unknown one comes, the decoder first takes the packets it missed, or starts
//! anew with the last [`LOOK`] ([`LOOK_SPEECH`]): never more work than was saved
//! before.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Instant;

use opus_pure::OpusDecoder;

use super::MAX_FRAMES;

/// Room for decoded sound in MiB (`OPUS_REUSE_MIB`, the host's live switch);
/// 0 = every packet is decoded.
pub static ROOM_MIB: AtomicU32 = AtomicU32::new(0);

/// How many packets back a packet's sound is taken to depend on.
pub(super) const LOOK: usize = 16;
/// The same where a decoder starts anew in the speech form.
const LOOK_SPEECH: usize = 48;
/// Shorter packets lean on more of their past than [`LOOK`] of them.
const SHORTEST: usize = 480;
/// Interval between summary lines on stderr.
const LOG_SECS: f64 = 10.0;

fn mix(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h = (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
    }
    (h ^ bytes.len() as u64).wrapping_mul(0x0000_0100_0000_01b3)
}

/// Whether a packet is in the music form alone.
fn music(packet: &[u8]) -> bool {
    packet.first().is_some_and(|toc| toc >> 3 >= 16)
}

/// A stream: its decoder and the packets before the next one.
pub(super) struct Stream {
    decoder: OpusDecoder,
    /// The newest [`LOOK_SPEECH`] packets with their hashes, oldest first.
    past: VecDeque<(u64, Vec<u8>)>,
    /// All packets since the stream started.
    all: u64,
    /// How many of the newest packets were in the music form, one behind another.
    music: usize,
    /// How many of the newest packets the decoder has not seen.
    missed: usize,
}

impl Stream {
    pub(super) fn new(decoder: OpusDecoder) -> Self {
        Self { decoder, past: VecDeque::with_capacity(LOOK_SPEECH), all: 0, music: 0, missed: 0 }
    }

    pub(super) fn channels(&self) -> usize {
        self.decoder.channels()
    }

    pub(super) fn reset(&mut self) {
        let _ = self.decoder.reset_state();
        self.past.clear();
        (self.all, self.music, self.missed) = (0, 0, 0);
    }

    /// The name of the sound of `packet` (`own` = its hash) after the past.
    fn name(&self, own: u64, packet: &[u8]) -> u64 {
        let seed = 0xcbf2_9ce4_8422_2325_u64 ^ ((self.channels() as u64) << 1);
        if music(packet) && self.music >= LOOK {
            let past = self.past.iter().skip(self.past.len() - LOOK);
            mix(past.fold(seed, |h, (p, _)| mix(h, &p.to_le_bytes())), &own.to_le_bytes())
        } else {
            mix(mix(seed ^ 1, &self.all.to_le_bytes()), &own.to_le_bytes())
        }
    }

    fn remember(&mut self, own: u64, packet: &[u8]) {
        let mut bytes =
            if self.past.len() >= LOOK_SPEECH { self.past.pop_front().map(|(_, b)| b).unwrap_or_default() } else { Vec::new() };
        bytes.clear();
        bytes.extend_from_slice(packet);
        self.past.push_back((own, bytes));
        self.all = mix(self.all ^ 0x9e37_79b9_7f4a_7c15, &own.to_le_bytes());
        self.music = if music(packet) { self.music + 1 } else { 0 };
    }

    /// Brings the decoder to where the stream is. Returns the packets decoded.
    fn catch_up(&mut self, scratch: &mut Vec<f32>) -> usize {
        let missed = std::mem::take(&mut self.missed);
        if missed == 0 {
            return 0;
        }
        let take = missed.min(if self.music >= LOOK { LOOK } else { LOOK_SPEECH }).min(self.past.len());
        if missed > take {
            let _ = self.decoder.reset_state();
        }
        let channels = self.channels();
        if scratch.len() < MAX_FRAMES * channels {
            scratch.resize(MAX_FRAMES * channels, 0.0);
        }
        for (_, packet) in self.past.iter().skip(self.past.len() - take) {
            let _ = self.decoder.decode(packet, MAX_FRAMES, scratch);
        }
        take
    }
}

struct Piece {
    pcm: Vec<f32>,
    /// Played again since it was last looked at for removal.
    again: bool,
}

/// The sound kept, over all streams of a connection.
pub(super) struct Heard {
    known: HashMap<u64, Piece>,
    order: VecDeque<u64>,
    bytes: usize,
    scratch: Vec<f32>,
    spare: Vec<f32>,
    since: Instant,
    pub(super) packets: u64,
    pub(super) copied: u64,
    pub(super) caught_up: u64,
    decode_ns: u64,
}

impl Heard {
    pub(super) fn new() -> Self {
        Self {
            known: HashMap::new(),
            order: VecDeque::new(),
            bytes: 0,
            scratch: Vec::new(),
            spare: Vec::new(),
            since: Instant::now(),
            packets: 0,
            copied: 0,
            caught_up: 0,
            decode_ns: 0,
        }
    }

    /// The sound of a stream's next packet, all channels beside each other, or
    /// none for a packet that is no Opus. `frames`: what it says it holds, 0 =
    /// unknown.
    pub(super) fn sound(&mut self, stream: &mut Stream, packet: &[u8], frames: usize, room: usize) -> Option<&[f32]> {
        self.packets += 1;
        self.make_room(room);
        let own = mix(0x9e37_79b9_7f4a_7c15, packet);
        let name = (room > 0 && frames >= SHORTEST).then(|| stream.name(own, packet));
        if let Some(name) = name
            && self.known.contains_key(&name)
        {
            stream.remember(own, packet);
            stream.missed += 1;
            self.copied += 1;
            self.report();
            let piece = self.known.get_mut(&name)?;
            piece.again = true;
            return Some(&piece.pcm);
        }
        let start = Instant::now();
        self.caught_up += stream.catch_up(&mut self.scratch) as u64;
        // Room for what the packet holds: most are 20 ms, a sixth of the most.
        let frames = if frames == 0 { MAX_FRAMES } else { frames };
        let channels = stream.channels();
        let mut pcm = std::mem::take(&mut self.spare);
        pcm.resize(frames * channels, 0.0);
        let decoded = stream.decoder.decode(packet, frames, &mut pcm);
        self.decode_ns += start.elapsed().as_nanos() as u64;
        self.report();
        let Ok(decoded) = decoded else {
            self.spare = pcm;
            return None;
        };
        pcm.truncate(decoded * channels);
        stream.remember(own, packet);
        let Some(name) = name else {
            self.spare = pcm;
            return Some(&self.spare);
        };
        self.bytes += pcm.capacity() * 4;
        self.order.push_back(name);
        let piece = self.known.entry(name).insert_entry(Piece { pcm, again: false });
        Some(&piece.into_mut().pcm)
    }

    /// Lets go of the oldest sound that was not played again.
    fn make_room(&mut self, room: usize) {
        while self.bytes > room {
            let Some(name) = self.order.pop_front() else { break };
            let Some(piece) = self.known.get_mut(&name) else { continue };
            if room > 0 && std::mem::take(&mut piece.again) {
                self.order.push_back(name);
                continue;
            }
            if let Some(piece) = self.known.remove(&name) {
                self.bytes -= piece.pcm.capacity() * 4;
                self.spare = piece.pcm;
            }
        }
    }

    fn report(&mut self) {
        if self.packets & 255 != 0 {
            return;
        }
        let secs = self.since.elapsed().as_secs_f64();
        if secs < LOG_SECS {
            return;
        }
        eprintln!(
            "victory opus reuse | s={secs:.1} pkts={} copied={} ({:.1}%) caught_up={} decode_ms={:.1} | kept={} MiB={:.1}",
            self.packets,
            self.copied,
            self.copied as f64 * 100.0 / self.packets as f64,
            self.caught_up,
            self.decode_ns as f64 / 1e6,
            self.known.len(),
            self.bytes as f64 / 1048576.0,
        );
        self.since = Instant::now();
        (self.packets, self.copied, self.caught_up, self.decode_ns) = (0, 0, 0, 0);
    }
}

/// The room asked for, in bytes.
pub(super) fn room() -> usize {
    ROOM_MIB.load(Ordering::Relaxed) as usize * 1048576
}

#[cfg(test)]
mod tests {
    use super::*;
    use opus_pure::{Application, OpusEncoder};

    /// Something like a street: tones that move, noise, knocks.
    fn packets(seed: u32, count: usize, channels: usize) -> Vec<Vec<u8>> {
        let mut enc = OpusEncoder::new(48_000, channels, Application::Audio).expect("encoder");
        let mut r = seed | 1;
        let mut noise = || {
            r ^= r << 13;
            r ^= r >> 17;
            r ^= r << 5;
            r as f32 / u32::MAX as f32 - 0.5
        };
        let mut phase = 0f32;
        (0..count)
            .map(|p| {
                let pcm: Vec<f32> = (0..960)
                    .flat_map(|i| {
                        let t = (p * 960 + i) as f32 / 48_000.0;
                        phase += (80.0 + seed as f32 * 7.0 + 60.0 * (t * 3.0).sin()) / 48_000.0;
                        let engine = ((phase * std::f32::consts::TAU).sin() + (phase * 3.0 * std::f32::consts::TAU).sin() * 0.5) * 0.25;
                        let knock = if p % 9 == 4 { noise() * (-(i as f32) / 90.0).exp() } else { 0.0 };
                        let s = engine + noise() * 0.1 + knock;
                        (0..channels).map(move |c| s * (1.0 - 0.3 * c as f32))
                    })
                    .collect();
                let mut buf = vec![0u8; 4000];
                let n = enc.encode(&pcm, 960, &mut buf).expect("encode");
                buf.truncate(n);
                buf
            })
            .collect()
    }

    fn stream(channels: usize) -> Stream {
        Stream::new(OpusDecoder::new(48_000, channels).expect("decoder"))
    }

    /// Plays `order` twice over, once as it always was and once with `heard`;
    /// returns (largest error, error in dB under the sound).
    fn compare(heard: &mut Heard, channels: usize, order: &[&[u8]]) -> (f32, f64) {
        let mut plain = OpusDecoder::new(48_000, channels).expect("decoder");
        let mut s = stream(channels);
        let mut want = vec![0f32; MAX_FRAMES * channels];
        let (mut worst, mut wrong, mut all) = (0f32, 0f64, 0f64);
        for packet in order {
            let n = plain.decode(packet, MAX_FRAMES, &mut want).expect("decode");
            let got = heard.sound(&mut s, packet, 960, 64 << 20).expect("sound");
            assert_eq!(got.len(), n * channels);
            for (a, b) in got.iter().zip(&want) {
                worst = worst.max((a - b).abs());
                wrong += f64::from(a - b).powi(2);
                all += f64::from(*b).powi(2);
            }
        }
        (worst, 10.0 * (all / wrong.max(1e-30)).log10())
    }

    #[test]
    fn a_sound_from_its_start_is_exact() {
        for channels in [1, 2] {
            let p = packets(3, 40, channels);
            let order: Vec<&[u8]> = p.iter().map(Vec::as_slice).collect();
            let mut heard = Heard::new();
            assert_eq!(compare(&mut heard, channels, &order).0, 0.0);
            assert_eq!(heard.copied, 0);
            assert_eq!(compare(&mut heard, channels, &order).0, 0.0);
            assert_eq!(heard.copied, 40, "the second time all of it is there");
            // It ends another way: the decoder takes what it missed.
            let q = packets(5, 6, channels);
            let order: Vec<&[u8]> = p[..7].iter().chain(&q).map(Vec::as_slice).collect();
            assert_eq!(compare(&mut heard, channels, &order).0, 0.0);
            assert_eq!((heard.copied, heard.caught_up), (47, 7));
        }
    }

    #[test]
    fn loops_and_joins_cannot_be_heard() {
        for channels in [1, 2] {
            let (p, q) = (packets(3, 50, channels), packets(8, 50, channels));
            let mut heard = Heard::new();
            // Loops, started at different places, changed to another sound and back.
            for start in [0usize, 11, 23, 37] {
                let order: Vec<&[u8]> = (0..260)
                    .map(|i| if (i / 65) % 2 == 0 { &p[(start + i) % 50] } else { &q[(start * 2 + i) % 50] })
                    .map(Vec::as_slice)
                    .collect();
                let before = (heard.packets, heard.copied, heard.caught_up);
                let (worst, db) = compare(&mut heard, channels, &order);
                println!(
                    "{channels} channels from {start}: copied {} of {}, caught up {}, worst {worst:.6}, {db:.1} dB under",
                    heard.copied - before.1,
                    heard.packets - before.0,
                    heard.caught_up - before.2
                );
                assert!(db > 60.0, "{db} dB");
            }
        }
    }

    #[test]
    fn speech_is_taken_only_after_the_same_past() {
        for bitrate in [10_000, 16_000, 32_000] {
            let p = speech(false, bitrate, 160);
            assert!(p.iter().all(|packet| !music(packet)));
            let all: Vec<&[u8]> = p.iter().map(Vec::as_slice).collect();
            let mut heard = Heard::new();
            assert_eq!(compare(&mut heard, 1, &all).0, 0.0);
            // Joined later: nothing of it may be taken, from there on all is its own.
            assert_eq!(compare(&mut heard, 1, &all[40..]).0, 0.0);
            assert_eq!(heard.copied, 0);
            assert_eq!(compare(&mut heard, 1, &all).0, 0.0);
            assert_eq!(heard.copied, 160);
            // It goes on another way after a long and after a short time.
            for (until, exact) in [(30, true), (150, false)] {
                let (copied, caught) = (heard.copied, heard.caught_up);
                let other: Vec<&[u8]> = all[..until].iter().chain(&all[20..60]).copied().collect();
                let (worst, db) = compare(&mut heard, 1, &other);
                println!("{bitrate} speech, another way after {until}: worst {worst:.5}, {db:.1} dB under, caught up {}", heard.caught_up - caught);
                assert_eq!(heard.copied - copied, until as u64);
                assert!(heard.caught_up - caught <= LOOK_SPEECH as u64);
                assert!(if exact { worst == 0.0 } else { db > 40.0 }, "{db} dB");
            }
        }
    }

    #[test]
    fn room_is_kept_and_off_lets_go() {
        let p = packets(3, 60, 1);
        let mut heard = Heard::new();
        let mut s = stream(1);
        for packet in &p {
            heard.sound(&mut s, packet, 960, 100_000).expect("sound");
            assert!(heard.bytes <= 100_000 + 960 * 4);
        }
        assert!(heard.known.len() > 20 && heard.known.len() == heard.order.len());
        heard.sound(&mut s, &p[0], 960, 0).expect("sound");
        assert_eq!((heard.known.len(), heard.bytes), (0, 0));
    }

    /// Speech: a voice with words and pauses (`steady`: one long hum), coded at
    /// `bitrate` for speech.
    fn speech(steady: bool, bitrate: i32, count: usize) -> Vec<Vec<u8>> {
        let mut enc = OpusEncoder::new(48_000, 1, Application::Voip).expect("encoder");
        enc.bitrate_bps = bitrate;
        enc.signal_type = Some(opus_pure::Signal::Voice);
        let (mut phase, mut r, mut low) = (0f32, 77u32, [0f32; 2]);
        (0..count)
            .map(|p| {
                let pcm: Vec<f32> = (0..960)
                    .map(|i| {
                        let t = (p * 960 + i) as f32 / 48_000.0;
                        let pitch = if steady { 120.0 } else { 120.0 + 30.0 * (t * 2.1).sin() };
                        phase = (phase + pitch / 48_000.0).fract();
                        r = r.wrapping_mul(1664525).wrapping_add(1013904223);
                        let noise = (r >> 16) as f32 / 32768.0 - 1.0;
                        let word = if steady { 1.0 } else { ((t * 5.3).sin() * 2.0).clamp(0.0, 1.0) };
                        let source = (if phase < 0.1 { 1.0 } else { -0.11 }) * word + noise * 0.02;
                        // Two resonances, as a mouth has.
                        let f = 0.08 + 0.02 * (t * 3.0).sin() * f32::from(!steady);
                        low[0] += f * (source * 0.5 - low[1] - 0.25 * low[0]);
                        low[1] += f * low[0];
                        (low[1] * 0.6).clamp(-0.9, 0.9)
                    })
                    .collect();
                let mut buf = vec![0u8; 4000];
                let n = enc.encode(&pcm, 960, &mut buf).expect("encode");
                buf.truncate(n);
                buf
            })
            .collect()
    }

    #[test]
    #[ignore = "a measurement"]
    fn how_far_back_a_packet_leans() {
        let mut sets = vec![("street".to_owned(), packets(3, 160, 1))];
        for steady in [false, true] {
            for bitrate in [10_000, 16_000, 24_000, 32_000] {
                sets.push((format!("speech steady={steady} {bitrate}"), speech(steady, bitrate, 160)));
            }
        }
        for (name, p) in &sets {
            let mut modes = [0; 3];
            for packet in p {
                modes[opus_pure::packet::mode(packet).expect("mode") as usize] += 1;
            }
            let mut plain = OpusDecoder::new(48_000, 1).expect("decoder");
            let truth: Vec<Vec<f32>> = p
                .iter()
                .map(|packet| {
                    let mut out = vec![0f32; 960];
                    plain.decode(packet, 960, &mut out).expect("decode");
                    out
                })
                .collect();
            let loud = (truth.iter().flatten().map(|v| f64::from(*v).powi(2)).sum::<f64>() / (160.0 * 960.0)).sqrt();
            print!("{name}: silk/hybrid/celt {modes:?} loud {loud:.3} | dB under, mean and worst of 90:");
            for back in [2usize, 4, 8, 12, 16, 24, 32, 48] {
                let (mut sum, mut worst) = (0f64, f64::MAX);
                for at in 60..150 {
                    let mut d = OpusDecoder::new(48_000, 1).expect("decoder");
                    let mut out = vec![0f32; 960];
                    for packet in &p[at - back..=at] {
                        d.decode(packet, 960, &mut out).expect("decode");
                    }
                    let wrong = (out.iter().zip(&truth[at]).map(|(a, b)| f64::from(a - b).powi(2)).sum::<f64>() / 960.0).sqrt();
                    let db = 20.0 * (loud / wrong.max(1e-9)).log10();
                    sum += db;
                    worst = worst.min(db);
                }
                print!("  {back}: {:.0}/{worst:.0}", sum / 90.0);
            }
            println!();
        }
    }

    #[test]
    #[ignore = "a measurement"]
    fn what_a_packet_costs() {
        let p = packets(3, 500, 1);
        for room in [0usize, 64 << 20] {
            let mut heard = Heard::new();
            for round in 0..4 {
                let mut s = stream(1);
                let t = Instant::now();
                for packet in &p {
                    std::hint::black_box(heard.sound(&mut s, packet, 960, room));
                }
                println!("room {room} round {round}: {:.2} us a packet", t.elapsed().as_secs_f64() * 1e6 / 500.0);
            }
        }
    }
}
