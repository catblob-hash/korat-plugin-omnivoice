//! What stands around the network, as its own code has it (k2-fsa/OmniVoice, Apache-2.0): how long a text takes, a long one in pieces, the sound of a reference, the pieces as one sound.

use korat_plugin::{Result, bail};
use korat_speech::prompt::Prompter;
use korat_speech::{pcm, words, wrong};

pub const RATE: u32 = 24_000;
/// Samples of a frame of codes, frames of a second.
pub const HOP: usize = 960;
pub const FRAMES: f64 = 25.0;
/// Longer speech is made in pieces (seconds): above how much, of how much.
const WHOLE: f64 = 30.0;
const PIECE: f64 = 15.0;
pub const LONGEST: f64 = 3600.0;

/// One go of the network: its words and tokens, and the frames of sound it makes.
pub struct Piece { pub text: String, pub tokens: Vec<u32>, pub frames: usize }

pub struct Asked<'a> {
    pub text: &'a str,
    /// a reference's words and its frames of codes
    pub reference: Option<(&'a str, usize)>,
    pub language: Option<&'a str>,
    /// its traits
    pub voice: Option<&'a str>,
    pub speed: f64,
    /// seconds: instead of the speed
    pub duration: Option<f64>,
    /// the noise of the reference is not to be copied
    pub denoise: bool,
    /// seconds: longer ones are made in pieces, of how long each (0: never)
    pub piece: Option<f64>,
}

/// OmniVoice.generate's way: how long the text will take; above 30 seconds in pieces, each spoken with the reference, or without one with the first piece as the voice of the others.
pub fn pieces(p: &Prompter, a: &Asked<'_>) -> Result<Vec<Piece>> {
    let mut speed = a.speed;
    let mut frames = words::frames_for(a.text, a.reference, if a.duration.is_some() { 1.0 } else { speed });
    if let Some(d) = a.duration {
        let want = ((d * FRAMES) as usize).max(1);
        speed = frames as f64 / want as f64;
        frames = want;
    }
    if frames as f64 > LONGEST * FRAMES { bail!("this text takes {:.0} minutes to say, {:.0} are the most", frames as f64 / FRAMES / 60.0, LONGEST / 60.0); }
    let one = |text: &str, reference: Option<(&str, usize)>, frames: usize| -> Result<Piece> {
        Ok(Piece { text: text.to_owned(), tokens: words::tokens(p, text, reference.map(|r| r.0), a.language, a.voice, a.denoise && reference.is_some()).map_err(wrong)?, frames })
    };
    let (whole, each) = match a.piece { None => (WHOLE, PIECE), Some(s) if s > 0.0 => (s, s), Some(_) => (f64::MAX, PIECE) };
    if frames as f64 <= whole * FRAMES { return Ok(vec![one(a.text, a.reference, frames)?]); }
    let a_letter = frames as f64 / a.text.chars().count() as f64;
    let parts = words::pieces(a.text, (each * FRAMES / a_letter) as usize, 3);
    let mut out: Vec<Piece> = Vec::new();
    for t in &parts {
        let reference = a.reference.or_else(|| out.first().map(|f| (parts[0].as_str(), f.frames)));
        out.push(one(t, reference, words::frames_for(t, reference, speed))?);
    }
    Ok(out)
}

/// How the answer's ends are made.
#[derive(Clone, Copy)]
pub struct Ends { pub trim: bool, pub fade: f64, pub pad: f64 }

/// A reference as the codec reads it: evenly loud, long silences cut, whole frames; and how loud it was.
pub fn prepare(x: &[f32], rate: u32, clean: bool) -> Result<(Vec<f32>, f32)> {
    let mut x = pcm::resample(x, rate, RATE);
    let loud = pcm::rms(&x);
    if loud > 0.0 && loud < 0.1 { x.iter_mut().for_each(|v| *v = *v * 0.1 / loud); }
    if clean { x = pcm::cut_silence(&x, RATE, 200, 100, 200); }
    x.truncate(x.len() / HOP * HOP);
    if x.is_empty() { bail!("nothing is to be heard in the reference sound"); }
    Ok((x, loud))
}

/// The pieces as one sound: long silences cut, as loud as the reference (none: its peak at half), faded in and out.
pub fn finish(parts: Vec<Vec<f32>>, loud: Option<f32>, e: Ends) -> Vec<f32> {
    let mut x = pcm::join(parts, RATE);
    if e.trim { x = pcm::cut_silence(&x, RATE, 500, 100, 100); }
    match loud {
        Some(l) if l < 0.1 => x.iter_mut().for_each(|v| *v = *v * l / 0.1),
        Some(_) => {}
        None => {
            let peak = x.iter().fold(0f32, |m, v| m.max(v.abs()));
            if peak > 1e-6 { x.iter_mut().for_each(|v| *v = *v / peak * 0.5); }
        }
    }
    pcm::fade_and_pad(x, RATE, e.fade, e.pad)
}

/// A WAV file's samples: the mean of its channels, and the rate. PCM of 16, 24 and 32 bits, and fp32.
pub fn wav(b: &[u8]) -> Option<(Vec<f32>, u32)> {
    if !(b.starts_with(b"RIFF") && b.get(8..12)? == b"WAVE") { return None; }
    let u16_ = |i: usize| Some(u16::from_le_bytes(b.get(i..i + 2)?.try_into().ok()?));
    let u32_ = |i: usize| Some(u32::from_le_bytes(b.get(i..i + 4)?.try_into().ok()?));
    let (mut at, mut form) = (12, None);
    loop {
        let (name, len) = (b.get(at..at + 4)?, u32_(at + 4)? as usize);
        let body = at + 8;
        if name == b"fmt " {
            // (an extensible one has its kind further on)
            let kind = match u16_(body)? { 0xfffe => u16_(body + 24)?, k => k };
            form = Some((kind, usize::from(u16_(body + 2)?).max(1), u32_(body + 4)?, u16_(body + 14)?));
        } else if name == b"data" {
            let (kind, channels, rate, bits) = form?;
            let data = &b[body..body.saturating_add(len).min(b.len())];
            let x: Vec<f32> = match (kind, bits) {
                (1, 16) => data.chunks_exact(2).map(|c| f32::from(i16::from_le_bytes([c[0], c[1]])) / 32768.0).collect(),
                (1, 24) => data.chunks_exact(3).map(|c| (i32::from_le_bytes([0, c[0], c[1], c[2]]) >> 8) as f32 / 8_388_608.0).collect(),
                (1, 32) => data.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f32 / 2_147_483_648.0).collect(),
                (3, 32) => pcm::floats(data),
                _ => return None,
            };
            return Some((if channels == 1 { x } else { x.chunks_exact(channels).map(|f| f.iter().sum::<f32>() / channels as f32).collect() }, rate));
        }
        at = body.checked_add(len + len % 2)?;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use korat_plugin::{Json, json};
    use std::path::{Path, PathBuf};

    const OWN: Ends = Ends { trim: true, fade: 0.1, pad: 0.1 };

    /// Optional reference data in KORAT_SPEECH_REF.
    fn published() -> Option<(PathBuf, Json)> {
        let d = PathBuf::from(std::env::var_os("KORAT_SPEECH_REF")?);
        let v = serde_json::from_slice(&std::fs::read(d.join("ref.json")).unwrap()).unwrap();
        Some((d, v))
    }
    fn sound(d: &Path, name: String) -> Vec<f32> { pcm::floats(&std::fs::read(d.join(name + ".f32")).unwrap()) }
    fn prompter(d: &Path) -> Prompter { Prompter(korat_tokens::Tokenizer::read(&std::fs::read(d.join("tokenizer.json")).unwrap()).unwrap()) }

    #[test]
    fn texts_as_the_official_code_has_them() {
        let Some((d, v)) = published() else { return };
        let p = prompter(&d);
        let (mut n, mut many) = (0, 0);
        for g in v["generate"].as_array().unwrap() {
            let a = Asked {
                text: g["text"].as_str().unwrap(), reference: g["ref_text"].as_str().map(|t| (t, g["ref_tokens"].as_u64().unwrap() as usize)), language: g["lang"].as_str(), voice: g["instruct"].as_str(),
                speed: g["speed"].as_f64().unwrap(), duration: g["duration"].as_f64(), denoise: true, piece: None,
            };
            let got: Vec<Json> = pieces(&p, &a).unwrap().into_iter().map(|p| json!([p.tokens, p.frames])).collect();
            let want = g["want"].as_array().unwrap();
            assert_eq!(got.iter().map(|g| &g[1]).collect::<Vec<_>>(), want.iter().map(|g| &g[1]).collect::<Vec<_>>(), "frames of {g}");
            assert_eq!(&got, want, "tokens of {:?}", a.text);
            n += 1;
            many += (got.len() > 1) as usize;
        }
        assert!(n > 300 && many > 50);
        for c in v["chunks"].as_array().unwrap() { assert_eq!(json!(words::pieces(c["text"].as_str().unwrap(), c["len"].as_u64().unwrap() as usize, 3)), c["want"]); }
        for e in v["ended"].as_array().unwrap() { assert_eq!(words::ended(e[0].as_str().unwrap()), e[1].as_str().unwrap()); }
    }

    #[test]
    fn sounds_as_the_official_code_has_them() {
        let Some((d, v)) = published() else { return };
        for (i, m) in v["cut"].as_array().unwrap().iter().enumerate() {
            let m: Vec<usize> = m.as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
            let (got, want) = (pcm::cut_silence(&sound(&d, format!("cut{i}")), RATE, m[0], m[1], m[2]), sound(&d, format!("cut{i}w")));
            assert!(got == want, "cut {i}: {} samples of {}", got.len(), want.len());
        }
        for (i, n) in v["finish"].as_array().unwrap().iter().enumerate() {
            let mut all = sound(&d, format!("join{i}")).into_iter();
            let parts = n.as_array().unwrap().iter().map(|n| all.by_ref().take(n.as_u64().unwrap() as usize).collect()).collect();
            assert!(pcm::fade_and_pad(pcm::join(parts, RATE), RATE, 0.1, 0.1) == sound(&d, format!("join{i}w")), "join {i}");
        }
        for (i, r) in v["resample"].as_array().unwrap().iter().enumerate() {
            let (got, want) = (pcm::resample(&sound(&d, format!("rate{i}")), r[0].as_u64().unwrap() as u32, r[1].as_u64().unwrap() as u32), sound(&d, format!("rate{i}w")));
            assert_eq!(got.len(), want.len(), "{r}");
            assert!(got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max) < 1e-6, "{r}");
        }
    }

    #[test]
    fn a_text_is_one_line_and_cut_at_its_marks() {
        assert_eq!(words::frames_for("Nice to meet you.", None, 1.0), 39);
        assert_eq!((words::ended(" 你好 ").as_str(), words::ended("Hello!").as_str()), ("你好。", "Hello!"));
        assert_eq!(words::pieces("Dr. Lee said so. He did! \"Yes.\" Fine", 17, 3), ["Dr. Lee said so.", "He did! \"Yes.\"", "Fine"]);
    }

    #[test]
    fn languages_and_voices_by_their_names() {
        assert_eq!(words::languages().len(), 646);
        for (s, id) in [("English", Some("en")), ("zh", Some("zh")), ("EN", Some("en")), ("auto", None), ("", None), ("Cantonese", Some("yue")), ("ömie", Some("aom"))] { assert_eq!(words::language(s).unwrap(), id, "{s}"); }
        assert!(words::language("Klingon").unwrap_err().to_string().contains("Klingon"));
        let v = |s: &str, t: &str| words::voice(s, t).map(|v| v.unwrap_or_default()).unwrap_or_else(|e| format!("! {e}"));
        assert_eq!(v("Female，  British accent", "Hello"), "female, british accent");
        assert_eq!((v("female, young adult", "你好"), v("女，british accent", "你好")), ("女，青年".into(), "female, british accent".into()));
        assert_eq!((v("male, 四川话", "Hello"), v(" , ", "Hello")), ("男，四川话".into(), String::new()));
        assert!(v("female, squeaky", "").contains("squeaky") && v("female, 男", "").starts_with("! a voice has one attribute of a kind") && v("四川话, indian accent", "").contains("not both"));
    }

    #[test]
    fn silence_is_cut_and_ends_fade() {
        let tone = |ms: usize| (0..ms * 24).map(|i| 0.4 * (i as f32 * 0.1).sin()).collect::<Vec<f32>>();
        let gap = |ms: usize| vec![0f32; ms * 24];
        let y = pcm::cut_silence(&[gap(700), tone(400), gap(1500), tone(400), gap(900)].concat(), RATE, 500, 100, 100);
        // (a gap keeps half a second on either side of what sounds)
        assert_eq!(y.len() / 24, 100 + 400 + 1000 + 400 + 100);
        assert!(pcm::cut_silence(&gap(900), RATE, 200, 100, 200).is_empty() && prepare(&gap(900), RATE, true).unwrap_err().words().contains("nothing is to be heard"));
        let (r, loud) = prepare(&tone(1000).iter().map(|v| v * 0.1).collect::<Vec<_>>(), RATE, true).unwrap();
        assert!((loud - 0.0283).abs() < 1e-3 && (pcm::rms(&r) - 0.1).abs() < 2e-3 && r.len() % HOP == 0);
        let out = finish(vec![tone(1000)], None, OWN);
        assert_eq!((out.len(), out[0], out[2400], *out.last().unwrap()), (24 * 1200, 0.0, 0.0, 0.0));
        assert!((out.iter().fold(0f32, |m, v| m.max(v.abs())) - 0.5).abs() < 1e-3);
        assert_eq!(finish(vec![tone(100), tone(100)], Some(1.0), Ends { trim: false, ..OWN }).len(), 24 * 200 + 2400 + 4800);
    }

    #[test]
    fn a_long_text_goes_in_pieces() {
        // (words by their letters: what a token is does not matter here)
        let p = Prompter(korat_tokens::Tokenizer::read(json!({"model": {"type": "BPE", "vocab": (0..256).map(|i| (char::from_u32(if (33..127).contains(&i) { i } else { 256 + i }).unwrap().to_string(), json!(i))).collect::<serde_json::Map<_, _>>(), "merges": []},
            "added_tokens": [], "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "use_regex": true}, "decoder": {"type": "ByteLevel"}}).to_string().as_bytes()).unwrap());
        let text = "One sentence stands here. ".repeat(30);
        let a = |piece, duration| pieces(&p, &Asked { text: &text, reference: None, language: None, voice: None, speed: 1.0, duration, denoise: true, piece }).unwrap();
        let (whole, never, short) = (a(None, None), a(Some(0.0), None), a(None, Some(12.0)));
        assert!(whole.len() > 2 && never.len() == 1 && whole[0].frames > 9 * 25);
        assert_eq!((short.len(), short[0].frames), (1, 300));
        assert_eq!(whole.iter().map(|p| p.text.trim()).collect::<Vec<_>>().join(" "), text.trim());
        assert!(pieces(&p, &Asked { text: &text, reference: None, language: None, voice: None, speed: 1.0, duration: Some(4000.0), denoise: true, piece: None }).is_err());
    }

    #[test]
    fn wav_files_are_read() {
        let file = |kind: u16, ch: u16, bits: u16, data: &[u8]| {
            let mut w = b"RIFF\0\0\0\0WAVELIST\x03\0\0\0abc\0fmt \x10\0\0\0".to_vec();
            w.extend([kind.to_le_bytes(), ch.to_le_bytes()].concat());
            w.extend(16_000u32.to_le_bytes());
            w.extend([0; 6]);
            w.extend(bits.to_le_bytes());
            w.extend(b"data");
            w.extend((data.len() as u32).to_le_bytes());
            w.extend(data);
            w
        };
        assert_eq!(wav(&file(1, 2, 16, &[0, 64, 0, 0, 0, 128, 0, 128])).unwrap(), (vec![0.25, -1.0], 16_000));
        assert_eq!(wav(&file(1, 1, 24, &[0, 0, 64, 0, 0, 128])).unwrap().0, [0.5, -1.0]);
        assert_eq!(wav(&file(3, 1, 32, &0.75f32.to_le_bytes())).unwrap().0, [0.75]);
        assert!(wav(b"ID3").is_none() && wav(&file(85, 1, 0, &[0; 8])).is_none() && wav(&file(1, 1, 16, &[])[..30]).is_none());
    }
}
