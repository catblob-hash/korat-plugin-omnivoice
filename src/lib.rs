//! OmniVoice as a plugin (k2-fsa, 24 kHz, some 600 languages): text -> speech in a voice of its own, one described by its traits, or that of a recording whose words are given.

pub mod ear;
pub mod net;
pub mod text;
pub mod torch;
/// A voice as OmniVoice's own code saves it: shared with the service.
#[path = "../../speech/src/saved_voice.rs"]
pub mod saved_voice;
/// The names languages and traits have in the lists of a node, and the model's.
#[path = "../../speech/src/voice_names.rs"]
#[allow(dead_code)]
mod names;

use std::collections::BTreeMap;
use std::io::Read;

use ear::Ear;
use korat_plugin::model::Engine;
use korat_plugin::{Audio, Call, Error, Json, Listed, Ready, Result, bail, json, plugin};
use korat_speech::prompt::Prompter;
use korat_speech::{How, Line, Sound, give, lines, mono, words, wrong};
use korat_tokens::Tokenizer;
use net::{Net, Way};
use text::{Asked, Ends, LONGEST, RATE, finish, pieces, prepare};

plugin!("../plugin.json", { "speak" => speak }, warm: warm);

const LIST: &str = "models/speech_models";
/// Codebooks of its codec.
const BOOKS: usize = saved_voice::BOOKS;

static TOKENS: Ready<Prompter> = Ready::new();

fn bytes_of(call: &Call, path: &str) -> Result<Vec<u8>> {
    let mut b = Vec::new();
    call.open(path)?.read_to_end(&mut b)?;
    Ok(b)
}
/// The tokenizer of a file ("<file>|<what it is now>"), which takes longer to read than a sentence to be said: a tokenizer.json, or a GGUF model's own.
fn warm(call: &Call, what: &str) -> Result {
    let file = format!("{LIST}/{}", what.split('|').next().unwrap_or(""));
    let t = if file.ends_with(".json") { Tokenizer::read(&bytes_of(call, &file)?) } else { Tokenizer::of_gguf(call.open(&file)?) };
    let p = Prompter(t.map_err(wrong)?);
    // (and what the rules of a text make for themselves when they are first asked: classes of letters, the languages)
    words::tokens(&p, "Hello, 你好 1.", None, Some("en"), None, false).map_err(wrong)?;
    words::frames_for("Hello, 你好 1.", None, 1.0);
    words::language("en").map_err(wrong)?;
    TOKENS.put(what, p);
    Ok(())
}

/// The model with what lies around it in its folder.
struct Files { path: String, codec: String, key: String, codec_key: String, words: String }
impl Files {
    fn find(call: &Call, engine: &Engine, model: &str) -> Result<Files> {
        if model.is_empty() { bail!("no OmniVoice in the folder speech_models"); }
        let all = call.list(LIST)?;
        let own = |n: &str| all.iter().find(|f| f.name == n);
        let Some(it) = own(model) else { bail!("{model} is not in the folder speech_models") };
        let dir = model.rsplit_once('/').map_or(String::new(), |x| format!("{}/", x.0));
        let gguf = model.to_lowercase().ends_with(".gguf");
        // (a GGUF file's codec is one beside it)
        let beside = |f: &&Listed| f.name != model && f.name.strip_prefix(&dir).is_some_and(|n| !n.contains('/')) && [".gguf", ".safetensors"].iter().any(|e| f.name.to_lowercase().ends_with(e));
        let codec = own(&format!("{dir}audio_tokenizer/model.safetensors")).or_else(|| all.iter().filter(beside).find(|f| engine.tensors(&format!("{LIST}/{}", f.name), &[]).is_ok_and(|t| Net::is_codec(&t))));
        let Some(c) = codec else { bail!("OmniVoice's codec is not there: the folder audio_tokenizer beside {model}") };
        let state = |f: &Listed| format!("{}|{}|{}", f.name, f.size, f.modified);
        // (of a folder's files the list has the models)
        let words = match call.open(&format!("{LIST}/{dir}tokenizer.json")) {
            Ok(t) => format!("{dir}tokenizer.json|{}|{}", t.size(), state(it)),
            Err(_) if gguf => state(it),
            Err(_) => bail!("OmniVoice needs the tokenizer.json of its folder: it is not beside {model}"),
        };
        Ok(Files { path: format!("{LIST}/{model}"), codec: format!("{LIST}/{}", c.name), key: format!("{}|{}", state(it), state(c)), codec_key: state(c), words })
    }
}

/// A recording as the network has it: its codes, how loud it was, its words.
#[derive(Clone, Debug, Default)]
struct Heard { codes: Vec<usize>, loud: f32, words: String }

/// A voice of a name in the folder `voices`: `<name>.pt` as OmniVoice's own code saves it, or a WAV file, its words beside it (`.reference.txt`, `.txt`), its language in `<name>.json`.
struct Kept { sound: Take, words: String, language: String }
enum Take { Sound(Vec<f32>, u32), Codes(saved_voice::Saved) }
fn kept(call: &Call, name: &str) -> Result<Kept> {
    let at = |end: &str| format!("{LIST}/voices/{name}.{end}");
    let text = |end: &str| bytes_of(call, &at(end)).ok().map(|b| String::from_utf8_lossy(&b).trim().to_owned());
    let facts: Json = bytes_of(call, &at("json")).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or(Json::Null);
    let words = text("reference.txt").or_else(|| text("txt")).unwrap_or_default();
    let language = facts["language"].as_str().unwrap_or_default().to_owned();
    if let Ok(b) = bytes_of(call, &at("wav")) {
        let Some((x, rate)) = text::wav(&b) else { bail!("the voice {name}: its WAV file has samples of a kind that is not read here (16, 24 and 32 bits, fp32)") };
        if x.len() > korat_speech::LONGEST_VOICE * rate as usize { bail!("the recording of the voice {name} is longer than {} seconds: 3 to 10 are best", korat_speech::LONGEST_VOICE); }
        return Ok(Kept { sound: Take::Sound(x, rate), words, language });
    }
    let Ok(b) = bytes_of(call, &at("pt")) else { bail!("the voice {name} is not there as a WAV file or as OmniVoice saves one") };
    let s = saved_voice::read(&b).map_err(wrong)?;
    if s.words.trim().is_empty() { bail!("the saved voice has no words with it: OmniVoice needs them"); }
    Ok(Kept { words: s.words.clone(), sound: Take::Codes(s), language })
}

/// A number for what samples are.
fn content(x: &[f32], rate: u32) -> u64 { x.iter().fold(u64::from(rate), |h, s| (h ^ u64::from(s.to_bits())).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29)) }

/// A sound through the codec's ear. (It is heard once: its codes lie beside the model, by what the recording is.)
fn hear(engine: &Engine, f: &Files, x: &[f32], rate: u32, said: &str, clean: bool) -> Result<Heard> {
    if said.trim().is_empty() { bail!("the words said in the reference sound are missing: OmniVoice needs them beside it"); }
    let m = engine.model(&format!("{}|voice|{:016x}|{}|{clean}", f.codec_key, content(x, rate), x.len()), |m| {
        let (x, loud) = prepare(x, rate, clean)?;
        let (e, em) = Ear::load(engine, &format!("{}|ear", f.codec_key), &f.codec)?;
        m.host(json!(e.codes(engine, &em, &x)?), &[loud]);
        Ok(())
    })?;
    Ok(Heard { codes: serde_json::from_value(m.about)?, loud: m.host[0], words: if clean { words::ended(said) } else { said.to_owned() } })
}

/// The codes of a line's pieces, and how loud the voice is they follow (none: a voice of its own).
#[derive(Clone, Debug, Default, PartialEq)]
struct Coded { pieces: Vec<Vec<usize>>, loud: Option<f32> }
/// The codes of a sound as a text, with all that makes the same sound of them: a piece a line, and in front of a line of the text `[pause 0.25]`, `[loud 0.07]`.
fn written(lines: &[Coded], s: &Sound) -> String {
    let mut out: Vec<String> = Vec::new();
    for (i, (l, gap)) in lines.iter().zip(&s.gaps).enumerate() {
        if i > 0 || *gap > 0.0 { out.push(format!("[pause {gap}]")); }
        out.extend(l.loud.map(|v| format!("[loud {v}]")));
        out.extend(l.pieces.iter().map(|p| p.iter().map(usize::to_string).collect::<Vec<_>>().join(" ")));
    }
    if s.tail > 0.0 { out.push(format!("[pause {}]", s.tail)); }
    out.join("\n")
}
fn read(text: &str) -> Result<(Vec<Coded>, Vec<f64>, f64)> {
    let (mut out, mut gaps, mut rest, mut loud): (Vec<Coded>, Vec<f64>, Option<f64>, Option<f32>) = (Vec::new(), Vec::new(), Some(0.0), None);
    for l in text.lines().map(str::trim).filter(|l| !l.is_empty()) {
        if let Some((what, v)) = l.strip_prefix('[').and_then(|l| l.strip_suffix(']')).and_then(|l| l.split_once(' ')) {
            match (what, v.trim().parse::<f64>()) {
                ("pause", Ok(t)) if (0.0..=60.0).contains(&t) => rest = Some(rest.unwrap_or(0.0) + t),
                ("loud", Ok(v)) if (0.0..=16.0).contains(&v) => loud = Some(v as f32),
                _ => bail!("{l:?} is no mark between codes"),
            }
            continue;
        }
        let codes = l.split_whitespace().map(|n| n.parse::<usize>().map_err(|_| Error::new(format!("{n:?} is no code")))).collect::<Result<Vec<_>>>()?;
        if codes.len() % BOOKS != 0 { bail!("{} codes in a line: a frame has {BOOKS}", codes.len()); }
        if let Some(t) = rest.take() { out.push(Coded { pieces: Vec::new(), loud: loud.take() }); gaps.push(t); }
        out.last_mut().expect("there is one").pieces.push(codes);
    }
    if out.is_empty() { bail!("no codes"); }
    Ok((out, gaps, rest.unwrap_or(0.0)))
}

fn speak(call: &mut Call) -> Result {
    // (how fast is the model's to know: what was said is not drawn out)
    let mut how = How::of(call)?;
    let speed = std::mem::replace(&mut how.speed, 1.0);
    let number = |k: &str, or: f64, lo: f64, hi: f64| -> Result<f64> {
        let v = call.number(k).unwrap_or(or);
        if !(lo..=hi).contains(&v) { bail!("{k} lies between {lo} and {hi}"); }
        Ok(v)
    };
    let on = |k: &str, or: bool| call.text(k).map_or(or, |v| v == "true");
    let ends = Ends { trim: on("trim", true), fade: number("fade", 0.1, 0.0, 5.0)?, pad: number("pad", 0.1, 0.0, 60.0)? };
    let (clean, denoise) = (on("clean", true), on("denoise", true));
    let steps = match number("steps", 0.0, 0.0, 200.0)? as usize { 0 => 32, n => n };
    let way = Way {
        steps, guidance: number("guidance", 2.0, 0.0, 20.0)? as f32, t_shift: number("t_shift", 0.1, 0.001, 10.0)? as f32, layer_penalty: number("layer_penalty", 5.0, 0.0, 100.0)? as f32,
        position_temperature: number("position_temperature", 5.0, 0.0, 100.0)? as f32, class_temperature: number("class_temperature", 0.0, 0.0, 100.0)? as f32,
    };
    let long = call.number("duration").ok().filter(|d| *d > 0.0);
    if long.is_some_and(|d| d > LONGEST) { bail!("the length lies below {LONGEST} seconds"); }
    how.piece = match call.text("split").unwrap_or_default().as_str() { "不分段" => Some(0.0), "按时长" => how.piece, _ => None };
    if how.piece.is_some_and(|p| p != 0.0 && !(3.0..=600.0).contains(&p)) { bail!("a piece lies between 3 and 600 seconds"); }

    let f = Files::find(call, &call.engine(), &call.text("model").unwrap_or_default())?;
    let precision = match call.text("precision").unwrap_or_default().as_str() { "" | "自动" => Json::Null, p => { let (w, a) = p.split_once('/').unwrap_or((p, p)); json!({"w": w, "a": a}) } };
    let (loras, worn) = call.loras("loras")?;
    let texts = { let l = call.texts("text"); if l.is_empty() { vec![call.text("text").unwrap_or_default()] } else { l } };
    let codes = call.texts("codes");
    if codes.is_empty() {
        if texts.iter().any(|t| t.trim().is_empty()) { bail!("no text to say"); }
        call.warm(warm, &f.words)?;
    }

    let free = call.on("free");
    let engine = |call: &Call| { let e = call.engine(); e.free_rounding(free); e };
    let load = |e: &Engine| Net::load(e, &format!("{}|{precision}{worn}", f.key), &f.path, &f.codec, precision.clone(), &loras);
    if !codes.is_empty() {
        // (sounds that were made before, or changed by hand since)
        let all = codes.iter().map(|c| read(c)).collect::<Result<Vec<_>>>()?;
        let e = engine(call);
        let (net, m) = load(&e)?;
        let (mut l, mut s, mut said) = (Vec::new(), Vec::new(), Vec::new());
        for (k, (of, gaps, tail)) in all.iter().enumerate() {
            s.push(Sound { from: l.len(), gaps: gaps.clone(), tail: *tail });
            for (i, x) in of.iter().enumerate() {
                said.push(finish(x.pieces.iter().map(|c| net.decode(&e, &m, c)).collect::<Result<_>>()?, x.loud, ends));
                l.push(Line { text: if i == 0 { texts.get(k).cloned().unwrap_or_default() } else { String::new() }, who: 0, how: String::new(), seed: 0 });
            }
        }
        drop(e);
        for c in codes { call.give("codes", c); }
        return give(call, &l, &s, &said, RATE, &how);
    }
    let tokens = TOKENS.get(&f.words)?;
    if tokens.0.encode("<|text_start|>").len() != 1 { bail!("the tokenizer beside the model is not OmniVoice's: it does not know <|text_start|>"); }

    // ---- who speaks: recordings (as many voices), a voice that was kept, or none: one a text, that the model makes up by its traits
    let clips: Vec<Audio> = call.audios("audio");
    let spoken = { let l = call.texts("ref_text"); if l.is_empty() { vec![call.text("ref_text").unwrap_or_default()] } else { l } };
    let named = call.text("named").unwrap_or_default();
    let asked = names::tongue(&call.text("language").unwrap_or_default());
    let mut language = asked.clone();
    let e = engine(call);
    let mut refs: BTreeMap<usize, Heard> = BTreeMap::new();
    if !clips.is_empty() {
        for (k, a) in clips.iter().enumerate() {
            let x = mono(a, a.rate, korat_speech::LONGEST_VOICE)?;
            refs.insert(k, hear(&e, &f, &x, a.rate, spoken.get(k).or(spoken.last()).map_or("", String::as_str), clean)?);
        }
    } else if !["", "自动"].contains(&named.as_str()) {
        let v = kept(call, &named)?;
        if language.is_empty() { language = names::tongue(&v.language); }
        let h = match v.sound {
            Take::Sound(x, rate) => hear(&e, &f, &x, rate, &v.words, clean)?,
            Take::Codes(s) => Heard { codes: s.codes.iter().map(|c| *c as usize).collect(), loud: s.loud, words: s.words },
        };
        for k in 0..texts.len() { refs.insert(k, h.clone()); }
    }
    let voices = if clips.is_empty() { texts.len() } else { clips.len() };
    let mut traits: Vec<String> = names::TRAITS.iter().map(|(k, list)| names::word(list, &call.text(k).unwrap_or_default())).filter(|w| !w.is_empty()).collect();
    if call.on("whisper") { traits.push("whisper".into()); }
    // (recordings go by their numbers; names a text begins its lines with are nobody's where there is one voice)
    let numbers = if voices > 1 && !clips.is_empty() { vec![String::new(); voices] } else { Vec::new() };
    let (l, mut sounds) = lines(&texts, voices, &numbers, &language, &how, None)?;

    let speech = words::language(&language).map_err(wrong)?;
    let (net, m) = load(&e)?;
    let (mut said, mut got) = (Vec::with_capacity(l.len()), Vec::with_capacity(l.len()));
    for s in &sounds {
        for i in s.from..s.from + s.gaps.len() {
            let x = &l[i];
            let own = refs.get(&x.who);
            // (a voice that was made up in the line before is told what is new only)
            let told: Vec<&str> = traits.iter().map(String::as_str).chain([x.how.trim()]).filter(|s| !s.is_empty()).collect();
            let voice = words::voice(&told.join(", "), &x.text).map_err(wrong)?;
            let duration = long.filter(|_| s.gaps.len() == 1);
            let parts = pieces(tokens, &Asked {
                text: &x.text, reference: own.map(|r| (r.words.as_str(), r.codes.len() / BOOKS)), language: speech, voice: voice.as_deref(), speed: if long.is_some() { 1.0 } else { speed }, duration, denoise, piece: how.piece,
            })?;
            let go: Vec<net::Piece> = parts.iter().map(|p| net::Piece { text: p.tokens.iter().map(|t| *t as usize).collect(), frames: p.frames }).collect();
            let made = net.say(&e, &m, &go, own.map_or(&[][..], |r| &r.codes), &way, x.seed)?;
            let (codes, sound): (Vec<_>, Vec<_>) = made.into_iter().map(|s| (s.codes, s.sound)).unzip();
            // a voice of its own making that has several lines keeps the sound of its first
            let first = (own.is_none() && l[i + 1..].iter().any(|n| n.who == x.who)).then(|| sound[0].clone());
            let loud = own.map(|r| r.loud);
            said.push(finish(sound, loud, ends));
            if said[i].is_empty() { bail!("the model made silence only: try another seed"); }
            if let Some(v) = first {
                let h = hear(&e, &f, &v, RATE, &parts[0].text, clean).map_err(|e| Error::new(format!("the voice the model made up for the first line: {}", e.words())))?;
                refs.insert(x.who, h);
            }
            got.push(Coded { pieces: codes, loud });
        }
    }
    drop(e);
    for s in &sounds { call.give("codes", written(&got[s.from..s.from + s.gaps.len()], s)); }
    // (a length several lines could not be told: the pace that gives it, the silences as they are)
    for s in &mut sounds {
        let mut own = how.clone();
        if let Some(want) = long.filter(|_| s.gaps.len() > 1) {
            let (quiet, sounding) = (s.gaps.iter().sum::<f64>() + s.tail, said[s.from..s.from + s.gaps.len()].iter().map(Vec::len).sum::<usize>() as f64 / f64::from(RATE));
            own.speed = sounding / (want - quiet).max(1e-3);
            if !(0.1..=10.0).contains(&own.speed) { bail!("what is to be said takes {:.1} seconds: {want} is too far from that", sounding + quiet); }
        }
        give(call, &l, std::slice::from_ref(s), &said, RATE, &own)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn codes_are_a_text() {
        let a = [Coded { pieces: vec![vec![1; 8], (0..16).collect()], loud: None }, Coded { pieces: vec![vec![1023; 8]], loud: Some(0.0712345) }].to_vec();
        for (gaps, tail, lines) in [(vec![0.0, 0.25], 0.0, 5), (vec![0.5, 0.0], 1.5, 7)] {
            let t = written(&a, &Sound { from: 0, gaps: gaps.clone(), tail });
            assert_eq!((t.lines().count(), read(&t).unwrap()), (lines, (a.clone(), gaps, tail)));
        }
        for bad in ["", "1 2 3", "1 2 3 4 5 6 7 x", "[pause 1]", "[pause x]\n1 2 3 4 5 6 7 8"] { assert!(read(bad).is_err(), "{bad}"); }
    }

    #[test]
    fn a_kept_voice_is_found() {
        let wav = [b"RIFF\0\0\0\0WAVEfmt \x10\0\0\0\x03\0\x01\0\xc0\x5d\0\0\0\0\0\0\x04\0\x20\0data\x08\0\0\0".as_slice(), &0.5f32.to_le_bytes(), &0.25f32.to_le_bytes()].concat();
        let c = Call::default().holding(&format!("{LIST}/voices/Ann.wav"), wav).holding(&format!("{LIST}/voices/Ann.txt"), b" Hello. \n".to_vec()).holding(&format!("{LIST}/voices/Ann.json"), br#"{"language": "en"}"#.to_vec());
        let k = kept(&c, "Ann").unwrap();
        assert!(matches!(&k.sound, Take::Sound(x, 24_000) if x[..] == [0.5, 0.25]));
        assert_eq!((k.words.as_str(), k.language.as_str()), ("Hello.", "en"));
        assert!(kept(&c, "Bob").is_err());
        assert_eq!((names::tongue("英语"), names::tongue("自动"), names::tongue("yue")), ("en".into(), String::new(), "yue".into()));
    }
}
