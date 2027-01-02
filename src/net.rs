//! OmniVoice (k2-fsa; 25 frames of 8 codes a second): masked diffusion over codes. A Qwen3 without a causal mask reads the text, the codes of a voice and the frames that are to be, whose codes stand
//! at a mask at first. Every step it goes over them twice, with all that and over the frames alone, guides one by the other, takes the best code of each masked cell and sets the surest of them. The
//! Higgs audio tokenizer v2 makes 24 kHz of the codes.
//!
//! The engine's own code does the same with `models/omnivoice.cpp`; codes, sounds and the network's launches are the same. Between two steps nobody waits: the choice of the cells is an op of the
//! library, and what it draws with (torch's numbers on the CPU, as the official code) is worked out ahead.

use std::collections::VecDeque;

use korat_plugin::model::{At, Engine, Entries, Field, Level, Model, Ops, Plan, Running, Tensors};
use korat_plugin::whole::{Goes, Matrices, Part, Run, Stack, Whole};
use korat_plugin::{Json, Result, bail};
use korat_planes::Dac;
use serde::{Deserialize, Serialize};

use crate::torch::{Cpu, gumbel};

/// OmniVoiceGenerationConfig
#[derive(Clone, Copy, Debug)]
pub struct Way { pub steps: usize, pub guidance: f32, pub t_shift: f32, pub layer_penalty: f32, pub position_temperature: f32, pub class_temperature: f32 }
impl Default for Way { fn default() -> Way { Way { steps: 32, guidance: 2.0, t_shift: 0.1, layer_penalty: 5.0, position_temperature: 5.0, class_temperature: 0.0 } } }

/// One go of the network: everything in front of the sound, and how many frames that has.
#[derive(Clone, Debug, Default)]
pub struct Piece { pub text: Vec<usize>, pub frames: usize }
/// ... and what it gave: codes `[frames][books]`, samples at 24 kHz.
#[derive(Clone, Debug, Default)]
pub struct Said { pub codes: Vec<usize>, pub sound: Vec<f32> }

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Net {
    path: String,
    stack: Stack,
    /// codebooks, and codes of one, the mask (the last) with them
    q: usize,
    v: usize,
    /// the codec's: codes of a book, what its decoder reads
    sounds: usize,
    d: usize,
    dac: Dac,
}

/// The rows of a pass: `[text | voice | frames]`, then, where one is guided by the other, the frames alone from `alone` on.
#[derive(Clone, Copy, Debug)]
struct Pass { text: usize, all: usize, frames: usize, alone: usize, rows: usize, guided: bool }
impl Pass {
    fn of(text: usize, voice: usize, frames: usize, guided: bool) -> Pass {
        let all = text + voice + frames;
        // (the frames alone end on a multiple of 16 too: zeros, so that the keys behind them are)
        let alone = if guided { all.next_multiple_of(16) } else { all };
        Pass { text, all, frames, alone, rows: if guided { alone + frames.next_multiple_of(16) } else { all }, guided }
    }
    fn runs(&self) -> Vec<Run> {
        let mut r = vec![Run::own(0, self.all)];
        if self.guided { r.push(Run::own(self.alone, self.frames)); }
        r
    }
    /// The frames' first row, and the head's rows: from there to the end of the frames alone.
    fn first(&self) -> usize { self.all - self.frames }
    fn heard(&self) -> usize { if self.guided { self.alone + self.frames - self.first() } else { self.frames } }
    /// Which row of the text a row begins with.
    fn words(&self) -> Vec<i32> { (0..self.rows).map(|r| if r < self.text { r as i32 } else { -1 }).collect() }
    /// `[rows][q]` codes, -1 for none.
    fn codes(&self, q: usize, voice: &[usize], frames: &[usize]) -> Vec<i32> {
        let mut c = vec![-1; self.rows * q];
        let mut put = |row: usize, v: &[usize]| c[row * q..row * q + v.len()].iter_mut().zip(v).for_each(|(c, v)| *c = *v as i32);
        put(self.text, voice);
        put(self.first(), frames);
        if self.guided { put(self.alone, frames); }
        c
    }
}
/// What positions 0 .. n turn the heads by: `[n][d / 2]` (cos, sin).
fn turns(n: usize, d: usize) -> Vec<f32> {
    let by = angles(1e6, d);
    let mut to = Vec::with_capacity(n * d);
    for at in 0..n { for b in &by { let a = at as f64 * b; to.extend([a.cos() as f32, a.sin() as f32]); } }
    to
}
/// theta^(-2 i / d) for i < d / 2, d a power of two: square roots and products alone, which every machine rounds alike (a power is another one here and there).
fn angles(theta: f64, d: usize) -> Vec<f64> {
    let (n, mut root) = (d / 2, 1.0 / theta);
    let mut by = vec![1.0; n];
    let mut bit = n / 2;
    while bit > 0 {
        root = root.sqrt();
        for (i, b) in by.iter_mut().enumerate() { if i & bit > 0 { *b *= root; } }
        bit /= 2;
    }
    by
}

/// How many cells each step sets. torch.linspace(0, 1, steps + 1) as its x86 builds round it (one fused product), shifted, in fp32; the differences in fp64.
fn schedule(cells: usize, w: &Way) -> Vec<usize> {
    let n = w.steps + 1;
    let (step, a) = (1.0 / w.steps as f32, (f64::from(w.t_shift) - 1.0) as f32);
    let t: Vec<f64> = (0..n).map(|i| {
        let v = if i < n / 2 { step * i as f32 } else { (-step).mul_add((n - i - 1) as f32, 1.0) };
        f64::from((w.t_shift * v) / (a * v + 1.0))
    }).collect();
    let mut rest = cells;
    (0..w.steps).map(|i| {
        let k = if i + 1 == w.steps { rest } else { ((cells as f64 * (t[i + 1] - t[i])).ceil() as usize).min(rest) };
        rest -= k;
        k
    }).collect()
}

/// Positions whose turns lie with the model (2 MB): two and a half minutes of text and sound. A longer pass brings its own.
const TURNS: usize = 4096;
/// Steps under way at once: one is computed, the next stands behind it.
const AHEAD: usize = 2;

impl Net {
    /// Whether these are the tensors of the Higgs audio tokenizer v2.
    pub fn is_codec(st: &Tensors) -> bool { ["quantizer.quantizers.0.codebook.embed", "fc2.weight", "acoustic_decoder.conv1.weight"].iter().all(|n| st.has(n)) }
    /// Its file and its codec's. precision: [`korat_plugin::model::Maker::precision`]'s.
    pub fn load(engine: &Engine, key: &str, path: &str, codec: &str, precision: Json, loras: &[(String, f32)]) -> Result<(Net, Model)> {
        let m = engine.model(key, |m| {
            let (st, ct) = (engine.tensors(path, &[])?, engine.tensors(codec, &[])?);
            if !["audio_embeddings.weight", "audio_heads.weight", "llm.embed_tokens.weight"].iter().all(|n| st.has(n)) { bail!("{path} is not OmniVoice"); }
            if !Net::is_codec(&ct) { bail!("{codec} is not OmniVoice's codec, the Higgs audio tokenizer v2"); }
            m.precision(precision);
            m.file("own", path, loras, &[""]);
            m.file("codec", codec, &[], &[]);
            let of = |n: &str| Ok::<_, korat_plugin::Error>(st.shape(&format!("llm.layers.0.{n}.weight"))?[0]);
            let layers = (0..).take_while(|l| st.has(&format!("llm.layers.{l}.input_layernorm.weight"))).count();
            let stack = Stack { name: "llm".into(), h: st.shape("llm.norm.weight")?[0], layers, heads: of("self_attn.q_proj")? / 128, kv: of("self_attn.k_proj")? / 128, d: 128, eps: 1e-6 };
            stack.load(m, "own", "llm.");
            m.data("turns", &turns(TURNS, stack.d));
            m.vector("audio", "own", "audio_embeddings.weight", 0);
            m.whole("heads", "own", &["audio_heads"], Part::Alone);
            let (cells, q) = (st.shape("audio_embeddings.weight")?[0], st.shape("codebook_layer_offsets").map_or(8, |s| s.iter().product()));
            if cells % q != 0 { bail!("{path}: {cells} audio embeddings for {q} codebooks"); }

            let level = |i: usize| format!("quantizer.quantizers.{i}.");
            let levels: Vec<Level> = (0..).map(level).take_while(|p| ct.has(&format!("{p}codebook.embed"))).map(|p| Level { entries: Entries::Table(format!("{p}codebook.embed")), before: None, behind: Some(format!("{p}project_out")) }).collect();
            if levels.len() != q { bail!("{codec}: {} codebooks for a model of {q}", levels.len()); }
            m.books("books", "codec", &levels, Some("fc2"), None);
            let dac = Dac::load(m, &ct, "codec", "acoustic_decoder.", "dac", false, true, &[])?;
            let n = Net { path: path.into(), stack, q, v: cells / q, sounds: ct.shape("quantizer.quantizers.0.codebook.embed")?[0], d: ct.shape("fc2.weight")?[0], dac };
            if n.dac.channels() != n.d || n.sounds + 1 != n.v { bail!("{codec}: codebooks of {} sounds, {} values wide, before a decoder of {}, for a model of {}", n.sounds, n.d, n.dac.channels(), n.v - 1); }
            m.host(serde_json::to_value(&n)?, &[]);
            Ok(())
        })?;
        Ok((serde_json::from_value(m.about.clone())?, m))
    }
    pub fn books(&self) -> usize { self.q }
    pub fn hop(&self) -> usize { self.dac.hop() }

    /// The network over the rows of a pass: the head's `[heard][q v]`, the frames' first with the text, then (guided, from [`Net::other`] on) alone.
    fn forward(&self, p: &mut Plan, s: &Pass, [codes, text, turns]: [&At; 3]) -> At {
        let (h, wide) = (self.stack.h, self.q * self.v);
        let (x, logits) = (p.buffer(s.rows * h), p.buffer(s.heard() * wide));
        let words = p.input(&s.words());
        p.op("code_rows", &[
            ("codes", codes.into()), ("table", At::from("audio").into()), ("row", words.into()), ("rows", text.into()), ("y", (&x).into()), ("t", s.rows.into()), ("q", self.q.into()), ("v", self.v.into()), ("d", h.into()),
            ("n", s.text.into()),
        ]);
        self.stack.run(p, &x, turns, &s.runs(), s.rows);
        p.whole_linear(x.at(s.first() * h), self.stack.norm(), "heads", &logits, s.heard(), Goes::Full);
        logits
    }
    fn other(&self, s: &Pass) -> usize { (s.alone - s.first()) * self.q * self.v }
    /// ... and every cell's best code with how sure it is.
    fn best(&self, p: &mut Plan, s: &Pass, logits: &At, guidance: f32) -> (At, At) {
        let (token, score) = (p.buffer(s.frames * self.q), p.buffer(s.frames * self.q));
        p.op("mask_score", &[
            ("c", logits.into()), ("u", if s.guided { logits.at(self.other(s)).into() } else { Field::None }), ("token", (&token).into()), ("score", (&score).into()), ("t", s.frames.into()), ("q", self.q.into()),
            ("v", self.v.into()), ("guidance", guidance.into()), ("mask", (self.v - 1).into()),
        ]);
        (token, score)
    }
    /// Samples `[t hop]` of codes `[t][q]`.
    fn sound(&self, p: &mut Plan, codes: &At, t: usize) -> (At, usize) {
        let (n, z) = (self.dac.len(t), p.buffer(self.d * t));
        let y = p.buffer(n);
        p.code_sum1d(codes, "books", Some("books.b".into()), &z, t, [self.q, self.sounds, self.d]);
        self.dac.run(p, &z, &y, t, false);
        (y, n)
    }
    pub fn decode(&self, engine: &Engine, m: &Model, codes: &[usize]) -> Result<Vec<f32>> {
        if codes.is_empty() || codes.len() % self.q != 0 { bail!("{} codes: a frame has {}", codes.len(), self.q); }
        if let Some(c) = codes.iter().find(|c| **c >= self.sounds) { bail!("audio code {c} outside the codebook"); }
        let mut p = Plan::new();
        let c = p.input(&codes.iter().map(|c| *c as i32).collect::<Vec<_>>());
        let (y, n) = self.sound(&mut p, &c, codes.len() / self.q);
        p.read(&y, n);
        Ok(engine.run(m, p)?.remove(0))
    }

    /// A pass' text and turns, under names of their own for as long as its steps need them.
    fn ready(&self, engine: &Engine, p: &mut Plan, s: &Pass, text: &[usize], name: usize) -> Result<[At; 2]> {
        let rows = engine.rows(&self.path, &[("llm.embed_tokens.weight", text)])?.remove(0);
        let r = p.input(&rows);
        let (d, one) = (self.stack.d, s.alone.max(s.frames));
        let to = [p.kept(&format!("text{name}"), rows.len()), p.kept(&format!("turns{name}"), s.rows * d)];
        p.copy(&r, &to[0], rows.len());
        // (both parts count from 0)
        let t = if one <= TURNS { At::from("turns") } else { p.input(&turns(one, d)) };
        p.copy(&t, &to[1], s.alone * d);
        if s.guided { p.copy(&t, to[1].at(s.alone * d), (s.rows - s.alone) * d); }
        Ok(to)
    }
    fn go(p: &mut Plan, name: usize) { for n in ["text", "turns"] { p.let_go(&format!("{n}{name}")); } }

    /// The logits `[frames][q v]` of given codes, with the text and alone (checks).
    pub fn logits(&self, engine: &Engine, m: &Model, piece: &Piece, voice: &[usize], codes: &[usize]) -> Result<[Vec<f32>; 2]> {
        let s = Pass::of(piece.text.len(), voice.len() / self.q, piece.frames, true);
        let mut p = Plan::new();
        let [text, turns] = self.ready(engine, &mut p, &s, &piece.text, 0)?;
        let c = p.input(&s.codes(self.q, voice, codes));
        let l = self.forward(&mut p, &s, [&c, &text, &turns]);
        let n = s.frames * self.q * self.v;
        p.read(&l, n);
        p.read(&l.at(self.other(&s)), n);
        let mut r = engine.run(m, p)?;
        let mut p = Plan::new();
        Net::go(&mut p, 0);
        engine.send(m, p)?;
        Ok([r.remove(0), r.remove(0)])
    }

    /// All pieces, one after the other, in the voice of these codes; without any the first piece speaks in a voice of its own and all others in that one's.
    pub fn say(&self, engine: &Engine, m: &Model, pieces: &[Piece], voice: &[usize], way: &Way, seed: u64) -> Result<Vec<Said>> {
        if way.steps == 0 || !(way.t_shift > 0.0) { bail!("steps from 1 on, a time shift above 0"); }
        let mut rng = Cpu::new(seed);
        let mut first: Vec<usize> = Vec::new();
        let mut out = Vec::with_capacity(pieces.len());
        let mut sent = VecDeque::new();
        let said = |mut r: Vec<Vec<f32>>| Said { codes: r[0].iter().map(|v| v.to_bits() as usize).collect(), sound: r.swap_remove(1) };
        for (k, piece) in pieces.iter().enumerate() {
            if piece.text.is_empty() || piece.frames == 0 { bail!("a piece of {} tokens and {} frames", piece.text.len(), piece.frames); }
            let of = if voice.is_empty() { &first[..] } else { voice };
            if way.class_temperature > 0.0 {
                out.push(self.drawn(engine, m, piece, of, way, &mut rng, k)?);
            } else {
                sent.push_back(self.steps(engine, m, piece, of, way, &mut rng, k)?);
            }
            if voice.is_empty() && k == 0 && pieces.len() > 1 {
                if let Some(r) = sent.pop_front() { out.push(said(engine.end(r)?)); }
                first = out[0].codes.clone();
            }
            while sent.len() > 1 && let Some(r) = sent.pop_front() { out.push(said(engine.end(r)?)); }
        }
        for r in sent { out.push(said(engine.end(r)?)); }
        Ok(out)
    }

    /// A piece whose cells the card chooses: every step is sent while the one before is computed. The last one gives the codes and their sound.
    #[allow(clippy::too_many_arguments)]
    fn steps(&self, engine: &Engine, m: &Model, piece: &Piece, voice: &[usize], way: &Way, rng: &mut Cpu, name: usize) -> Result<Running> {
        let (t, q, mask) = (piece.frames, self.q, self.v - 1);
        let (s, cells) = (Pass::of(piece.text.len(), voice.len() / q, t, way.guidance != 0.0), t * q);
        let mut p = Plan::new();
        let [text, turns] = self.ready(engine, &mut p, &s, &piece.text, name)?;
        let begin = p.input(&s.codes(q, voice, &vec![mask; cells]));
        let called = format!("codes{name}");
        let codes = p.kept(&called, s.rows * q);
        let mut put = |from: usize, n: usize, none: bool| p.op("places", &[("x", begin.at(from).into()), ("y", codes.at(from).into()), ("n", n.into()), ("below", self.v.into()), ("none", none.into())]);
        put(0, s.rows * q, true);
        // (of the frames' cells none is nothing: an op that sets some of them wants to know)
        put(s.first() * q, cells, false);
        if s.guided { put(s.alone * q, cells, false); }
        engine.send(m, p)?;
        // a step: the network, and the k surest cells set, in both parts of the pass
        let step = |p: &mut Plan, noise: Option<&At>, k: &At, last: bool| {
            let l = self.forward(p, &s, [&codes, &text, &turns]);
            let (token, score) = self.best(p, &s, &l, way.guidance);
            p.op("mask_pick", &[
                ("codes", codes.at(s.first() * q).into()), ("also", if s.guided { codes.at(s.alone * q).into() } else { Field::None }), ("token", token.into()), ("score", score.into()), ("noise", noise.cloned().into()),
                ("k", k.into()), ("t", t.into()), ("q", q.into()), ("mask", mask.into()), ("penalty", way.layer_penalty.into()), ("heat", if noise.is_some() { way.position_temperature.into() } else { Field::None }), ("last", last.into()),
            ]);
        };
        let set: Vec<usize> = schedule(cells, way).into_iter().filter(|k| *k > 0).collect();
        let heat = way.position_temperature > 0.0;
        let mut noise = |n: usize| if heat { rng.gumbel(n) } else { Vec::new() };
        let mut under = VecDeque::new();
        if set.len() > 1 {
            let mut p = Plan::new();
            let (z, k) = (heat.then(|| p.input(&vec![0f32; cells])), p.input(&[0i32]));
            step(&mut p, z.as_ref(), &k, false);
            let mut made = engine.made(m, p);
            for n in &set[..set.len() - 1] {
                if let Some(z) = &z { made.set(z, &noise(cells)); }
                made.set(&k, &[*n as i32]);
                under.push_back(engine.again(&mut made)?);
                while under.len() > AHEAD && let Some(r) = under.pop_front() { engine.end(r)?; }
            }
        }
        let mut p = Plan::new();
        let (z, k) = (heat.then(|| p.input(&noise(cells))), p.input(&[set[set.len() - 1] as i32]));
        step(&mut p, z.as_ref(), &k, true);
        let own = codes.at(s.first() * q);
        let (y, n) = self.sound(&mut p, &own, t);
        p.read(&own, cells);
        p.read(&y, n);
        Net::go(&mut p, name);
        p.let_go(&called);
        let last = engine.start(m, p)?;
        for r in under { engine.end(r)?; }
        Ok(last)
    }

    /// A piece whose codes are drawn as well, each among the best tenth of its book: on this side, as the engine does it, a step after the other.
    #[allow(clippy::too_many_arguments)]
    fn drawn(&self, engine: &Engine, m: &Model, piece: &Piece, voice: &[usize], way: &Way, rng: &mut Cpu, name: usize) -> Result<Said> {
        let (t, q, v, mask) = (piece.frames, self.q, self.v, self.v - 1);
        let (s, cells) = (Pass::of(piece.text.len(), voice.len() / q, t, way.guidance != 0.0), t * q);
        let mut p = Plan::new();
        let [text, turns] = self.ready(engine, &mut p, &s, &piece.text, name)?;
        engine.send(m, p)?;
        let mut codes = vec![mask; cells];
        let mut p = Plan::new();
        let c = p.input(&s.codes(q, voice, &codes));
        let l = self.forward(&mut p, &s, [&c, &text, &turns]);
        let (_, score) = self.best(&mut p, &s, &l, way.guidance);
        let few = (0.1 * v as f64).ceil() as usize;
        let (value, index) = (p.buffer(cells * few), p.buffer(cells * few));
        p.op("mask_few", &[
            ("c", (&l).into()), ("u", if s.guided { l.at(self.other(&s)).into() } else { Field::None }), ("value", (&value).into()), ("index", (&index).into()), ("t", t.into()), ("q", q.into()), ("v", v.into()),
            ("few", few.into()), ("guidance", way.guidance.into()), ("mask", mask.into()),
        ]);
        p.read(&score, cells);
        p.read(&value, cells * few);
        p.read(&index, cells * few);
        let mut made = engine.made(m, p);
        // (torch's cells run book by book, ours frame by frame)
        let cell = |i: usize| (i % t) * q + i / t;
        for k in schedule(cells, way).into_iter().filter(|k| *k > 0) {
            made.set(&c, &s.codes(q, voice, &codes));
            let r = engine.again(&mut made)?;
            let u: Vec<f32> = (0..cells * v).map(|_| rng.unit()).collect();
            let noise = if way.position_temperature > 0.0 { rng.gumbel(cells) } else { Vec::new() };
            let got = engine.end(r)?;
            let (score, value, index) = (&got[0], &got[1], &got[2]);
            let mut token = vec![0; cells];
            // (a cell that is set stays as it is, whatever would be drawn for it)
            for j in (0..cells).filter(|j| codes[cell(*j)] == mask) {
                let own = cell(j) * few..(cell(j) + 1) * few;
                let mut best = f32::NEG_INFINITY;
                for (m, x) in value[own.clone()].iter().zip(&index[own]) {
                    let x = x.to_bits() as usize;
                    let g = m / way.class_temperature + gumbel(u[j * v + x]);
                    if g > best { (best, token[cell(j)]) = (g, x); }
                }
            }
            let rank: Vec<f32> = (0..cells).map(|j| {
                let c = cell(j);
                let r = score[c] - (j / t) as f32 * way.layer_penalty;
                if codes[c] != mask { f32::NEG_INFINITY } else if noise.is_empty() { r } else { r / way.position_temperature + noise[j] }
            }).collect();
            let mut o: Vec<usize> = (0..cells).collect();
            if k < cells { o.select_nth_unstable_by(k, |a, b| rank[*b].total_cmp(&rank[*a]).then(a.cmp(b))); }
            for j in &o[..k] { codes[cell(*j)] = token[cell(*j)]; }
        }
        let mut p = Plan::new();
        Net::go(&mut p, name);
        engine.send(m, p)?;
        let sound = self.decode(engine, m, &codes)?;
        Ok(Said { codes, sound })
    }
}
