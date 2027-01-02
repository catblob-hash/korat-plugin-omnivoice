//! The other half of the Higgs audio tokenizer v2: a voice at 24 kHz -> its codes. DAC's convolutions over the sound, and the mean of a HuBERT's hidden states (at 16 kHz) through a few more; a linear
//! over both, then a residual quantiser. The engine has it as `models/higgs_encoder.cpp`.

use korat_planes::hear::{DacIn, Hubert};
use korat_planes::{After, Layer, eights, shape};
use korat_plugin::model::{Engine, Entries, Level, Model, Ops, Plan, Search};
use korat_plugin::{Result, bail};
use serde::{Deserialize, Serialize};

/// Samples of a frame of codes.
pub const HOP: usize = 960;

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Ear { dac: DacIn, hub: Hubert, first: Layer, blocks: Vec<Behind>, both: Layer, looks: Layer, q: usize, v: usize, k: usize }
/// Convolutions behind HuBERT: residual units, and one more.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct Behind { units: Vec<[Layer; 2]>, last: Layer }

impl Ear {
    pub fn load(engine: &Engine, key: &str, path: &str) -> Result<(Ear, Model)> {
        let m = engine.model(key, |m| {
            let st = &engine.tensors(path, &[])?;
            if !["quantizer.quantizers.0.project_in.weight", "semantic_model.encoder.layer_norm.weight", "encoder_semantic.conv.weight", "acoustic_encoder.snake1.alpha", "fc.weight"].iter().all(|n| st.has(n)) {
                bail!("{path} has no encoder of the Higgs audio tokenizer v2: a voice cannot be read");
            }
            m.file("own", path, &[], &[]);
            let (f, e) = ("own", "encoder_semantic.");
            let mut x = Ear { dac: DacIn::load(m, st, f, "acoustic_encoder.", "dac")?, hub: Hubert::load(m, engine, st, f, "semantic_model.", "hub")?, ..Ear::default() };
            // (it reads every second row of HuBERT's: the same convolution with both steps doubled)
            let taps = shape(st, &format!("{e}conv"))?[2];
            x.first = Layer::strided(m, st, "first", f, &format!("{e}conv"), 2, [taps / 2 * 2; 2], 2)?;
            while korat_planes::has(st, &format!("{e}conv_blocks.{}.conv", x.blocks.len())) {
                let (b, p) = (x.blocks.len(), format!("{e}conv_blocks.{}.", x.blocks.len()));
                let units = (0..).take_while(|u| korat_planes::has(st, &format!("{p}res_units.{u}.conv1"))).map(|u| {
                    Ok([Layer::conv(m, st, &format!("{b}.{u}.c1"), f, &format!("{p}res_units.{u}.conv1"), 1, false)?, Layer::conv(m, st, &format!("{b}.{u}.c2"), f, &format!("{p}res_units.{u}.conv2"), 1, false)?])
                }).collect::<Result<Vec<_>>>()?;
                let last = Layer::conv(m, st, &format!("{b}.last"), f, &format!("{p}conv"), 1, false)?;
                if units.is_empty() || last.cin != x.hub.d || last.cout != x.hub.d { bail!("{path}: unexpected convolutions behind HuBERT"); }
                x.blocks.push(Behind { units, last });
            }
            x.both = Layer::linear(m, st, "both", f, &["fc"])?;
            if x.both.cin != x.dac.channels() + x.hub.d { bail!("{path}: a linear over {} values for {} + {}", x.both.cin, x.dac.channels(), x.hub.d); }
            let level = |i: usize| format!("quantizer.quantizers.{i}.");
            let levels: Vec<Level> = (0..).map(level).take_while(|p| st.has(&format!("{p}codebook.embed"))).map(|p| Level { entries: Entries::Table(format!("{p}codebook.embed")), before: Some(format!("{p}project_in")), behind: Some(format!("{p}project_out")) }).collect();
            m.books("books", f, &levels, None, Some(Search::default()));
            let s = st.shape("quantizer.quantizers.0.codebook.embed")?;
            (x.q, x.v, x.k) = (levels.len(), s[0], s[1]);
            x.looks = Layer { name: "books.in".into(), bias: true, cin: eights(x.both.cout), cout: x.q * x.k, taps: 1, dilation: 1, stride: 1, ..Layer::default() };
            m.host(serde_json::to_value(&x)?, &[]);
            Ok(())
        })?;
        Ok((serde_json::from_value(m.about.clone())?, m))
    }

    /// Whole frames of samples at 24 kHz -> codes `[frames][books]`.
    pub fn codes(&self, engine: &Engine, m: &Model, x: &[f32]) -> Result<Vec<usize>> {
        if x.is_empty() || x.len() % HOP != 0 { bail!("a voice of {} samples: not whole frames of {HOP}", x.len()); }
        let (t, a, s) = (x.len() / HOP, self.dac.channels(), self.hub.d);
        if self.dac.len(x.len()) != t { bail!("a DAC encoder that makes {} frames of {t}", self.dac.len(x.len())); }
        // (the card goes over the sound while this side makes the other rate of it)
        let mut p = Plan::new();
        let own = p.input(x);
        let all = p.kept("heard", (a + s) * t);
        let y = p.buffer(a * t);
        self.dac.run(&mut p, &own, &y, x.len());
        p.copy(&y, &all, a * t);
        engine.send(m, p)?;

        let mut p = Plan::new();
        let own = [vec![0.0; 160], korat_speech::pcm::resample(x, 24_000, 16_000), vec![0.0; 160]].concat();
        let t2 = self.hub.len(own.len());
        if t2.div_ceil(2) != t { bail!("HuBERT made {t2} rows of {t} frames"); }
        let (low, mean) = (p.input(&own), p.buffer(s * t2));
        self.hub.mean(&mut p, &low, &mean, own.len());
        let (n, f) = (s * t, &self.first);
        // (as many zeros behind the rows as t frames take)
        let f = Layer { after: 2 * (t - 1) + 2 * (f.taps - 1) + 1 - t2 - f.before, ..f.clone() };
        let (mut y, mut sy) = (p.buffer(n), p.buffer(n));
        f.then(&mut p, &mean, None, After::Elu, Some(&y), &sy, t2);
        for (b, of) in self.blocks.iter().enumerate() {
            for (u, [c1, c2]) in of.units.iter().enumerate() {
                let (h, z, sz) = (p.buffer(n), p.buffer(n), p.buffer(n));
                c1.then(&mut p, &sy, None, After::Elu, None, &h, t);
                if u + 1 < of.units.len() { c2.then(&mut p, &h, Some((&y, None)), After::Elu, Some(&z), &sz, t); } else { c2.then(&mut p, &h, Some((&y, None)), After::None, None, &z, t); }
                (y, sy) = (z, sz);
            }
            if b + 1 == self.blocks.len() {
                of.last.run(&mut p, &y, &all.at(a * t), t);
            } else {
                let (z, sz) = (p.buffer(n), p.buffer(n));
                of.last.then(&mut p, &y, None, After::Elu, Some(&z), &sz, t);
                (y, sy) = (z, sz);
            }
        }
        let (z, looks, codes) = (p.buffer(self.both.cout * t), p.buffer(self.looks.cout * t), p.buffer(self.q * t));
        self.both.run(&mut p, &all, &z, t);
        self.looks.run(&mut p, &z, &looks, t);
        p.code_search1d(&looks, "books", true, true, &codes, t, [self.q, self.v, self.k]);
        p.read(&codes, self.q * t);
        p.let_go("heard");
        Ok(engine.run(m, p)?.remove(0).iter().map(|v| v.to_bits() as usize).collect())
    }
}
