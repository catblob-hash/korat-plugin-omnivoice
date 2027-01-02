//!
//! writes JOB/OUT_{codes.i32, speech.f32, wav.f32, cond.f32, uncond.f32}
use korat_plugin::line::Line;
use korat_plugin::model::Engine;
use korat_plugin::{Json, json};
use omnivoice::net::{Net, Piece, Way};

fn read(p: &str) -> Vec<u32> { std::fs::read(p).unwrap_or_else(|e| panic!("{p}: {e}")).chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect() }
fn write(p: String, v: impl Iterator<Item = u32>) { std::fs::write(p, v.flat_map(u32::to_le_bytes).collect::<Vec<u8>>()).unwrap(); }

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let line = Line::new(&a[1]).unwrap();
    let engine = Engine::new(Box::new(&line));
    engine.free_rounding(a.iter().any(|a| a == "free"));
    let (dir, job, out) = (&a[2], &a[3], format!("{}/{}", a[3], a[4]));
    let precision = a.get(5).filter(|p| p.contains('/')).map_or(Json::Null, |p| { let (w, a) = p.split_once('/').unwrap(); json!({"w": w, "a": a}) });
    let j: Json = serde_json::from_slice(&std::fs::read(format!("{job}/job.json")).unwrap()).unwrap();
    let list = |n: &str| read(&format!("{job}/{n}.i32")).into_iter().map(|c| c as usize).collect::<Vec<_>>();
    let f = |k: &str, or: f64| j[k].as_f64().unwrap_or(or) as f32;
    let way = Way { steps: j["steps"].as_u64().unwrap_or(32) as usize, guidance: f("guidance", 2.0), class_temperature: f("class_temperature", 0.0), ..Way::default() };
    let (piece, voice, codes) = (Piece { text: list("text"), frames: j["T"].as_u64().unwrap() as usize }, list("ref"), list("codes"));
    let loras: Vec<(String, f32)> = std::env::var("LORA").ok().map(|l| (l, 0.8)).into_iter().collect();
    let file = if std::path::Path::new(dir).is_dir() { format!("{dir}/model.safetensors") } else { dir.clone() };
    let codec = std::path::Path::new(&file).with_file_name("audio_tokenizer/model.safetensors");
    let t = std::time::Instant::now();
    let (net, m) = Net::load(&engine, "omni", &file, &codec.to_string_lossy(), precision, &loras).unwrap_or_else(|e| panic!("{e:?}"));
    println!("loaded in {:.0} ms", t.elapsed().as_secs_f64() * 1e3);
    if a.iter().any(|a| a == "logits") {
        line.turn();
        let [c, u] = net.logits(&engine, &m, &piece, &voice, &codes).unwrap_or_else(|e| panic!("{e:?}"));
        println!("logits {:?}", line.runs());
        write(format!("{out}_cond.f32"), c.iter().map(|v| v.to_bits()));
        write(format!("{out}_uncond.f32"), u.iter().map(|v| v.to_bits()));
        let w = net.decode(&engine, &m, &codes).unwrap_or_else(|e| panic!("{e:?}"));
        write(format!("{out}_wav.f32"), w.iter().map(|v| v.to_bits()));
    }
    let times: usize = a.iter().skip(5).find_map(|n| n.parse().ok()).unwrap_or(1);
    for n in 0..times {
        line.turn();
        let t = std::time::Instant::now();
        let s = net.say(&engine, &m, std::slice::from_ref(&piece), &voice, &way, j["seed"].as_u64().unwrap_or(0)).unwrap_or_else(|e| panic!("{e:?}")).remove(0);
        println!("{} steps and the codec {:.1} ms; {:?}", way.steps, t.elapsed().as_secs_f64() * 1e3, line.runs());
        if n == 0 {
            write(format!("{out}_codes.i32"), s.codes.iter().map(|v| *v as u32));
            write(format!("{out}_speech.f32"), s.sound.iter().map(|v| v.to_bits()));
        }
    }
}
