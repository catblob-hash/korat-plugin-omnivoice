//! hear ENGINE CODEC JOB_DIR OUT [times]; writes JOB/OUT_codes.i32 of JOB/wav.f32
use korat_plugin::line::Line;
use korat_plugin::model::Engine;
use omnivoice::ear::Ear;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let line = Line::new(&a[1]).unwrap();
    let engine = Engine::new(Box::new(&line));
    let x: Vec<f32> = std::fs::read(format!("{}/wav.f32", a[3])).unwrap().chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let (e, m) = Ear::load(&engine, "ear", &a[2]).unwrap_or_else(|e| panic!("{e:?}"));
    for n in 0..a.get(5).map_or(1, |n| n.parse().unwrap()) {
        line.turn();
        let t = std::time::Instant::now();
        let c = e.codes(&engine, &m, &x).unwrap_or_else(|e| panic!("{e:?}"));
        println!("{:.1} s of sound, {} codes: {:.1} ms; {:?}", x.len() as f64 / 24e3, c.len(), t.elapsed().as_secs_f64() * 1e3, line.runs());
        if n == 0 { std::fs::write(format!("{}/{}_codes.i32", a[3], a[4]), c.iter().flat_map(|v| (*v as i32).to_le_bytes()).collect::<Vec<u8>>()).unwrap(); }
    }
}
