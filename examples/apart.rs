//! Check the same attention with explicit groups, ordinary graph edges and forced singletons. apart ENGINE MODEL_DIR [W/A]
use korat_plugin::line::Line;
use korat_plugin::model::{At, Engine, Plan};
use korat_plugin::whole::{Goes, Run, Shape, Stack, Whole, room};
use korat_plugin::{Json, json};
use omnivoice::net::Net;
use omnivoice::torch::Cpu;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let line = Line::new(&a[1]).unwrap();
    let engine = Engine::new(Box::new(&line));
    let precision = a.get(3).map_or(Json::Null, |p| { let (w, a) = p.split_once('/').unwrap(); json!({"w": w, "a": a}) });
    let (_, m) = Net::load(&engine, "omni", &format!("{}/model.safetensors", a[2]), &format!("{}/audio_tokenizer/model.safetensors", a[2]), precision, &[]).unwrap_or_else(|e| panic!("{e:?}"));
    let net = Stack { name: "llm".into(), h: 1024, layers: 2, heads: 16, kv: 8, d: 128, eps: 1e-6 };
    let own = |l: &[(usize, usize)]| l.iter().map(|r| Run::own(r.0, r.1)).collect::<Vec<_>>();
    for (what, rows, runs) in [
        ("one", 300, own(&[(0, 300)])), ("a guided pass", 640, own(&[(0, 375), (384, 250)])), ("three, one distance apart", 560, own(&[(0, 200), (208, 200), (416, 130)])), ("anywhere", 470, own(&[(0, 100), (112, 300), (416, 50)])),
        ("the longest behind", 640, own(&[(0, 200), (320, 310)])), ("few", 40, own(&[(0, 9), (16, 5)])),
    ] {
        let mut rng = Cpu::new(rows as u64);
        let mut x = vec![0f32; rows * net.h];
        for r in &runs { x[r.first * net.h..(r.first + r.rows) * net.h].iter_mut().for_each(|v| *v = rng.unit() * 2.0 - 1.0); }
        let cs: Vec<f32> = (0..rows * net.d / 2).flat_map(|i| { let a = (i * 7 % 1000) as f64 / 100.0; [a.cos() as f32, a.sin() as f32] }).collect();
        let run = |manual: bool, separate: bool| {
            let mut p = Plan::new();
            let (given, cs, y) = (p.input(&x), p.input(&cs), p.buffer(x.len()));
            use korat_plugin::model::Ops;
            p.copy(&given, &y, x.len());
            if !manual {
                let s = Shape { heads: net.heads, kv: net.kv, d: net.d };
                let of = p.input(&runs.iter().flat_map(|r| [r.first as i32, r.rows as i32, r.keys_first as i32, r.keys as i32]).collect::<Vec<_>>());
                for l in 0..net.layers {
                    let (n, at) = (|x: &str| format!("llm.{l}.{x}"), |x: &str| At::from(format!("llm.{l}.{x}").as_str()));
                    let (wq, wk) = (net.heads * net.d, net.kv * net.d);
                    let (q, k, v, o) = (p.buffer(rows * wq / 2), p.buffer(rows * wk / 2), p.buffer(room(rows) * wk / 2), p.buffer(rows * wq / 2));
                    if separate {
                        p.fuse(|g| g.whole_qkv(&y, (at("n1"), net.eps), &n("qkv"), [at("qn"), at("kn")], &cs, [&q, &k, &v], rows, s));
                        p.fuse(|g| g.whole_attention([&q, &k, &v], (&of, runs.len()), &o, rows, rows, s));
                        p.fuse(|g| g.whole_linear(&o, None, &n("o"), &y, rows, Goes::Onto));
                    } else {
                        p.whole_qkv(&y, (at("n1"), net.eps), &n("qkv"), [at("qn"), at("kn")], &cs, [&q, &k, &v], rows, s);
                        p.whole_attention([&q, &k, &v], (&of, runs.len()), &o, rows, rows, s);
                        p.whole_linear(&o, None, &n("o"), &y, rows, Goes::Onto);
                    }
                    p.whole_mlp(&y, (at("n2"), net.eps), [&n("up"), &n("down")], &y, rows);
                }
            } else {
                p.whole_groups(true);
                net.run(&mut p, &y, &cs, &runs, rows);
            }
            p.read(&y, x.len());
            line.turn();
            let r = engine.run(&m, p).unwrap_or_else(|e| panic!("{e:?}")).remove(0);
            (r, line.runs().launches)
        };
        let ((a, la), (b, lb), (c, lc)) = (run(true, false), run(false, false), run(false, true));
        assert!(a.iter().all(|v| v.is_finite()) && a != x, "{what}");
        for other in [&b, &c] {
            assert!(a.iter().map(|x| x.to_bits()).eq(other.iter().map(|x| x.to_bits())), "{what}");
        }
        assert_eq!((la, lb, lc), (5, 5, 9), "{what}");
        println!("{what}: same bits ({la} explicit, {lb} automatic, {lc} separate)");
    }
}
