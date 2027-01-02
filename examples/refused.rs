//! Plans that name what is not there: each is refused with words, and the engine goes on. refused ENGINE MODEL_DIR
use korat_plugin::line::Line;
use korat_plugin::model::{At, Engine, Field, Ops, Plan};
use korat_plugin::whole::{Goes, Run, Shape, Whole, room};
use korat_plugin::Json;
use omnivoice::net::Net;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let line = Line::new(&a[1]).unwrap();
    let engine = Engine::new(Box::new(&line));
    let (_, m) = Net::load(&engine, "omni", &format!("{}/model.safetensors", a[2]), &format!("{}/audio_tokenizer/model.safetensors", a[2]), Json::Null, &[]).unwrap_or_else(|e| panic!("{e:?}"));
    let s = Shape { heads: 16, kv: 8, d: 128 };
    let (rows, h, wq, wk) = (64usize, 1024usize, 2048usize, 1024usize);
    let attention = |runs: Vec<[i32; 4]>, rows: usize, keys: usize, o: usize, most: usize| move |p: &mut Plan| {
        let (q, k, v) = (p.buffer(rows * wq / 2), p.buffer(64 * wk / 2), p.buffer(room(64) * wk / 2));
        let (of, o) = (p.input(&runs.concat()), p.buffer(o));
        p.op("whole_attention", &[("q", (&q).into()), ("k", (&k).into()), ("v", (&v).into()), ("runs", of.into()), ("o", (&o).into()), ("n", 2usize.into()), ("rows", rows.into()), ("keys", keys.into()), ("heads", 16usize.into()), ("kv_heads", 8usize.into()),
            ("d", 128usize.into()), ("most", most.into())]);
        o
    };
    let ok = vec![[0, 32, 0, 32], [32, 32, 32, 32]];
    let qkv = |w: &'static str, x: usize, q: usize, s: Shape| move |p: &mut Plan| {
        let (x, cs, q, k, v) = (p.input(&vec![0.5f32; x]), p.input(&vec![0.5f32; rows * 128]), p.buffer(q), p.buffer(rows * wk / 2), p.buffer(room(rows) * wk / 2));
        p.whole_qkv(&x, ("llm.0.n1".into(), 1e-6), w, ["llm.0.qn".into(), "llm.0.kn".into()], &cs, [&q, &k, &v], rows, s);
        q
    };
    let codes = |code: i32, row: i32, given: bool| move |p: &mut Plan| {
        let (c, r, t, y) = (p.input(&vec![code; 8 * 4]), p.input(&[row; 4]), p.input(&vec![0f32; 2 * h]), p.buffer(4 * h));
        let c = if given { c } else { let b = p.buffer(32); p.copy(&c, &b, 32); b };
        p.op("code_rows", &[("codes", c.into()), ("table", At::from("audio").into()), ("row", r.into()), ("rows", t.into()), ("y", (&y).into()), ("t", 4usize.into()), ("q", 8usize.into()), ("v", 1025usize.into()), ("d", h.into()), ("n", 2usize.into())]);
        y
    };
    let pick = |vouched: bool, k: i32, cells: usize| move |p: &mut Plan| {
        let (c, z, k, b) = (p.input(&vec![1024i32; 32]), p.input(&vec![0f32; cells]), p.input(&[k]), p.buffer(32));
        if vouched { p.op("places", &[("x", (&c).into()), ("y", (&b).into()), ("n", 32usize.into()), ("below", 1025usize.into())]) } else { p.copy(&c, &b, 32) }
        let (t, s) = (p.buffer(32), p.buffer(32));
        p.op("mask_pick", &[("codes", (&b).into()), ("token", (&t).into()), ("score", (&s).into()), ("noise", z.into()), ("k", k.into()), ("t", 4usize.into()), ("q", 8usize.into()), ("mask", 1024usize.into())]);
        b
    };
    type Made<'a> = Box<dyn Fn(&mut Plan) -> At + 'a>;
    let all: Vec<(&str, bool, Made)> = vec![
        ("attention", true, Box::new(attention(ok.clone(), 64, 64, 64 * wq / 2, room(64)))),
        ("queries behind the rows", false, Box::new(attention(vec![[0, 32, 0, 32], [32, 33, 32, 32]], 64, 64, 64 * wq / 2, room(64)))),
        ("keys behind the keys", false, Box::new(attention(vec![[0, 32, 0, 32], [32, 32, 48, 32]], 64, 64, 64 * wq / 2, room(64)))),
        ("a key below 0", false, Box::new(attention(vec![[0, 32, -16, 32], [32, 32, 32, 32]], 64, 64, 64 * wq / 2, room(64)))),
        ("runs across each other", false, Box::new(attention(vec![[0, 32, 0, 32], [16, 32, 32, 32]], 64, 64, 64 * wq / 2, room(64)))),
        ("a run less", false, Box::new(attention(vec![[0, 32, 0, 32]], 64, 64, 64 * wq / 2, room(64)))),
        ("a short o", false, Box::new(attention(ok.clone(), 64, 64, 64 * wq / 2 - 1, room(64)))),
        ("more keys than k has", false, Box::new(attention(vec![[0, 32, 0, 32], [32, 32, 64, 32]], 64, 128, 64 * wq / 2, 192))),
        ("a v that ends early", false, Box::new(attention(ok, 64, 64, 64 * wq / 2, 64 * 40))),
        ("q, k and v", true, Box::new(qkv("llm.0.qkv", rows * h, rows * wq / 2, s))),
        ("another matrix", false, Box::new(qkv("llm.0.o", rows * h, rows * wq / 2, s))),
        ("a gate for a projection", false, Box::new(qkv("llm.0.up", rows * h, rows * wq / 2, s))),
        ("a short x", false, Box::new(qkv("llm.0.qkv", rows * h - 1, rows * wq / 2, s))),
        ("a short q", false, Box::new(qkv("llm.0.qkv", rows * h, rows * wq / 2 - 1, s))),
        ("other heads", false, Box::new(qkv("llm.0.qkv", rows * h, rows * wq / 2, Shape { heads: 8, kv: 8, d: 128 }))),
        ("rows onto the model", false, Box::new(|p| { let x = p.input(&vec![0f32; 2 * h]); p.whole_linear(&x, Some(("llm.norm".into(), 1e-6)), "heads", "audio", 2, Goes::Full); x })),
        ("rows of codes", true, Box::new(codes(-1, 1, true))),
        ("a code no book has", false, Box::new(codes(1025, 1, true))),
        ("a code below none", false, Box::new(codes(-2, 1, true))),
        ("a row there is not", false, Box::new(codes(3, 2, true))),
        ("codes nobody vouches for", false, Box::new(codes(3, 1, false))),
        ("a pick", true, Box::new(pick(true, 3, 32))),
        ("a pick of more than all", true, Box::new(pick(true, 99, 32))),
        ("a pick of fewer than none", false, Box::new(pick(true, -1, 32))),
        ("a pick from codes nobody vouches for", false, Box::new(pick(false, 3, 32))),
        ("a pick with little noise", false, Box::new(pick(true, 3, 31))),
        ("a number past its bound", false, Box::new(|p| { let (x, y) = (p.input(&[5i32]), p.buffer(1)); p.op("places", &[("x", x.into()), ("y", (&y).into()), ("n", 1usize.into()), ("below", 5usize.into())]); y })),
        ("the best of too few", false, Box::new(|p| {
            let (c, v, i) = (p.input(&vec![0f32; 64]), p.buffer(64), p.buffer(64));
            p.op("mask_few", &[("c", c.into()), ("u", Field::None), ("value", (&v).into()), ("index", i.into()), ("t", 1usize.into()), ("q", 1usize.into()), ("v", 64usize.into()), ("few", 64usize.into())]);
            v
        })),
    ];
    let _ = Run::own(0, 1);
    let mut wrong = 0;
    for (what, good, make) in all {
        let mut p = Plan::new();
        let y = make(&mut p);
        p.read(&y, 1);
        let r = engine.run(&m, p);
        if r.is_ok() != good { wrong += 1; }
        println!("{} {what}: {}", if r.is_ok() == good { "  " } else { "!!" }, r.map_or_else(|e| e.words().to_owned(), |_| "runs".into()));
    }
    println!("{wrong} wrong");
}
