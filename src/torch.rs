//! `torch.rand` of `torch.Generator("cpu").manual_seed(seed)`, whose numbers the official code draws with: a Mersenne twister's 24 low bits.
pub struct Cpu { s: [u32; 624], at: usize }
impl Cpu {
    pub fn new(seed: u64) -> Cpu {
        let mut s = [seed as u32; 624];
        for i in 1..624 { s[i] = (s[i - 1] ^ (s[i - 1] >> 30)).wrapping_mul(1812433253).wrapping_add(i as u32); }
        Cpu { s, at: 624 }
    }
    pub fn next(&mut self) -> u32 {
        if self.at == 624 {
            for i in 0..624 {
                let x = (self.s[i] & 0x8000_0000) | (self.s[(i + 1) % 624] & 0x7fff_ffff);
                self.s[i] = self.s[(i + 397) % 624] ^ (x >> 1) ^ if x & 1 > 0 { 0x9908_b0df } else { 0 };
            }
            self.at = 0;
        }
        let mut y = self.s[self.at];
        self.at += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^ (y >> 18)
    }
    /// In [0, 1).
    pub fn unit(&mut self) -> f32 { (self.next() & 0xff_ffff) as f32 * f32::from_bits(0x3380_0000) }
    /// n values of Gumbel noise, -ln(-ln(u + 1e-10) + 1e-10). (Every logarithm in fp64 and rounded once: fp32 ones differ from machine to machine.)
    pub fn gumbel(&mut self, n: usize) -> Vec<f32> { (0..n).map(|_| gumbel(self.unit())).collect() }
}
pub fn gumbel(u: f32) -> f32 {
    let ln = |x: f32| f64::from(x).ln() as f32;
    -ln(-ln(u + 1e-10) + 1e-10)
}

#[cfg(test)]
mod tests {
    /// The standard's own check of mt19937: the 10000th number of the default seed.
    #[test]
    fn it_is_the_standard_s() {
        let mut r = super::Cpu::new(5489);
        assert_eq!((0..10000).map(|_| r.next()).last(), Some(4123659995));
    }
}
