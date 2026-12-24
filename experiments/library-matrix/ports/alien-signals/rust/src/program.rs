//! The seeded program of `libraries/alien-signals/reference.mjs`.

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;
use core::cell::Cell;

use crate::runtime::{Computed, Disposer, Runtime, Signal};

pub struct Input {
    pub seed: i32,
    pub salt: i32,
    pub width: usize,
    pub layers: usize,
    pub scopes: usize,
    pub effects: usize,
    pub steps: usize,
    pub writes: usize,
    pub churn: usize,
    pub detail: bool,
}

struct Random {
    state: u32,
    offset: i32,
}

impl Random {
    fn next(&mut self) -> f64 {
        self.state = self.state.wrapping_add(0x6d2b_79f5);
        let mut t = (self.state ^ (self.state >> 15)).wrapping_mul(1 | self.state);
        t = t.wrapping_add((t ^ (t >> 7)).wrapping_mul(61 | t)) ^ t;
        f64::from(t ^ (t >> 14)) / 4_294_967_296.0
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() * n as f64) as usize
    }

    fn value(&mut self) -> i32 {
        ((self.next() * 1000.0) as i32).wrapping_add(self.offset)
    }
}

fn mix(hash: i32, value: i32) -> i32 {
    hash.wrapping_mul(31).wrapping_add(value)
}

/// What a computed reads: the layer below it, which is the signals for the first layer.
#[derive(Clone, Copy)]
enum Source {
    Signal(Signal),
    Computed(Computed),
}

impl Source {
    fn get(&self, rt: &mut Runtime<'_>) -> i32 {
        match self {
            Source::Signal(signal) => signal.get(rt),
            Source::Computed(computed) => computed.get(rt),
        }
    }
}

#[derive(Default)]
struct Counters {
    sink: Cell<i32>,
    computes: Cell<i32>,
    runs: Cell<i32>,
    cleanups: Cell<i32>,
}

impl Counters {
    fn row(&self) -> Vec<i32> {
        vec![
            self.sink.get(),
            self.computes.get(),
            self.runs.get(),
            self.cleanups.get(),
        ]
    }

    fn sink(&self, value: i32) {
        self.sink.set(mix(self.sink.get(), value));
    }
}

fn increment(counter: &Cell<i32>) {
    counter.set(counter.get() + 1);
}

fn write(rt: &mut Runtime<'_>, random: &mut Random, sources: &[Signal]) {
    let source = sources[random.below(sources.len())];
    source.set(rt, random.value());
}

fn watch<'a>(
    rt: &mut Runtime<'a>,
    random: &mut Random,
    counters: &'a Counters,
    top: &[Source],
    sources: &[Signal],
    nested: bool,
) {
    let a = top[random.below(top.len())];
    let b = top[random.below(top.len())];
    let c = sources[random.below(sources.len())];
    rt.effect(move |rt| {
        increment(&counters.runs);
        let x = a.get(rt);
        counters.sink(x.wrapping_add(b.get(rt)));
        if nested {
            rt.effect(move |rt| {
                increment(&counters.runs);
                counters.sink(c.get(rt));
                None
            });
        }
        Some(Box::new(|_| increment(&counters.cleanups)))
    });
}

fn group<'a>(
    rt: &mut Runtime<'a>,
    random: &mut Random,
    counters: &'a Counters,
    top: &[Source],
    sources: &[Signal],
    effects: usize,
) -> Disposer {
    rt.effect_scope(|rt| {
        for i in 0..effects {
            watch(rt, random, counters, top, sources, i % 4 == 3);
        }
    })
}

pub fn run(input: &Input) -> Vec<Vec<i32>> {
    let counters = Counters::default();
    let counters = &counters;
    let rt = &mut Runtime::default();
    let random = &mut Random {
        state: input.seed as u32,
        offset: input.salt.wrapping_mul(16),
    };
    let width = input.width;

    let sources: Vec<Signal> = (0..width).map(|_| rt.signal(random.value())).collect();
    let mut layer: Vec<Source> = sources
        .iter()
        .map(|&signal| Source::Signal(signal))
        .collect();
    for _ in 0..input.layers {
        let below = layer;
        layer = Vec::with_capacity(width);
        for &a in &below {
            let b = below[random.below(width)];
            let c = below[random.below(width)];
            let kind = random.below(4);
            layer.push(Source::Computed(rt.computed(move |rt| {
                increment(&counters.computes);
                let x = a.get(rt);
                match kind {
                    0 if x & 1 == 1 => x.wrapping_add(b.get(rt)),
                    0 => x.wrapping_sub(c.get(rt)),
                    1 => {
                        let y = x.wrapping_add(b.get(rt));
                        y.wrapping_add(c.get(rt))
                    }
                    2 => x & 15,
                    _ => x.wrapping_add(1),
                }
            })));
        }
    }
    let top = layer;

    let mut scopes: Vec<Disposer> = (0..input.scopes)
        .map(|_| group(rt, random, counters, &top, &sources, input.effects))
        .collect();
    let mut out = Vec::new();
    for step in 0..input.steps {
        rt.start_batch();
        for _ in 0..input.writes {
            write(rt, random, &sources);
        }
        rt.end_batch();
        write(rt, random, &sources);
        if input.churn > 0 && !scopes.is_empty() && step % input.churn == input.churn - 1 {
            let index = random.below(scopes.len());
            scopes[index].dispose(rt);
            scopes[index] = group(rt, random, counters, &top, &sources, input.effects);
        }
        if input.detail {
            out.push(counters.row());
        }
    }
    let mut values = 0;
    for &source in &top {
        values = mix(values, source.get(rt));
    }
    for scope in &scopes {
        scope.dispose(rt);
    }
    sources[0].set(rt, random.value());
    let mut totals = counters.row();
    totals.push(values);
    out.push(totals);
    out
}
