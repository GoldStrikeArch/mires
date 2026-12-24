// The seeded program of `libraries/alien-signals/reference.mjs`.
type input = {
  seed: int,
  salt: int,
  width: int,
  layers: int,
  scopes: int,
  effects: int,
  steps: int,
  writes: int,
  churn: int,
  detail: bool,
}

let mulberry32 = (seed: int) => {
  let state = ref(seed)
  () => {
    state := state.contents + 0x6d2b79f5
    let s = state.contents
    let t = Math.Int.imul(s ^^^ s >>> 15, 1 ||| s)
    let t = (t + Math.Int.imul(t ^^^ t >>> 7, 61 ||| t)) ^^^ t
    let bits = Int.toFloat(t ^^^ t >>> 14)
    (bits < 0. ? bits + 4294967296. : bits) / 4294967296.
  }
}

let mix = (hash, value) => Math.Int.imul(hash, 31) + value

let run = (input: input): array<array<int>> => {
  System.reset()
  let next = mulberry32(input.seed)
  let int = n => Int.fromFloat(next() * Int.toFloat(n))
  let value = () => int(1000) + 16 * input.salt
  let width = input.width
  let computes = ref(0)
  let runs = ref(0)
  let cleanups = ref(0)
  let sink = ref(0)

  let sources: array<Signals.signal> = []
  for _ in 0 to width - 1 {
    sources->Array.push(Signals.signal(value()))
  }
  let write = () => {
    let source = sources->Array.getUnsafe(int(width))
    source.write(value())
  }
  let layer = ref(sources->Array.map(source => source.read))
  for _ in 0 to input.layers - 1 {
    let below = layer.contents
    let above = []
    for i in 0 to width - 1 {
      let a = below->Array.getUnsafe(i)
      let b = below->Array.getUnsafe(int(width))
      let c = below->Array.getUnsafe(int(width))
      let kind = int(4)
      above->Array.push(
        Signals.computed(() => {
          computes := computes.contents + 1
          let x = a()
          switch kind {
          | 0 => (x &&& 1) === 1 ? x + b() : x - c()
          | 1 =>
            let y = x + b()
            y + c()
          | 2 => x &&& 15
          | _ => x + 1
          }
        }),
      )
    }
    layer := above
  }
  let top = layer.contents

  let watch = nested => {
    let a = top->Array.getUnsafe(int(width))
    let b = top->Array.getUnsafe(int(width))
    let c = (sources->Array.getUnsafe(int(width))).read
    Signals.effect(() => {
      runs := runs.contents + 1
      let x = a()
      sink := mix(sink.contents, x + b())
      if nested {
        Signals.effect(
          () => {
            runs := runs.contents + 1
            sink := mix(sink.contents, c())
            None
          },
        )->ignore
      }
      Some(() => cleanups := cleanups.contents + 1)
    })->ignore
  }
  let group = () =>
    Signals.effectScope(() =>
      for i in 0 to input.effects - 1 {
        watch(mod(i, 4) === 3)
      }
    )

  let scopes = []
  for _ in 0 to input.scopes - 1 {
    scopes->Array.push(group())
  }
  let out = []
  for step in 0 to input.steps - 1 {
    Signals.startBatch()
    for _ in 0 to input.writes - 1 {
      write()
    }
    Signals.endBatch()
    write()
    if input.churn > 0 && Array.length(scopes) > 0 && mod(step, input.churn) === input.churn - 1 {
      let index = int(Array.length(scopes))
      let dispose = scopes->Array.getUnsafe(index)
      dispose()
      scopes->Array.setUnsafe(index, group())
    }
    if input.detail {
      out->Array.push([sink.contents, computes.contents, runs.contents, cleanups.contents])
    }
  }
  let values = ref(0)
  top->Array.forEach(read => values := mix(values.contents, read()))
  scopes->Array.forEach(dispose => dispose())
  (sources->Array.getUnsafe(0)).write(value())
  out->Array.push([
    sink.contents,
    computes.contents,
    runs.contents,
    cleanups.contents,
    values.contents,
  ])
  out
}
