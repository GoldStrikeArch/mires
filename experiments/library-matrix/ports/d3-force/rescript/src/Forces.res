// The forces of d3-force 3.0.1: manyBody.js, link.js, collide.js, x.js, y.js and center.js.
// A force is d3's function and its `initialize` method.

open Quadtree
open Random

type force = {
  apply: float => unit,
  initialize: (array<node>, Random.t) => unit,
}

let square = x => x *. x

let manyBody = (~strength, ~theta, ~distanceMax=infinity) => {
  let nodes = ref([])
  let random = ref(() => 0.)
  let strengths = ref([])
  let distanceMin2 = 1.
  let distanceMax2 = square(distanceMax)
  let theta2 = square(theta)

  let accumulate = (quad, _, _, _, _) =>
    switch quad {
    // For internal nodes, accumulate forces from child quadrants.
    | Internal(quad) =>
      let strength = ref(0.)
      let weight = ref(0.)
      let x = ref(0.)
      let y = ref(0.)
      for i in 0 to 3 {
        switch quad.children->Array.getUnsafe(i) {
        | Some(Leaf({value, x: qx, y: qy}) | Internal({value, x: qx, y: qy})) =>
          let c = Math.abs(value)
          if c != 0. {
            strength := strength.contents +. value
            weight := weight.contents +. c
            x := x.contents +. c *. qx
            y := y.contents +. c *. qy
          }
        | None => ()
        }
      }
      quad.x = x.contents /. weight.contents
      quad.y = y.contents /. weight.contents
      quad.value = strength.contents

    // For leaf nodes, accumulate forces from coincident quadrants.
    | Leaf(leaf) =>
      leaf.x = leaf.data.x
      leaf.y = leaf.data.y
      let strength = ref(0.)
      let q = ref(Some(quad))
      while q.contents != None {
        switch q.contents {
        | Some(Leaf({data, next})) =>
          strength := strength.contents +. strengths.contents->Array.getUnsafe(data.index)
          q := next
        | _ => ()
        }
      }
      leaf.value = strength.contents
    }

  let apply = alpha => {
    let nodes = nodes.contents
    let strengths = strengths.contents
    let random = random.contents
    let tree = quadtree(nodes, d => d.x, d => d.y)
    tree->visitAfter(accumulate)
    for i in 0 to nodes->Array.length - 1 {
      let node = nodes->Array.getUnsafe(i)
      tree->visit((quad, x1, _, x2, _) => {
        let Leaf({value, x: qx, y: qy}) | Internal({value, x: qx, y: qy}) = quad
        if value == 0. {
          true
        } else {
          let x = ref(qx -. node.x)
          let y = ref(qy -. node.y)
          let w = x2 -. x1
          let l = ref(x.contents *. x.contents +. y.contents *. y.contents)

          // Apply the Barnes-Hut approximation if possible.
          // Limit forces for very close nodes; randomize direction if coincident.
          if w *. w /. theta2 < l.contents {
            if l.contents < distanceMax2 {
              if x.contents == 0. {
                x := jiggle(random)
                l := l.contents +. x.contents *. x.contents
              }
              if y.contents == 0. {
                y := jiggle(random)
                l := l.contents +. y.contents *. y.contents
              }
              if l.contents < distanceMin2 {
                l := Math.sqrt(distanceMin2 *. l.contents)
              }
              node.vx = node.vx +. x.contents *. value *. alpha /. l.contents
              node.vy = node.vy +. y.contents *. value *. alpha /. l.contents
            }
            true
          } else {
            // Otherwise, process points directly.
            switch quad {
            | Leaf({data, next}) if l.contents < distanceMax2 =>
              // Limit forces for very close nodes; randomize direction if coincident.
              if data !== node || next != None {
                if x.contents == 0. {
                  x := jiggle(random)
                  l := l.contents +. x.contents *. x.contents
                }
                if y.contents == 0. {
                  y := jiggle(random)
                  l := l.contents +. y.contents *. y.contents
                }
                if l.contents < distanceMin2 {
                  l := Math.sqrt(distanceMin2 *. l.contents)
                }
              }
              let q = ref(Some(quad))
              while q.contents != None {
                switch q.contents {
                | Some(Leaf({data, next})) =>
                  if data !== node {
                    let w = strengths->Array.getUnsafe(data.index) *. alpha /. l.contents
                    node.vx = node.vx +. x.contents *. w
                    node.vy = node.vy +. y.contents *. w
                  }
                  q := next
                | _ => ()
                }
              }
            | _ => ()
            }
            false
          }
        }
      })
    }
  }

  {
    apply,
    initialize: (n, r) => {
      nodes := n
      random := r
      strengths := Array.make(~length=n->Array.length, 0.)
      n->Array.forEach((node: node) => strengths.contents->Array.setUnsafe(node.index, strength))
    },
  }
}

type link = {
  sourceId: int,
  targetId: int,
}

/** A link whose ends are resolved: d3 replaces the ids in the link by the nodes. */
type resolved = {index: int, source: node, target: node}

let link = (links: array<link>, ~distance, ~iterations) => {
  let random = ref(() => 0.)
  let resolved = ref([])
  let strengths = ref([])
  let distances = ref([])
  let bias = ref([])

  let apply = alpha => {
    let random = random.contents
    let links = resolved.contents
    let strengths = strengths.contents
    let distances = distances.contents
    let bias = bias.contents
    for _ in 1 to iterations {
      for i in 0 to links->Array.length - 1 {
        let {source, target} = links->Array.getUnsafe(i)
        let x = target.x +. target.vx -. source.x -. source.vx
        let x = x == 0. || Float.isNaN(x) ? jiggle(random) : x
        let y = target.y +. target.vy -. source.y -. source.vy
        let y = y == 0. || Float.isNaN(y) ? jiggle(random) : y
        let l = Math.sqrt(x *. x +. y *. y)
        let l = (l -. distances->Array.getUnsafe(i)) /. l *. alpha *. strengths->Array.getUnsafe(i)
        let x = x *. l
        let y = y *. l
        let b = bias->Array.getUnsafe(i)
        target.vx = target.vx -. x *. b
        target.vy = target.vy -. y *. b
        let b = 1. -. b
        source.vx = source.vx +. x *. b
        source.vy = source.vy +. y *. b
      }
    }
  }

  let initialize = (nodes: array<node>, r) => {
    random := r
    let nodeById = Map.fromArray(nodes->Array.map(d => (d.index, d)))
    let find = id =>
      switch nodeById->Map.get(id) {
      | Some(node) => node
      | None => JsError.throwWithMessage("node not found: " ++ id->Int.toString)
      }
    let count = Array.make(~length=nodes->Array.length, 0)
    let increment = i => count->Array.setUnsafe(i, count->Array.getUnsafe(i) + 1)
    let countOf = (node: node) => count->Array.getUnsafe(node.index)
    let links = links->Array.mapWithIndex(({sourceId, targetId}, index) => {
      let source = find(sourceId)
      let target = find(targetId)
      increment(source.index)
      increment(target.index)
      {index, source, target}
    })
    resolved := links
    bias :=
      links->Array.map(({source, target}) =>
        countOf(source)->Int.toFloat /. (countOf(source) + countOf(target))->Int.toFloat
      )
    strengths :=
      links->Array.map(({source, target}) =>
        1. /. Math.Int.min(countOf(source), countOf(target))->Int.toFloat
      )
    distances := links->Array.map(_ => distance)
  }

  {apply, initialize}
}

let collide = (~radius, ~iterations) => {
  let nodes = ref([])
  let random = ref(() => 0.)
  let radii = ref([])
  let strength = 1.

  let prepare = (quad, _, _, _, _) =>
    switch quad {
    | Leaf(leaf) => leaf.r = radii.contents->Array.getUnsafe(leaf.data.index)
    | Internal(quad) =>
      quad.r = 0.
      for i in 0 to 3 {
        switch quad.children->Array.getUnsafe(i) {
        | Some(Leaf({r}) | Internal({r})) if r > quad.r => quad.r = r
        | _ => ()
        }
      }
    }

  let apply = _ => {
    let nodes = nodes.contents
    let radii = radii.contents
    let random = random.contents
    for _ in 1 to iterations {
      let tree = quadtree(nodes, d => d.x +. d.vx, d => d.y +. d.vy)
      tree->visitAfter(prepare)
      for i in 0 to nodes->Array.length - 1 {
        let node = nodes->Array.getUnsafe(i)
        let ri = radii->Array.getUnsafe(node.index)
        let ri2 = ri *. ri
        let xi = node.x +. node.vx
        let yi = node.y +. node.vy
        tree->visit((quad, x0, y0, x1, y1) =>
          switch quad {
          | Leaf({data, r: rj}) =>
            if data.index > node.index {
              let r = ri +. rj
              let x = ref(xi -. data.x -. data.vx)
              let y = ref(yi -. data.y -. data.vy)
              let l = ref(x.contents *. x.contents +. y.contents *. y.contents)
              if l.contents < r *. r {
                if x.contents == 0. {
                  x := jiggle(random)
                  l := l.contents +. x.contents *. x.contents
                }
                if y.contents == 0. {
                  y := jiggle(random)
                  l := l.contents +. y.contents *. y.contents
                }
                let l = Math.sqrt(l.contents)
                let l = (r -. l) /. l *. strength
                let x = x.contents *. l
                let y = y.contents *. l
                let rj = rj *. rj
                let r = rj /. (ri2 +. rj)
                node.vx = node.vx +. x *. r
                node.vy = node.vy +. y *. r
                let r = 1. -. r
                data.vx = data.vx -. x *. r
                data.vy = data.vy -. y *. r
              }
            }
            false
          | Internal({r: rj}) =>
            let r = ri +. rj
            x0 > xi +. r || x1 < xi -. r || y0 > yi +. r || y1 < yi -. r
          }
        )
      }
    }
  }

  {
    apply,
    initialize: (n, r) => {
      nodes := n
      random := r
      radii := Array.make(~length=n->Array.length, 0.)
      n->Array.forEach((node: node) => radii.contents->Array.setUnsafe(node.index, radius))
    },
  }
}

let x = (x, ~strength) => {
  let nodes = ref([])
  let strengths = ref([])
  let xz = ref([])
  {
    apply: alpha => {
      let nodes = nodes.contents
      let strengths = strengths.contents
      let xz = xz.contents
      for i in 0 to nodes->Array.length - 1 {
        let node = nodes->Array.getUnsafe(i)
        node.vx =
          node.vx +. (xz->Array.getUnsafe(i) -. node.x) *. strengths->Array.getUnsafe(i) *. alpha
      }
    },
    initialize: (n, _) => {
      nodes := n
      xz := n->Array.map(_ => x)
      strengths := xz.contents->Array.map(x => Float.isNaN(x) ? 0. : strength)
    },
  }
}

let y = (y, ~strength) => {
  let nodes = ref([])
  let strengths = ref([])
  let yz = ref([])
  {
    apply: alpha => {
      let nodes = nodes.contents
      let strengths = strengths.contents
      let yz = yz.contents
      for i in 0 to nodes->Array.length - 1 {
        let node = nodes->Array.getUnsafe(i)
        node.vy =
          node.vy +. (yz->Array.getUnsafe(i) -. node.y) *. strengths->Array.getUnsafe(i) *. alpha
      }
    },
    initialize: (n, _) => {
      nodes := n
      yz := n->Array.map(_ => y)
      strengths := yz.contents->Array.map(y => Float.isNaN(y) ? 0. : strength)
    },
  }
}

let center = (x, y) => {
  let nodes = ref([])
  let strength = 1.
  {
    apply: _ => {
      let nodes = nodes.contents
      let n = nodes->Array.length->Int.toFloat
      let sx = ref(0.)
      let sy = ref(0.)
      for i in 0 to nodes->Array.length - 1 {
        let node = nodes->Array.getUnsafe(i)
        sx := sx.contents +. node.x
        sy := sy.contents +. node.y
      }
      let sx = (sx.contents /. n -. x) *. strength
      let sy = (sy.contents /. n -. y) *. strength
      for i in 0 to nodes->Array.length - 1 {
        let node = nodes->Array.getUnsafe(i)
        node.x = node.x -. sx
        node.y = node.y -. sy
      }
    },
    initialize: (n, _) => nodes := n,
  }
}
