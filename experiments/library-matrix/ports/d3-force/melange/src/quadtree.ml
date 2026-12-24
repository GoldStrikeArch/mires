(* The parts of d3-quadtree 3.0.1 that d3-force uses: quadtree.js, add.js ([add_all], [add]),
   cover.js, quad.js, visit.js and visitAfter.js. *)

(* A simulation node. The simulation sets [index], [vx] and [vy] when it takes the node. *)
type node =
  { mutable index : int
  ; mutable x : float
  ; mutable y : float
  ; mutable vx : float
  ; mutable vy : float
  }

(* A node of the tree. d3 makes a leaf an object and an internal node an array of four,
   and the forces annotate both: many-body writes [x], [y] and [value], collide writes [r]. *)
type quad =
  | Leaf of
      { mutable x : float
      ; mutable y : float
      ; mutable value : float
      ; mutable r : float
      ; data : node
      ; next : quad option
      }
  | Internal of
      { mutable x : float
      ; mutable y : float
      ; mutable value : float
      ; mutable r : float
      ; children : quad option array
      }

type t =
  { get_x : (node -> float[@u])
  ; get_y : (node -> float[@u])
  ; mutable x0 : float
  ; mutable y0 : float
  ; mutable x1 : float
  ; mutable y1 : float
  ; mutable root : quad option
  }

(* quad.js: a tree node and its bounds, on the stack of a traversal. *)
type frame = { node : quad; x0 : float; y0 : float; x1 : float; y1 : float }

let leaf data next = Leaf { x = 0.; y = 0.; value = 0.; r = 0.; data; next }
let internal children = Internal { x = 0.; y = 0.; value = 0.; r = 0.; children }
let empty () = [| None; None; None; None |]

(* [bottom << 1 | right] *)
let quadrant right bottom = (if bottom then 2 else 0) + if right then 1 else 0

let cover (tree : t) x y =
  if not (Js.Float.isNaN x || Js.Float.isNaN y) then begin
    let x0 = ref tree.x0 and y0 = ref tree.y0 and x1 = ref tree.x1 and y1 = ref tree.y1 in
    if Js.Float.isNaN !x0 then begin
      (* Integer extents, so that doubling them later is exact. *)
      x0 := Js.Math.floor_float x;
      x1 := !x0 +. 1.;
      y0 := Js.Math.floor_float y;
      y1 := !y0 +. 1.
    end
    else begin
      let extent = !x1 -. !x0 in
      let z = ref (if extent = 0. then 1. else extent) in
      let node = ref tree.root in
      while !x0 > x || x >= !x1 || !y0 > y || y >= !y1 do
        let i = quadrant (x < !x0) (y < !y0) in
        let children = empty () in
        Array.unsafe_set children i !node;
        node := Some (internal children);
        z := !z *. 2.;
        match i with
        | 0 ->
            x1 := !x0 +. !z;
            y1 := !y0 +. !z
        | 1 ->
            x0 := !x1 -. !z;
            y1 := !y0 +. !z
        | 2 ->
            x1 := !x0 +. !z;
            y0 := !y1 -. !z
        | _ ->
            x0 := !x1 -. !z;
            y0 := !y1 -. !z
      done;
      match tree.root with
      | Some (Internal _) -> tree.root <- !node
      | Some (Leaf _) | None -> ()
    end;
    tree.x0 <- !x0;
    tree.y0 <- !y0;
    tree.x1 <- !x1;
    tree.y1 <- !y1
  end

(* [parent ? parent[i] = quad : tree._root = quad]; no parent is the empty array. *)
let place (tree : t) parent i quad =
  if Array.length parent = 0 then tree.root <- Some quad
  else Array.unsafe_set parent i (Some quad)

let add (tree : t) x y d =
  if not (Js.Float.isNaN x || Js.Float.isNaN y) then begin
    let x0 = ref tree.x0 and y0 = ref tree.y0 and x1 = ref tree.x1 and y1 = ref tree.y1 in
    let node = ref tree.root and parent = ref [||] and i = ref 0 in

    (* Find the existing leaf for the new point, or its empty place. *)
    let searching = ref true in
    while !searching do
      match !node with
      | Some (Internal { children; _ }) ->
          let xm = (!x0 +. !x1) /. 2. and ym = (!y0 +. !y1) /. 2. in
          let right = x >= xm and bottom = y >= ym in
          if right then x0 := xm else x1 := xm;
          if bottom then y0 := ym else y1 := ym;
          i := quadrant right bottom;
          parent := children;
          node := Array.unsafe_get children !i
      | Some (Leaf _) | None -> searching := false
    done;

    match !node with
    | Some (Internal _) -> ()
    | None -> place tree !parent !i (leaf d None)
    | Some (Leaf { data; _ }) as old ->
        let xp = (tree.get_x data [@u]) and yp = (tree.get_y data [@u]) in
        if x = xp && y = yp then
          (* Exactly coincident with the existing point: chain the leaves. *)
          place tree !parent !i (leaf d old)
        else begin
          (* Otherwise, split the leaf until the old and new point are separated. *)
          let splitting = ref true in
          while !splitting do
            let children = empty () in
            place tree !parent !i (internal children);
            parent := children;
            let xm = (!x0 +. !x1) /. 2. and ym = (!y0 +. !y1) /. 2. in
            let right = x >= xm and bottom = y >= ym in
            if right then x0 := xm else x1 := xm;
            if bottom then y0 := ym else y1 := ym;
            i := quadrant right bottom;
            let j = quadrant (xp >= xm) (yp >= ym) in
            if !i <> j then begin
              Array.unsafe_set children j old;
              Array.unsafe_set children !i (Some (leaf d None));
              splitting := false
            end
          done
        end
  end

let add_all (tree : t) data =
  let n = Array.length data in
  let xz = Array.make n 0. and yz = Array.make n 0. in
  let x0 = ref infinity and y0 = ref infinity in
  let x1 = ref neg_infinity and y1 = ref neg_infinity in

  (* Compute the points and their extent. *)
  for i = 0 to n - 1 do
    let d = Array.unsafe_get data i in
    let x = (tree.get_x d [@u]) and y = (tree.get_y d [@u]) in
    if Js.Float.isNaN x || Js.Float.isNaN y then Array.unsafe_set xz i nan
    else begin
      Array.unsafe_set xz i x;
      Array.unsafe_set yz i y;
      if x < !x0 then x0 := x;
      if x > !x1 then x1 := x;
      if y < !y0 then y0 := y;
      if y > !y1 then y1 := y
    end
  done;

  (* Expand the tree to cover the new points, then add them. *)
  if not (!x0 > !x1 || !y0 > !y1) then begin
    cover tree !x0 !y0;
    cover tree !x1 !y1;
    for i = 0 to n - 1 do
      add tree (Array.unsafe_get xz i) (Array.unsafe_get yz i) (Array.unsafe_get data i)
    done
  end

let quadtree nodes get_x get_y =
  let tree = { get_x; get_y; x0 = nan; y0 = nan; x1 = nan; y1 = nan; root = None } in
  add_all tree nodes;
  tree

let push quads node x0 y0 x1 y1 =
  match node with
  | None -> ()
  | Some node -> ignore (Js.Array.push quads ~value:{ node; x0; y0; x1; y1 })

(* Pre-order on an explicit stack; [callback] returns true to skip the children. *)
let visit (tree : t) callback =
  let quads = [||] in
  push quads tree.root tree.x0 tree.y0 tree.x1 tree.y1;
  let visiting = ref true in
  while !visiting do
    match Js.Array.pop quads with
    | None -> visiting := false
    | Some { node; x0; y0; x1; y1 } -> (
        if not (callback node x0 y0 x1 y1 [@u]) then
          match node with
          | Internal { children; _ } ->
              let xm = (x0 +. x1) /. 2. and ym = (y0 +. y1) /. 2. in
              push quads (Array.unsafe_get children 3) xm ym x1 y1;
              push quads (Array.unsafe_get children 2) x0 ym xm y1;
              push quads (Array.unsafe_get children 1) xm y0 x1 ym;
              push quads (Array.unsafe_get children 0) x0 y0 xm ym
          | Leaf _ -> ())
  done

(* Post-order: the reverse of the order in which a stack walk meets the nodes. *)
let visit_after (tree : t) callback =
  let quads = [||] and next = [||] in
  push quads tree.root tree.x0 tree.y0 tree.x1 tree.y1;
  let visiting = ref true in
  while !visiting do
    match Js.Array.pop quads with
    | None -> visiting := false
    | Some ({ node; x0; y0; x1; y1 } as q) ->
        (match node with
        | Internal { children; _ } ->
            let xm = (x0 +. x1) /. 2. and ym = (y0 +. y1) /. 2. in
            push quads (Array.unsafe_get children 0) x0 y0 xm ym;
            push quads (Array.unsafe_get children 1) xm y0 x1 ym;
            push quads (Array.unsafe_get children 2) x0 ym xm y1;
            push quads (Array.unsafe_get children 3) xm ym x1 y1
        | Leaf _ -> ());
        ignore (Js.Array.push next ~value:q)
  done;
  visiting := true;
  while !visiting do
    match Js.Array.pop next with
    | None -> visiting := false
    | Some { node; x0; y0; x1; y1 } -> callback node x0 y0 x1 y1 [@u]
  done
