(* The forces of d3-force 3.0.1: manyBody.js, link.js, collide.js, x.js, y.js and center.js. *)

open Quadtree

(* d3's force function and its [initialize] method. *)
type force = { initialize : node array -> Random.t -> unit; apply : float -> unit }

let square x = x *. x
let no_random () = 0.

(* [strengths[node.index] = strength] for every node. *)
let per_node nodes value =
  let values = Array.make (Array.length nodes) 0. in
  Array.iter (fun node -> values.(node.index) <- value) nodes;
  values

let many_body ?(distance_max = infinity) ~strength ~theta () =
  let nodes = ref [||] and random = ref no_random and strengths = ref [||] in
  let distance_min2 = 1. in
  let distance_max2 = square distance_max in
  let theta2 = square theta in

  let accumulate quad _ _ _ _ =
    match quad with
    | Empty -> ()
    (* For internal nodes, accumulate forces from child quadrants. *)
    | Internal quad ->
        let strength = ref 0. and weight = ref 0. and x = ref 0. and y = ref 0. in
        for i = 0 to 3 do
          match Array.unsafe_get quad.children i with
          | Empty -> ()
          | Leaf { value; x = qx; y = qy; _ } | Internal { value; x = qx; y = qy; _ } ->
              let c = Float.abs value in
              if c <> 0. then begin
                strength := !strength +. value;
                weight := !weight +. c;
                x := !x +. (c *. qx);
                y := !y +. (c *. qy)
              end
        done;
        quad.x <- !x /. !weight;
        quad.y <- !y /. !weight;
        quad.value <- !strength
    (* For leaf nodes, accumulate forces from coincident quadrants. *)
    | Leaf leaf ->
        leaf.x <- leaf.data.body.x;
        leaf.y <- leaf.data.body.y;
        let strengths = !strengths in
        let rec sum strength = function
          | Leaf { data; next; _ } -> sum (strength +. Array.unsafe_get strengths data.index) next
          | Internal _ | Empty -> strength
        in
        leaf.value <- sum 0. quad
  in

  let apply alpha =
    let nodes = !nodes and strengths = !strengths and random = !random in
    let tree = quadtree nodes (fun d -> d.x) (fun d -> d.y) in
    visit_after tree accumulate;
    for i = 0 to Array.length nodes - 1 do
      let node = Array.unsafe_get nodes i in
      let body = node.body in
      visit tree (fun quad x1 _ x2 _ ->
          match quad with
          | Empty -> true
          | Leaf { value; x = qx; y = qy; _ } | Internal { value; x = qx; y = qy; _ } ->
              if value = 0. then true
              else begin
                let x = ref (qx -. body.x) and y = ref (qy -. body.y) in
                let w = x2 -. x1 in
                let l = ref ((!x *. !x) +. (!y *. !y)) in

                (* Apply the Barnes-Hut approximation if possible.
                   Limit forces for very close nodes; randomize direction if coincident. *)
                if w *. w /. theta2 < !l then begin
                  if !l < distance_max2 then begin
                    if !x = 0. then begin
                      x := Random.jiggle random;
                      l := !l +. (!x *. !x)
                    end;
                    if !y = 0. then begin
                      y := Random.jiggle random;
                      l := !l +. (!y *. !y)
                    end;
                    if !l < distance_min2 then l := sqrt (distance_min2 *. !l);
                    body.vx <- body.vx +. (!x *. value *. alpha /. !l);
                    body.vy <- body.vy +. (!y *. value *. alpha /. !l)
                  end;
                  true
                end
                else begin
                  (* Otherwise, process points directly. *)
                  (match quad with
                  | Leaf { data; next; _ } when !l < distance_max2 ->
                      (* Limit forces for very close nodes; randomize direction if coincident. *)
                      if data != node || next != Empty then begin
                        if !x = 0. then begin
                          x := Random.jiggle random;
                          l := !l +. (!x *. !x)
                        end;
                        if !y = 0. then begin
                          y := Random.jiggle random;
                          l := !l +. (!y *. !y)
                        end;
                        if !l < distance_min2 then l := sqrt (distance_min2 *. !l)
                      end;
                      let q = ref quad and linked = ref true in
                      while !linked do
                        match !q with
                        | Leaf { data; next; _ } ->
                            if data != node then begin
                              let w = Array.unsafe_get strengths data.index *. alpha /. !l in
                              body.vx <- body.vx +. (!x *. w);
                              body.vy <- body.vy +. (!y *. w)
                            end;
                            q := next
                        | Internal _ | Empty -> linked := false
                      done
                  | Leaf _ | Internal _ | Empty -> ());
                  false
                end
              end)
    done
  in

  { apply
  ; initialize =
      (fun n r ->
        nodes := n;
        random := r;
        strengths := per_node n strength)
  }

(* A link by node ids, as the caller gives it. *)
type link = { source_id : int; target_id : int }

(* A link whose ends are resolved: d3 replaces the ids in the link by the nodes. *)
type resolved = { link_index : int; source : node; target : node }

module Ids = Hashtbl.Make (struct
  type t = int

  let equal = Int.equal
  let hash id = id land max_int
end)

let link links ~distance ~iterations =
  let random = ref no_random and resolved = ref [||] in
  let strengths = ref [||] and distances = ref [||] and bias = ref [||] in

  let apply alpha =
    let random = !random and links = !resolved in
    let strengths = !strengths and distances = !distances and bias = !bias in
    for _ = 1 to iterations do
      for i = 0 to Array.length links - 1 do
        let { source; target; _ } = Array.unsafe_get links i in
        let source = source.body and target = target.body in
        let x = target.x +. target.vx -. source.x -. source.vx in
        let x = if x = 0. || Float.is_nan x then Random.jiggle random else x in
        let y = target.y +. target.vy -. source.y -. source.vy in
        let y = if y = 0. || Float.is_nan y then Random.jiggle random else y in
        let l = sqrt ((x *. x) +. (y *. y)) in
        let l =
          (l -. Array.unsafe_get distances i) /. l *. alpha *. Array.unsafe_get strengths i
        in
        let x = x *. l and y = y *. l in
        let b = Array.unsafe_get bias i in
        target.vx <- target.vx -. (x *. b);
        target.vy <- target.vy -. (y *. b);
        let b = 1. -. b in
        source.vx <- source.vx +. (x *. b);
        source.vy <- source.vy +. (y *. b)
      done
    done
  in

  let initialize nodes r =
    random := r;
    let node_by_id = Ids.create (Array.length nodes) in
    Array.iter (fun node -> Ids.replace node_by_id node.index node) nodes;
    let find id =
      match Ids.find_opt node_by_id id with
      | Some node -> node
      | None -> failwith ("node not found: " ^ string_of_int id)
    in
    let count = Array.make (Array.length nodes) 0 in
    let increment node = count.(node.index) <- count.(node.index) + 1 in
    let links =
      Array.mapi
        (fun link_index { source_id; target_id } ->
          let source = find source_id in
          let target = find target_id in
          increment source;
          increment target;
          { link_index; source; target })
        links
    in
    resolved := links;
    let count node = count.(node.index) in
    bias :=
      Array.map
        (fun { source; target; _ } ->
          float_of_int (count source) /. float_of_int (count source + count target))
        links;
    strengths :=
      Array.map
        (fun { source; target; _ } -> 1. /. float_of_int (Int.min (count source) (count target)))
        links;
    distances := Array.map (fun _ -> distance) links
  in

  { apply; initialize }

let collide ~radius ~iterations =
  let nodes = ref [||] and random = ref no_random and radii = ref [||] in
  let strength = 1. in

  let prepare quad _ _ _ _ =
    match quad with
    | Empty -> ()
    | Leaf leaf -> leaf.r <- Array.unsafe_get !radii leaf.data.index
    | Internal quad ->
        let largest = ref 0. in
        for i = 0 to 3 do
          match Array.unsafe_get quad.children i with
          | Empty -> ()
          | Leaf { r; _ } | Internal { r; _ } -> if r > !largest then largest := r
        done;
        quad.r <- !largest
  in

  let apply _ =
    let nodes = !nodes and radii = !radii and random = !random in
    for _ = 1 to iterations do
      let tree = quadtree nodes (fun d -> d.x +. d.vx) (fun d -> d.y +. d.vy) in
      visit_after tree prepare;
      for i = 0 to Array.length nodes - 1 do
        let node = Array.unsafe_get nodes i in
        let index = node.index and node = node.body in
        let ri = Array.unsafe_get radii index in
        let ri2 = ri *. ri in
        let xi = node.x +. node.vx and yi = node.y +. node.vy in
        visit tree (fun quad x0 y0 x1 y1 ->
            match quad with
            | Empty -> true
            | Leaf { data; r = rj; _ } ->
                if data.index > index then begin
                  let data = data.body in
                  let r = ri +. rj in
                  let x = ref (xi -. data.x -. data.vx) and y = ref (yi -. data.y -. data.vy) in
                  let l = ref ((!x *. !x) +. (!y *. !y)) in
                  if !l < r *. r then begin
                    if !x = 0. then begin
                      x := Random.jiggle random;
                      l := !l +. (!x *. !x)
                    end;
                    if !y = 0. then begin
                      y := Random.jiggle random;
                      l := !l +. (!y *. !y)
                    end;
                    let l = sqrt !l in
                    let l = (r -. l) /. l *. strength in
                    let x = !x *. l and y = !y *. l in
                    let rj = rj *. rj in
                    let r = rj /. (ri2 +. rj) in
                    node.vx <- node.vx +. (x *. r);
                    node.vy <- node.vy +. (y *. r);
                    let r = 1. -. r in
                    data.vx <- data.vx -. (x *. r);
                    data.vy <- data.vy -. (y *. r)
                  end
                end;
                false
            | Internal { r = rj; _ } ->
                let r = ri +. rj in
                x0 > xi +. r || x1 < xi -. r || y0 > yi +. r || y1 < yi -. r)
      done
    done
  in

  { apply
  ; initialize =
      (fun n r ->
        nodes := n;
        random := r;
        radii := per_node n radius)
  }

let x x ~strength =
  let nodes = ref [||] and strengths = ref [||] and xz = ref [||] in
  { apply =
      (fun alpha ->
        let nodes = !nodes and strengths = !strengths and xz = !xz in
        for i = 0 to Array.length nodes - 1 do
          let node = (Array.unsafe_get nodes i).body in
          node.vx <-
            node.vx
            +. ((Array.unsafe_get xz i -. node.x) *. Array.unsafe_get strengths i *. alpha)
        done)
  ; initialize =
      (fun n _ ->
        nodes := n;
        xz := Array.map (fun _ -> x) n;
        strengths := Array.map (fun x -> if Float.is_nan x then 0. else strength) !xz)
  }

let y y ~strength =
  let nodes = ref [||] and strengths = ref [||] and yz = ref [||] in
  { apply =
      (fun alpha ->
        let nodes = !nodes and strengths = !strengths and yz = !yz in
        for i = 0 to Array.length nodes - 1 do
          let node = (Array.unsafe_get nodes i).body in
          node.vy <-
            node.vy
            +. ((Array.unsafe_get yz i -. node.y) *. Array.unsafe_get strengths i *. alpha)
        done)
  ; initialize =
      (fun n _ ->
        nodes := n;
        yz := Array.map (fun _ -> y) n;
        strengths := Array.map (fun y -> if Float.is_nan y then 0. else strength) !yz)
  }

let center x y =
  let nodes = ref [||] in
  let strength = 1. in
  { apply =
      (fun _ ->
        let nodes = !nodes in
        let n = float_of_int (Array.length nodes) in
        let sx = ref 0. and sy = ref 0. in
        for i = 0 to Array.length nodes - 1 do
          let node = (Array.unsafe_get nodes i).body in
          sx := !sx +. node.x;
          sy := !sy +. node.y
        done;
        let sx = ((!sx /. n) -. x) *. strength and sy = ((!sy /. n) -. y) *. strength in
        for i = 0 to Array.length nodes - 1 do
          let node = (Array.unsafe_get nodes i).body in
          node.x <- node.x -. sx;
          node.y <- node.y -. sy
        done)
  ; initialize = (fun n _ -> nodes := n)
  }
