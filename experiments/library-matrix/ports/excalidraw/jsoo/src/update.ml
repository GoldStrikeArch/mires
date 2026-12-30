(* Some properties of an element: a change to it, or one side of a delta. *)

type t = {
  x : float option;
  y : float option;
  width : float option;
  height : float option;
  angle : float option;
  points : Point.t array option;
  background_color : string option;
  stroke_width : int option;
  roundness : Element.roundness option;
  group_ids : string array option;
  index : string option;
  is_deleted : bool option;
  version : int option;
  version_nonce : int option;
}

let none =
  {
    x = None;
    y = None;
    width = None;
    height = None;
    angle = None;
    points = None;
    background_color = None;
    stroke_width = None;
    roundness = None;
    group_ids = None;
    index = None;
    is_deleted = None;
    version = None;
    version_nonce = None;
  }

(* Like the package, never looks at the first point. *)
let same_points a b =
  let rec same i = i <= 0 || (Point.equal a.(i) b.(i) && same (i - 1)) in
  Array.length a = Array.length b && same (Array.length a - 1)

(* [mutateElement]: changes the element itself, and its version if anything is different. Only
   gestures and the order use it, and they change nothing but geometry and the index. *)
let mutate (element : Element.t) update =
  let width, height =
    match update.points with
    | None -> (update.width, update.height)
    | Some points ->
        let width, height = Element.size_of_points points in
        ( Some (Option.value update.width ~default:width),
          Some (Option.value update.height ~default:height) )
  in
  let changed = ref false in
  let set value current assign =
    match value with
    | Some value when not (Float.equal value current) ->
        assign value;
        changed := true
    | _ -> ()
  in
  set update.x element.x (fun x -> element.x <- x);
  set update.y element.y (fun y -> element.y <- y);
  set width element.width (fun width -> element.width <- width);
  set height element.height (fun height -> element.height <- height);
  set update.angle element.angle (fun angle -> element.angle <- angle);
  (match update.points with
  | Some points when not (same_points element.points points) ->
      element.points <- points;
      changed := true
  | _ -> ());
  if Option.is_some update.index && not (Option.equal String.equal update.index element.index) then begin
    element.index <- update.index;
    changed := true
  end;
  if !changed then begin
    element.version <- element.version + 1;
    element.version_nonce <- Seeded.integer ()
  end

(* Arrays and a roundness count as a change even when they are equal, as objects do in the package. *)
let changes update (element : Element.t) =
  let differs equal value current =
    match value with Some value -> not (equal value current) | None -> false
  in
  differs Float.equal update.x element.x
  || differs Float.equal update.y element.y
  || differs Float.equal update.width element.width
  || differs Float.equal update.height element.height
  || differs Float.equal update.angle element.angle
  || Option.is_some update.points
  || differs String.equal update.background_color element.background_color
  || differs Int.equal update.stroke_width element.stroke_width
  || (match update.roundness with
     | Some roundness -> roundness <> Sharp || element.roundness <> Sharp
     | None -> false)
  || Option.is_some update.group_ids
  || (Option.is_some update.index && not (Option.equal String.equal update.index element.index))
  || differs Bool.equal update.is_deleted element.is_deleted
  || differs Int.equal update.version element.version
  || differs Int.equal update.version_nonce element.version_nonce

(* [newElementWith]: a new version of the element, or the element itself without a change. *)
let apply update (element : Element.t) =
  if not (changes update element) then element
  else
    {
      element with
      x = Option.value update.x ~default:element.x;
      y = Option.value update.y ~default:element.y;
      width = Option.value update.width ~default:element.width;
      height = Option.value update.height ~default:element.height;
      angle = Option.value update.angle ~default:element.angle;
      points = Option.value update.points ~default:element.points;
      background_color = Option.value update.background_color ~default:element.background_color;
      stroke_width = Option.value update.stroke_width ~default:element.stroke_width;
      roundness = Option.value update.roundness ~default:element.roundness;
      group_ids = Option.value update.group_ids ~default:element.group_ids;
      index = (match update.index with None -> element.index | index -> index);
      is_deleted = Option.value update.is_deleted ~default:element.is_deleted;
      version = Option.value update.version ~default:(element.version + 1);
      version_nonce =
        (match update.version_nonce with Some nonce -> nonce | None -> Seeded.integer ());
    }
