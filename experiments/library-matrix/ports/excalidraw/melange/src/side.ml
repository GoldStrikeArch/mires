(* One side of a delta: some properties of an element, and how they compare with other ones. The
   package loops over the keys of an object. *)

let array_equal equal a b = Array.length a = Array.length b && Array.for_all2 equal a b
let points_equal = array_equal Point.equal
let strings_equal = array_equal String.equal

(* All properties of an element. *)
let everything (element : Element.t) : Update.t =
  {
    x = Some element.x;
    y = Some element.y;
    width = Some element.width;
    height = Some element.height;
    angle = Some element.angle;
    points = Some element.points;
    background_color = Some element.background_color;
    stroke_width = Some element.stroke_width;
    roundness = Some element.roundness;
    group_ids = Some element.group_ids;
    index = element.index;
    is_deleted = Some element.is_deleted;
    version = Some element.version;
    version_nonce = Some element.version_nonce;
  }

(* The properties of [element] that are different in [other]. *)
let differences (element : Element.t) (other : Element.t) : Update.t =
  let unless_same equal value other = if equal value other then None else Some value in
  {
    x = unless_same Float.equal element.x other.x;
    y = unless_same Float.equal element.y other.y;
    width = unless_same Float.equal element.width other.width;
    height = unless_same Float.equal element.height other.height;
    angle = unless_same Float.equal element.angle other.angle;
    points = unless_same points_equal element.points other.points;
    background_color = unless_same String.equal element.background_color other.background_color;
    stroke_width = unless_same Int.equal element.stroke_width other.stroke_width;
    roundness = unless_same ( = ) element.roundness other.roundness;
    group_ids = unless_same strings_equal element.group_ids other.group_ids;
    index = (if Option.equal String.equal element.index other.index then None else element.index);
    is_deleted = unless_same Bool.equal element.is_deleted other.is_deleted;
    version = unless_same Int.equal element.version other.version;
    version_nonce = unless_same Int.equal element.version_nonce other.version_nonce;
  }

(* The same properties as [side] has, with the values of [element]. *)
let refresh (side : Update.t) (element : Element.t) : Update.t =
  let current property value = if Option.is_some property then Some value else None in
  {
    x = current side.x element.x;
    y = current side.y element.y;
    width = current side.width element.width;
    height = current side.height element.height;
    angle = current side.angle element.angle;
    points = current side.points element.points;
    background_color = current side.background_color element.background_color;
    stroke_width = current side.stroke_width element.stroke_width;
    roundness = current side.roundness element.roundness;
    group_ids = current side.group_ids element.group_ids;
    index = (if Option.is_some side.index then element.index else None);
    is_deleted = current side.is_deleted element.is_deleted;
    version = current side.version element.version;
    version_nonce = current side.version_nonce element.version_nonce;
  }

(* Does any property that both sides have differ? *)
let is_inner_different (a : Update.t) (b : Update.t) =
  let differs equal a b = match (a, b) with Some a, Some b -> not (equal a b) | _ -> false in
  differs Float.equal a.x b.x
  || differs Float.equal a.y b.y
  || differs Float.equal a.width b.width
  || differs Float.equal a.height b.height
  || differs Float.equal a.angle b.angle
  || differs points_equal a.points b.points
  || differs String.equal a.background_color b.background_color
  || differs Int.equal a.stroke_width b.stroke_width
  || differs ( = ) a.roundness b.roundness
  || differs strings_equal a.group_ids b.group_ids
  || differs String.equal a.index b.index
  || differs Bool.equal a.is_deleted b.is_deleted
  || differs Int.equal a.version b.version
  || differs Int.equal a.version_nonce b.version_nonce
