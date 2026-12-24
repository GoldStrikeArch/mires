(* rbush 4.0.1. *)

open Quickselect

(* A box with a payload. An item is a box with its id, a node a box with its content and a search
   window a box with nothing, so the box functions take any of them without a conversion, as the
   original's do. *)
type 'a rect = {
  mutable min_x : float;
  mutable min_y : float;
  mutable max_x : float;
  mutable max_y : float;
  data : 'a;
}

type item = int rect

(* A leaf's height is always 1. *)
type node = content rect
and content = Leaf of item Vec.t | Branch of { height : int; children : node Vec.t }

type t = { max_entries : int; min_entries : int; mutable root : node }

let min_float (a : float) b = if a < b then a else b
let max_float (a : float) b = if a > b then a else b

let empty data = { min_x = infinity; min_y = infinity; max_x = neg_infinity; max_y = neg_infinity; data }

let extend a b =
  a.min_x <- min_float a.min_x b.min_x;
  a.min_y <- min_float a.min_y b.min_y;
  a.max_x <- max_float a.max_x b.max_x;
  a.max_y <- max_float a.max_y b.max_y

let compare_min_x a b = a.min_x -. b.min_x
let compare_min_y a b = a.min_y -. b.min_y
let bbox_area a = (a.max_x -. a.min_x) *. (a.max_y -. a.min_y)
let bbox_margin a = a.max_x -. a.min_x +. (a.max_y -. a.min_y)

let enlarged_area a b =
  (max_float b.max_x a.max_x -. min_float b.min_x a.min_x) *. (max_float b.max_y a.max_y -. min_float b.min_y a.min_y)

let intersection_area a b =
  let min_x = max_float a.min_x b.min_x and min_y = max_float a.min_y b.min_y in
  let max_x = min_float a.max_x b.max_x and max_y = min_float a.max_y b.max_y in
  max_float 0. (max_x -. min_x) *. max_float 0. (max_y -. min_y)

let contains a b = a.min_x <= b.min_x && a.min_y <= b.min_y && b.max_x <= a.max_x && b.max_y <= a.max_y
let intersects a b = b.min_x <= a.max_x && b.min_y <= a.max_y && b.max_x >= a.min_x && b.max_y >= a.min_y

let height node = match node.data with Leaf _ -> 1 | Branch { height; _ } -> height

let child_count node =
  match node.data with Leaf items -> Vec.length items | Branch { children; _ } -> Vec.length children

(* The children of an inner node. *)
let children node = match node.data with Branch { children; _ } -> children | Leaf _ -> invalid_arg "children"

let extend_all dest boxes k p =
  for i = k to p - 1 do
    extend dest (Vec.get boxes i)
  done

(* Extends [dest] with the boxes of the node's children from k to p-1. *)
let extend_range dest node k p =
  match node.data with
  | Leaf items -> extend_all dest items k p
  | Branch { children; _ } -> extend_all dest children k p

(* Min bounding rectangle of node children from k to p-1. *)
let dist_bbox node k p =
  let dest = empty () in
  extend_range dest node k p;
  dest

(* Calculates the node's bbox from bboxes of its children. *)
let calc_bbox node =
  node.min_x <- infinity;
  node.min_y <- infinity;
  node.max_x <- neg_infinity;
  node.max_y <- neg_infinity;
  extend_range node node 0 (child_count node)

let make max_entries =
  (* max entries in a node is 9 by default; min node fill is 40% for best performance *)
  let max_entries = max_int 4 max_entries in
  {
    max_entries;
    min_entries = max_int 2 (ceil_int (float_of_int max_entries *. 0.4));
    root = empty (Leaf (Vec.create ()));
  }

let clear tree = tree.root <- empty (Leaf (Vec.create ()))

(* The stacks below hold the nodes still to search; a traversal ends when its stack is empty. *)

let collect node result =
  let nodes_to_search = Vec.create () in
  Vec.push nodes_to_search node;
  while not (Vec.is_empty nodes_to_search) do
    match (Vec.pop nodes_to_search).data with
    | Leaf items -> Vec.append result items
    | Branch { children; _ } -> Vec.append nodes_to_search children
  done

let all tree =
  let result = Vec.create () in
  collect tree.root result;
  result

let search tree bbox =
  let result = Vec.create () in
  if intersects bbox tree.root then begin
    let nodes_to_search = Vec.create () in
    Vec.push nodes_to_search tree.root;
    while not (Vec.is_empty nodes_to_search) do
      match (Vec.pop nodes_to_search).data with
      | Leaf items ->
        for i = 0 to Vec.length items - 1 do
          let child = Vec.get items i in
          if intersects bbox child then Vec.push result child
        done
      | Branch { children; _ } ->
        for i = 0 to Vec.length children - 1 do
          let child = Vec.get children i in
          if intersects bbox child then
            if contains bbox child then collect child result else Vec.push nodes_to_search child
        done
    done
  end;
  result

let collides tree bbox =
  let found = ref false in
  if intersects bbox tree.root then begin
    let nodes_to_search = Vec.create () in
    Vec.push nodes_to_search tree.root;
    while (not !found) && not (Vec.is_empty nodes_to_search) do
      let i = ref 0 in
      match (Vec.pop nodes_to_search).data with
      | Leaf items ->
        while (not !found) && !i < Vec.length items do
          found := intersects bbox (Vec.get items !i);
          incr i
        done
      | Branch { children; _ } ->
        while (not !found) && !i < Vec.length children do
          let child = Vec.get children !i in
          if intersects bbox child then if contains bbox child then found := true else Vec.push nodes_to_search child;
          incr i
        done
    done
  end;
  !found

let rec build tree items left right height =
  let n = right - left + 1 and m = tree.max_entries in
  if n <= m then begin
    (* reached leaf level; return leaf *)
    let node = empty (Leaf (Vec.sub items left n)) in
    calc_bbox node;
    node
  end
  else begin
    let count = float_of_int n and base = float_of_int m in
    (* target height of the bulk-loaded tree *)
    let is_root = height = 0 in
    let height = if is_root then ceil_int (log count /. log base) else height in
    (* target number of root entries to maximize storage utilization *)
    let m = if is_root then ceil (count /. (base ** float_of_int (height - 1))) else base in

    let children = Vec.create () in
    let node = empty (Branch { height; children }) in

    (* split the items into M mostly square tiles *)
    let n2 = ceil_int (count /. m) in
    let n1 = n2 * ceil_int (sqrt m) in

    multi_select items left right n1 compare_min_x;

    let i = ref left in
    while !i <= right do
      let right2 = min_int (!i + n1 - 1) right in

      multi_select items !i right2 n2 compare_min_y;

      let j = ref !i in
      while !j <= right2 do
        let right3 = min_int (!j + n2 - 1) right2 in

        (* pack each entry recursively *)
        Vec.push children (build tree items !j right3 (height - 1));
        j := !j + n2
      done;
      i := !i + n1
    done;

    calc_bbox node;
    node
  end

(* Descends to [level] (or a leaf), saving all nodes along the way in [path]. *)
let choose_subtree bbox node level path =
  let node = ref node and descending = ref true in
  while !descending do
    Vec.push path !node;
    match !node.data with
    | Branch { children; _ } when Vec.length path - 1 <> level ->
      let min_area = ref infinity and min_enlargement = ref infinity in
      let target = ref (Vec.get children 0) in

      for i = 0 to Vec.length children - 1 do
        let child = Vec.get children i in
        let area = bbox_area child in
        let enlargement = enlarged_area bbox child -. area in

        (* choose entry with the least area enlargement *)
        if enlargement < !min_enlargement then begin
          min_enlargement := enlargement;
          min_area := min_float area !min_area;
          target := child
        end
        else if enlargement = !min_enlargement && area < !min_area then begin
          (* otherwise choose one with the smallest area *)
          min_area := area;
          target := child
        end
      done;
      node := !target
    | _ -> descending := false
  done;
  !node

(* Total margin of all possible split distributions where each node is at least m full. *)
let all_dist_margin node children m count compare =
  Vec.sort children compare;

  let left_bbox = dist_bbox node 0 m and right_bbox = dist_bbox node (count - m) count in
  let margin = ref (bbox_margin left_bbox +. bbox_margin right_bbox) in

  for i = m to count - m - 1 do
    extend left_bbox (Vec.get children i);
    margin := !margin +. bbox_margin left_bbox
  done;

  for i = count - m - 1 downto m do
    extend right_bbox (Vec.get children i);
    margin := !margin +. bbox_margin right_bbox
  done;

  !margin

(* Sorts node children by the best axis for split. *)
let choose_split_axis node m count =
  let sort_best children =
    let x_margin = all_dist_margin node children m count compare_min_x in
    let y_margin = all_dist_margin node children m count compare_min_y in

    (* if total distributions margin value is minimal for x, sort by minX, otherwise it's already
       sorted by minY *)
    if x_margin < y_margin then Vec.sort children compare_min_x
  in
  match node.data with Leaf items -> sort_best items | Branch { children; _ } -> sort_best children

let choose_split_index node m count =
  let index = ref 0 and min_overlap = ref infinity and min_area = ref infinity in

  for i = m to count - m do
    let bbox1 = dist_bbox node 0 i and bbox2 = dist_bbox node i count in

    let overlap = intersection_area bbox1 bbox2 in
    let area = bbox_area bbox1 +. bbox_area bbox2 in

    (* choose distribution with minimum overlap *)
    if overlap < !min_overlap then begin
      min_overlap := overlap;
      index := i;
      min_area := min_float area !min_area
    end
    else if overlap = !min_overlap && area < !min_area then begin
      (* otherwise choose distribution with minimum area *)
      min_area := area;
      index := i
    end
  done;

  if !index <> 0 then !index else count - m

let split_root tree node new_node =
  let children = Vec.create () in
  Vec.push children node;
  Vec.push children new_node;
  tree.root <- empty (Branch { height = height node + 1; children });
  calc_bbox tree.root

(* Splits an overflowed node into two. *)
let split tree insert_path level =
  let node = Vec.get insert_path level in
  let count = child_count node and m = tree.min_entries in

  choose_split_axis node m count;

  let split_index = choose_split_index node m count in

  let new_node =
    empty
      (match node.data with
      | Leaf items -> Leaf (Vec.split_off items split_index)
      | Branch { height; children } -> Branch { height; children = Vec.split_off children split_index })
  in

  calc_bbox node;
  calc_bbox new_node;

  if level > 0 then Vec.push (children (Vec.get insert_path (level - 1))) new_node else split_root tree node new_node

(* Splits on node overflow, propagating upwards, then adjusts bboxes along the insertion path. *)
let settle tree bbox insert_path level =
  let level = ref level in
  while !level >= 0 && child_count (Vec.get insert_path !level) > tree.max_entries do
    split tree insert_path !level;
    decr level
  done;

  for i = !level downto 0 do
    extend (Vec.get insert_path i) bbox
  done

let insert tree (item : item) =
  let level = height tree.root - 1 and insert_path = Vec.create () in

  (* find the best node for accommodating the item, saving all nodes along the path too *)
  let node = choose_subtree item tree.root level insert_path in

  (* put the item into the node *)
  (match node.data with Leaf items -> Vec.push items item | Branch _ -> invalid_arg "insert");
  extend node item;

  settle tree item insert_path level

let insert_node tree (node : node) level =
  let insert_path = Vec.create () in
  let target = choose_subtree node tree.root level insert_path in
  Vec.push (children target) node;
  extend target node;
  settle tree node insert_path level

let load tree data =
  let count = Vec.length data in
  if count < tree.min_entries then
    for i = 0 to count - 1 do
      insert tree (Vec.get data i)
    done
  else begin
    (* recursively build the tree with the given data from scratch using OMT algorithm *)
    let node = build tree (Vec.copy data) 0 (count - 1) 0 in
    let root = tree.root in

    if child_count root = 0 then (* save as is if tree is empty *)
      tree.root <- node
    else if height root = height node then (* split root if trees have the same height *)
      split_root tree root node
    else if height root < height node then begin
      (* swap trees if inserted one is bigger *)
      tree.root <- node;
      insert_node tree root (height node - height root - 1)
    end
    else (* insert the small tree into the large tree at appropriate level *)
      insert_node tree node (height root - height node - 1)
  end

(* Goes through the path, removing empty nodes and updating bboxes. *)
let condense tree path =
  for i = Vec.length path - 1 downto 0 do
    let node = Vec.get path i in
    if child_count node = 0 then
      if i > 0 then begin
        let siblings = children (Vec.get path (i - 1)) in
        Vec.remove siblings (Vec.index_of siblings node)
      end
      else clear tree
    else calc_bbox node
  done

(* Removes an item, found by identity. *)
let remove tree (item : item) =
  let path = Vec.create () and indexes = Vec.create () in
  let node = ref tree.root and i = ref 0 and going_up = ref false and searching = ref true in

  (* depth-first iterative tree traversal; the last node of the path is the current one's parent *)
  while !searching do
    let current = !node in
    let going_down =
      match current.data with
      | Leaf items ->
        (* check current node *)
        let index = Vec.index_of items item in
        if index <> -1 then begin
          (* item found, remove the item and condense tree upwards *)
          Vec.remove items index;
          Vec.push path current;
          condense tree path;
          searching := false
        end;
        false
      | Branch { children; _ } ->
        (not !going_up) && contains current item
        && begin
             Vec.push path current;
             Vec.push indexes !i;
             i := 0;
             node := Vec.get children 0;
             true
           end
    in
    if !searching && not going_down then
      if Vec.is_empty path then searching := false (* nothing found *)
      else begin
        let siblings = children (Vec.last path) in
        incr i;
        if !i < Vec.length siblings then begin
          (* go right *)
          node := Vec.get siblings !i;
          going_up := false
        end
        else begin
          (* go up *)
          node := Vec.pop path;
          i := Vec.pop indexes;
          going_up := true
        end
      end
  done
