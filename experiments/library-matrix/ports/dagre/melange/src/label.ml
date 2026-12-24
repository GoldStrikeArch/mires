(* The labels of the layout graph. They are mutable records that the layout graph and the graphs
   derived from it share, as the original's objects are. *)

type point = { mutable x : float; mutable y : float }
type side = Left | Center | Right

type edge = {
  mutable minlen : int;
  weight : int;
  mutable width : float;
  mutable height : float;
  labeloffset : float;
  labelpos : side;
  mutable x : float option;
  mutable y : float option;
  mutable points : point Vec.t option;
  mutable label_rank : int option;
  mutable nesting_edge : bool;
  mutable reversed : bool;
  mutable forward_name : string option;
}

type dummy = Not_dummy | Root | Edge | Edge_label | Border | Edge_proxy | Self_edge

(* [x] and [y] are nan and [rank] is [no_rank] until they are set. [e] belongs to edge proxies and
   self edge dummies; [edge_obj] to the dummies of long edges. No node of a flat graph gets
   [border_top], [min_rank] or [border_type]; the passes still test them. *)
type node = {
  mutable width : float;
  mutable height : float;
  mutable rank : int;
  mutable order : int;
  mutable x : float;
  mutable y : float;
  mutable dummy : dummy;
  mutable labelpos : side option;
  edge_label : edge option;
  edge_obj : Graph.edge option;
  e : Graph.edge option;
  mutable self_edges : self_edge Vec.t option;
  border_top : string option;
  min_rank : int option;
  border_type : side option;
}

and self_edge = { self : Graph.edge; label : edge }

let no_rank = min_int

let node ?edge_label ?edge_obj ?e ?(rank = no_rank) ?(order = 0) width height =
  {
    width;
    height;
    rank;
    order;
    x = nan;
    y = nan;
    dummy = Not_dummy;
    labelpos = None;
    edge_label;
    edge_obj;
    e;
    self_edges = None;
    border_top = None;
    min_rank = None;
    border_type = None;
  }

let edge ?(minlen = 1) ?(width = 0.) ?(height = 0.) ?(labelpos = Right) weight =
  {
    minlen;
    weight;
    width;
    height;
    labeloffset = 10.;
    labelpos;
    x = None;
    y = None;
    points = None;
    label_rank = None;
    nesting_edge = false;
    reversed = false;
    forward_name = None;
  }

type rank_align = Top | Middle | Bottom

type graph = {
  rankdir : string;
  rankalign : rank_align;
  align : string option;
  nodesep : float;
  edgesep : float;
  mutable ranksep : float;
  marginx : float;
  marginy : float;
  mutable dummy_chains : string Vec.t;
  mutable nesting_root : string;
  mutable node_rank_factor : int;
  mutable max_rank : int;
  mutable layout_width : float;
  mutable layout_height : float;
}

type layout_graph = (graph, node, edge) Graph.t
