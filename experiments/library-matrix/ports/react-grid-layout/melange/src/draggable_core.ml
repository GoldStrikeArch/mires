(* react-draggable's DraggableCore for the mouse. The class component's instance is a record that
   lives as long as the component and sees the props of the latest render. *)
type data = { node : Page.element; delta_x : float; delta_y : float }
type handler = Page.event -> data -> unit

type props = {
  disabled : bool;
  on_start : handler;
  on_drag : handler;
  on_stop : handler;
  cancel : string option;
  scale : float;
  node_ref : Page.node_ref;
  child : React.element;  (** The handlers of an enclosing [Draggable_core] are not passed on. *)
}

type instance = {
  mutable props : props;
  mutable last : (float * float) option;
  mutable dragging : bool;
  mutable mounted : bool;
  mutable on_mouse_down : Page.listener;
  mutable on_mouse_move : Page.listener;
  mutable on_mouse_up : Page.listener;
}

let rec matches_up_to element selector base =
  Page.matches element selector
  || element != base
     && match Page.parent_element element with Some parent -> matches_up_to parent selector base | None -> false

let point_of event node scale =
  let parent = Option.value (Page.offset_parent node) ~default:(Page.body ()) in
  let left, top =
    if parent == Page.body () then (0., 0.)
    else
      let { left; top; _ } : Page.dom_rect = Page.rect_of parent in
      (left, top)
  in
  ( (Page.client_x event +. Page.scroll_left parent -. left) /. scale,
    (Page.client_y event +. Page.scroll_top parent -. top) /. scale )

let node_of self = Option.get (Page.node_of self.props.node_ref)

let emit self (handler : handler) event node (x, y) =
  let delta_x, delta_y = match self.last with Some (last_x, last_y) -> (x -. last_x, y -. last_y) | None -> (0., 0.) in
  handler event { node; delta_x; delta_y }

let unbind self =
  Page.unlisten Page.document "mousemove" self.on_mouse_move;
  Page.unlisten Page.document "mouseup" self.on_mouse_up

let mouse_down self event =
  if Page.button event = 0 && not (Page.ctrl_key event) then begin
    let node = node_of self in
    let is_cancelled =
      match self.props.cancel with
      | Some selector -> matches_up_to (Page.target event) selector node
      | None -> false
    in
    if not (self.props.disabled || is_cancelled) then begin
      let point = point_of event node self.props.scale in
      emit self self.props.on_start event node point;
      if self.mounted then begin
        self.dragging <- true;
        self.last <- Some point;
        Page.listen Page.document "mousemove" self.on_mouse_move;
        Page.listen Page.document "mouseup" self.on_mouse_up
      end
    end
  end

let mouse_up self event =
  if self.dragging then begin
    let node = node_of self in
    emit self self.props.on_stop event node (point_of event node self.props.scale);
    if self.mounted then begin
      unbind self;
      self.dragging <- false;
      self.last <- None
    end
  end

let mouse_move self event =
  let node = node_of self in
  let point = point_of event node self.props.scale in
  emit self self.props.on_drag event node point;
  if self.mounted then self.last <- Some point else mouse_up self event

let create props =
  let idle = Page.listener ignore in
  let self =
    { props; last = None; dragging = false; mounted = false; on_mouse_down = idle; on_mouse_move = idle; on_mouse_up = idle }
  in
  self.on_mouse_down <- Page.listener (fun event -> mouse_down self event);
  self.on_mouse_move <- Page.listener (fun event -> mouse_move self event);
  self.on_mouse_up <- Page.listener (fun event -> mouse_up self event);
  self

let component =
  React.component (fun props ->
      let self, _ = React.use_state (fun () -> create props) in
      self.props <- props;
      React.use_layout_effect
        (fun () ->
          self.mounted <- true;
          Some
            (fun () ->
              self.mounted <- false;
              unbind self))
        [||];
      Elements.with_mouse (React.Children.only props.child) ~on_mouse_down:self.on_mouse_down
        ~on_mouse_up:self.on_mouse_up)
