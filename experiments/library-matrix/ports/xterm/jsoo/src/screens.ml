(* The size of the terminal, its two screens, and scrolling: [BufferService] and [BufferSet] of the original. *)

type active = Normal | Alternate

type t = {
  options : Screen.options;
  links : Links.t;
  mutable cols : int;
  mutable rows : int;
  mutable normal : Screen.t;  (** With scrollback. *)
  mutable alternate : Screen.t;  (** Without scrollback. *)
  mutable active : active;
  mutable blank_line : Buffer_line.t option;
      (** Copied for every scrolled line while the erase colour stays the same. *)
}

let create_normal options links ~cols ~rows =
  let screen = Screen.create ~has_scrollback:true options links ~cols ~rows in
  Screen.fill_viewport_rows screen (Attributes.create ());
  screen

let create_alternate = Screen.create ~has_scrollback:false

let create options links ~cols ~rows =
  {
    options;
    links;
    cols;
    rows;
    normal = create_normal options links ~cols ~rows;
    alternate = create_alternate options links ~cols ~rows;
    active = Normal;
    blank_line = None;
  }

let reset ({ options; links; cols; rows; _ } as screens) =
  screens.normal <- create_normal options links ~cols ~rows;
  screens.alternate <- create_alternate options links ~cols ~rows;
  screens.active <- Normal

let current screens = match screens.active with Normal -> screens.normal | Alternate -> screens.alternate

(** Returns whether the screen changed. *)
let activate_normal ({ normal; alternate; active; _ } as screens) =
  match active with
  | Normal -> false
  | Alternate ->
      normal.x <- alternate.x;
      normal.y <- alternate.y;
      Links.Markers.clear alternate.markers;
      Screen.clear alternate;
      screens.active <- Normal;
      true

let activate_alternate ({ normal; alternate; active; _ } as screens) fill =
  match active with
  | Alternate -> false
  | Normal ->
      Screen.fill_viewport_rows alternate fill;
      alternate.x <- normal.x;
      alternate.y <- normal.y;
      screens.active <- Alternate;
      true

let resize ({ normal; alternate; _ } as screens) cols rows =
  screens.cols <- cols;
  screens.rows <- rows;
  Screen.resize normal cols rows;
  Screen.resize alternate cols rows;
  Screen.extend_tab_stops normal cols;
  Screen.extend_tab_stops alternate cols

let blank_line screens (erase : Attributes.t) =
  match screens.blank_line with
  | Some line
    when line.length = screens.cols && Buffer_line.fg line 0 = erase.fg && Buffer_line.bg line 0 = erase.bg ->
      line
  | _ ->
      let line = Screen.blank_line (current screens) erase in
      screens.blank_line <- Some line;
      line

(** Scrolls the scroll region up by one line. The top line goes to the scrollback if the region starts at the top of the
    screen. *)
let scroll screens erase ~is_wrapped =
  let ({ lines; ybase; scroll_top; scroll_bottom; _ } as screen : Screen.t) = current screens in
  let blank = blank_line screens erase in
  blank.is_wrapped <- is_wrapped;

  let bottom = ybase + scroll_bottom in
  if scroll_top = 0 then begin
    let will_trim = Circular_list.is_full lines in
    if bottom <> lines.length - 1 then Circular_list.insert lines (bottom + 1) (Buffer_line.clone blank)
    else if will_trim then Buffer_line.copy_from (Circular_list.recycle lines) blank
    else Circular_list.push lines (Buffer_line.clone blank);
    if not will_trim then screen.ybase <- ybase + 1
  end
  else begin
    Circular_list.shift_down lines (ybase + scroll_top + 1) (scroll_bottom - scroll_top);
    Circular_list.set lines bottom (Buffer_line.clone blank)
  end;
  screen.ydisp <- screen.ybase
