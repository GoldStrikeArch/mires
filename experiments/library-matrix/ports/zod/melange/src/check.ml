(* Zod's checks: refinements that run on a value after its schema accepted the type. *)
open Types

let max_safe_integer = 9007199254740991.0

let push ?resume ?path (payload : payload) params details =
  let resume = Option.value resume ~default:(not params.abort) in
  Issue.push payload (Issue.make details payload.value ~inst:params ?path ~resume)

let make run = { run; applies = None; cap = None }

(* A check is only attached to schemas whose values it accepts, so other values never arrive. *)
let on_number check =
  make (fun payload ->
      match Value.view payload.value with Number number -> check payload number | _ -> ())

let on_string check =
  make (fun payload ->
      match Value.view payload.value with String text -> check payload text | _ -> ())

let less_than limit inclusive params =
  on_number (fun payload number ->
      if not (if inclusive then number <= limit else number < limit) then
        push payload params
          (Too_big { origin = "number"; limit; inclusive; exact = false; note = None }))

let greater_than limit inclusive params =
  on_number (fun payload number ->
      if not (if inclusive then number >= limit else number > limit) then
        push payload params
          (Too_small { origin = "number"; limit; inclusive; exact = false; note = None }))

let float_safe_remainder value step =
  let ratio = value /. step in
  let rounded = Js.Math.round ratio in
  let tolerance = 4.0 *. epsilon_float *. Float.max (Float.abs ratio) 1.0 in
  if Float.abs (ratio -. rounded) < tolerance then 0.0 else ratio -. rounded

let multiple_of divisor params =
  on_number (fun payload number ->
      if float_safe_remainder number divisor <> 0.0 then
        push payload params (Not_multiple_of divisor))

let safe_integer params =
  on_number (fun payload number ->
      let bound limit =
        let note = Some "Integers must be within the safe integer range." in
        { origin = "int"; limit; inclusive = true; exact = false; note }
      in
      if (not (Js.Float.isFinite number)) || Js.Math.floor_float number <> number then
        push payload params ~resume:false
          (Invalid_type { expected = "int"; received = None; format = Some "safeint" })
      else if Float.abs number > max_safe_integer then
        push payload params
          (if number > 0.0 then Too_big (bound max_safe_integer)
           else Too_small (bound (-.max_safe_integer))))

(* Zod's [codePointLength]: UTF-16 units, with each surrogate pair counted once. *)
let high_surrogate = Value.regexp "[\\uD800-\\uDBFF]" ()

let code_point_length text =
  let units = String.length text in
  if Js.Re.test ~str:text high_surrogate then (
    let is_surrogate kind index = Char.code text.[index] land 0xfc00 = kind in
    let count = ref units in
    let index = ref 0 in
    while !index < units - 1 do
      if is_surrogate 0xd800 !index && is_surrogate 0xdc00 (!index + 1) then (
        decr count;
        incr index);
      incr index
    done;
    !count)
  else units

(* A check on [length], which any value can have. It can be NaN as a number, and the checks test for that, because
   Melange compiles [not (a <= b)] to [a > b]. [counted] tells for which numbers of UTF-16 units the code points have
   to be counted. *)
let on_length ~cap ~counted check =
  {
    run =
      (fun payload ->
        match Value.view payload.value with
        | String text ->
            let units = float_of_int (String.length text) in
            check payload "string"
              (if counted units then float_of_int (code_point_length text) else units)
        | Array items -> check payload "array" (float_of_int (Array.length items))
        | _ ->
            Option.iter
              (fun length -> check payload "unknown" (Value.as_number length))
              (Value.length_of payload.value));
    applies = Some (fun payload -> Option.is_some (Value.length_of payload.value));
    cap;
  }

let max_length limit params =
  on_length ~cap:(Some limit)
    ~counted:(fun units -> units > limit)
    (fun payload origin length ->
      if length > limit || Js.Float.isNaN length then
        push payload params (Too_big { origin; limit; inclusive = true; exact = false; note = None }))

let min_length limit params =
  on_length ~cap:None
    ~counted:(fun units -> units >= limit && units < limit *. 2.0)
    (fun payload origin length ->
      if length < limit || Js.Float.isNaN length then
        push payload params
          (Too_small { origin; limit; inclusive = true; exact = false; note = None }))

let length limit params =
  on_length ~cap:(Some limit)
    ~counted:(fun units -> units >= limit && units <= limit *. 2.0)
    (fun payload origin length ->
      let is_number =
        match Option.map Value.view (Value.length_of payload.value) with
        | Some (Number _) -> true
        | _ -> false
      in
      if length <> limit || not is_number then
        let bound = { origin; limit; inclusive = true; exact = true; note = None } in
        push payload params (if length > limit then Too_big bound else Too_small bound))

let line_breaks = Value.regexp "[\\t\\n\\r]" ~flags:"g" ()

let matches pattern text =
  Js.Re.setLastIndex pattern 0;
  Js.Re.test ~str:text pattern

let format format label pattern params =
  on_string (fun payload text ->
      if not (matches pattern text) then
        let pattern = Some (Value.pattern_text pattern) in
        push payload params (Invalid_format (Named { format; label; pattern })))

let url params =
  on_string (fun payload text ->
      let trimmed = Js.String.trim text in
      if Value.can_parse_url trimmed then
        payload.value <-
          Value.of_string (Js.String.replaceByRe ~regexp:line_breaks ~replacement:"" trimmed)
      else
        push payload params
          (Invalid_format (Named { format = "url"; label = "URL"; pattern = None })))

let regex pattern params =
  on_string (fun payload text ->
      if not (matches pattern text) then
        push payload params (Invalid_format (Regex (Value.pattern_text pattern))))

let includes part params =
  on_string (fun payload text ->
      if not (Js.String.includes ~search:part text) then
        push payload params (Invalid_format (Includes part)))

let starts_with prefix params =
  on_string (fun payload text ->
      if not (Js.String.startsWith ~prefix text) then
        push payload params (Invalid_format (Starts_with prefix)))

let ends_with suffix params =
  on_string (fun payload text ->
      if not (Js.String.endsWith ~suffix text) then
        push payload params (Invalid_format (Ends_with suffix)))

let overwrite change =
  on_string (fun payload text -> payload.value <- Value.of_string (change text))

let refine holds path params =
  make (fun payload ->
      if not (holds payload.value) then push payload params Custom ~path:(Js.Array.copy path))

(* [refinement] gets the value and Zod's [addIssue]. *)
let super_refine refinement =
  make (fun payload ->
      refinement payload.value (fun path message ->
          Issue.push payload (Issue.make Custom payload.value ~path ~message ~resume:true)))
