(* command-score: how well a typed text matches a command. *)
let continue_match = 1.
let space_word_jump = 0.9
let non_space_word_jump = 0.8
let character_jump = 0.17
let transposition = 0.1
let skipped = 0.999
let case_mismatch = 0.9999
let not_complete = 0.99
let format_input text = Text.blank_spaces (Text.lower text)

let command_score text query aliases =
  let text = if Array.length aliases > 0 then Text.concat [ text; Text.space; Text.join Text.space aliases ] else text in
  let lower_text = format_input text and lower_query = format_input query in
  let results = Table.create 16 in
  let penalty from count = if from > 0 then skipped ** float_of_int count else 1. in
  (* The score of a match at [index] after a jump from [from]. *)
  let jump score from index =
    let before = Text.char_at text (index - 1) in
    let between () = Text.slice text from (index - 1) in
    if index = from then score *. continue_match
    else if Text.is_gap before then score *. non_space_word_jump *. penalty from (Text.count_gaps (between ()))
    else if Text.is_space before then score *. space_word_jump *. penalty from (Text.count_spaces (between ()))
    else score *. character_jump *. penalty from (index - from)
  in
  let rec score from at =
    if at = Text.length query then if from = Text.length text then continue_match else not_complete
    else
      let key = string_of_int from ^ "," ^ string_of_int at in
      match Table.find_opt results key with
      | Some known -> known
      | None ->
        let wanted = Text.char_at lower_query at and after = Text.char_at lower_query (at + 1) in
        let rec search index high_score =
          if index < 0 then high_score
          else
            let found = score (index + 1) (at + 1) in
            let found =
              if found > high_score then
                let found = jump found from index in
                if Text.equal (Text.char_at text index) (Text.char_at query at) then found else found *. case_mismatch
              else found
            in
            let before = Text.char_at lower_text (index - 1) in
            let is_swapped = found < transposition && Text.equal before after in
            let is_doubled = Text.equal after wanted && not (Text.equal before wanted) in
            let found =
              if is_swapped || is_doubled then
                let transposed = score (index + 1) (at + 2) *. transposition in
                if transposed > found then transposed else found
              else found
            in
            let high_score = if found > high_score then found else high_score in
            search (Text.index_from lower_text wanted (index + 1)) high_score
        in
        let high_score = search (Text.index_from lower_text wanted from) 0. in
        Table.replace results key high_score;
        high_score
  in
  score 0 0
