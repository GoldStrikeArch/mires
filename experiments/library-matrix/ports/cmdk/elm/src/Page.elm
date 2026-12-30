module Page exposing (Action(..), Command(..), Filtered, Query(..), Snapshot, andThen, perform)

{-| Work that needs the page, as data. The host performs the commands in order and answers the
questions; `Main` keeps the rest of an action until the answer is there.
-}

import Json.Decode exposing (Decoder)


type Action model
    = Done model
    | Perform Command (Action model)
    | Ask Query (Decoder (Action model))


type Command
    = -- For the components
      SetSnapshot Snapshot
    | SetFiltered Filtered
    | SetShown String Bool
    | Emit
    | RenderAgain
    | ReportValue String
      -- For the DOM
    | FocusInput
    | ScrollToSelected
    | PreventDefault
    | Choose
      -- The places of the items of the last `ValidItems`, in their new order
    | MoveItems (List Int)
    | MoveGroups (List String)


{-| What the components read from the state, besides the scores.
-}
type alias Snapshot =
    { search : String, value : Maybe String, selectedItemId : Maybe String, count : Int }


{-| The items and groups with a score above zero.
-}
type alias Filtered =
    { items : List String, groups : List String }


type Query
    = ValidItems -- the ids of the items that can be selected
    | SelectedId
    | SelectedPlace -- the place of the selected item, or -1, and the number of items
    | ItemCount
    | FirstValue
    | ValueAt Int
    | ValueInLast Int -- at a place of the items of the last `SelectedPlace`
    | ValueInNextGroup Int


perform : Command -> model -> Action model
perform command model =
    Perform command (Done model)


andThen : (model -> Action model) -> Action model -> Action model
andThen next action =
    case action of
        Done model ->
            next model

        Perform command rest ->
            Perform command (andThen next rest)

        Ask query answer ->
            Ask query (Json.Decode.map (andThen next) answer)
