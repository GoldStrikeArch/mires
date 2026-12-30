module Input.State exposing
    ( State
    , clearDirtyRows
    , eraseAttributes
    , fullReset
    , make
    , markCursorRow
    , markRow
    , markRows
    , markScrollRegion
    , moveCursor
    , reply
    , restrictCursor
    , restrictCursorTo
    , screen
    , scroll
    , setCursor
    , updateAttributes
    , updateModes
    , updateScreen
    )

{-| The state that sequences act on, and what the groups of handlers share.
-}

import Bitwise
import Buffer.Attributes as Attributes exposing (Attributes)
import Buffer.Charset as Charset exposing (Charsets)
import Buffer.Screen exposing (Options, Screen)
import Buffer.Screens as Screens exposing (Screens)
import Input.CharProperties as CharProperties exposing (Properties)
import Input.Modes as Modes exposing (Modes, MouseEncoding(..), MouseProtocol(..))


type alias State =
    { screens : Screens
    , attributes : Attributes
    , charsets : Charsets
    , modes : Modes
    , mouseProtocol : MouseProtocol
    , mouseEncoding : MouseEncoding

    -- The character that a combining character would join, if one was just printed.
    , preceding : Properties

    -- The rows a write has touched, for a renderer.
    , dirtyRows : { start : Int, end : Int }

    -- Answers to queries that were not taken yet, the newest first.
    , replies : List String

    -- These survive a reset.
    , cursorHidden : Bool
    , convertEol : Bool
    , cursorBlink : Bool
    , windowTitle : String
    , iconName : String
    }


make : Options -> { cols : Int, rows : Int } -> State
make options size =
    { screens = Screens.make options size
    , attributes = Attributes.default
    , charsets = Charset.default
    , modes = Modes.default
    , mouseProtocol = NoMouse
    , mouseEncoding = DefaultEncoding
    , preceding = CharProperties.none
    , dirtyRows = { start = 0, end = 0 }
    , replies = []
    , cursorHidden = False
    , convertEol = False
    , cursorBlink = False
    , windowTitle = ""
    , iconName = ""
    }


{-| RIS. The parser needs no reset: it is between two sequences.
-}
fullReset : State -> State
fullReset state =
    { state
        | screens = Screens.reset state.screens
        , attributes = Attributes.default
        , charsets = Charset.default
        , modes = Modes.default
        , mouseProtocol = NoMouse
        , mouseEncoding = DefaultEncoding
    }
        |> markScrollRegion


screen : State -> Screen
screen state =
    Screens.current state.screens


updateScreen : (Screen -> Screen) -> State -> State
updateScreen change state =
    { state | screens = Screens.update change state.screens }


updateModes : (Modes -> Modes) -> State -> State
updateModes change state =
    { state | modes = change state.modes }


updateAttributes : (Attributes -> Attributes) -> State -> State
updateAttributes change state =
    { state | attributes = change state.attributes }


reply : String -> State -> State
reply answer state =
    { state | replies = answer :: state.replies }


{-| Erased cells keep the background colour and nothing else.
-}
eraseAttributes : State -> Attributes
eraseAttributes { attributes } =
    { fg = 0
    , bg = Bitwise.and Attributes.colorMask attributes.bg
    , extended = Attributes.noExtended
    }


scroll : Bool -> State -> State
scroll isWrapped state =
    { state | screens = Screens.scroll (eraseAttributes state) isWrapped state.screens }
        |> markScrollRegion



-- DIRTY ROWS


clearDirtyRows : State -> State
clearDirtyRows state =
    let
        { y } =
            screen state
    in
    { state | dirtyRows = { start = y, end = y } }


markRow : Int -> State -> State
markRow y state =
    let
        { start, end } =
            state.dirtyRows
    in
    if y < start then
        { state | dirtyRows = { start = y, end = end } }

    else if y > end then
        { state | dirtyRows = { start = start, end = y } }

    else
        state


{-| Marks the rows between two rows, in any order.
-}
markRows : Int -> Int -> State -> State
markRows first last state =
    { state
        | dirtyRows =
            { start = min state.dirtyRows.start (min first last)
            , end = max state.dirtyRows.end (max first last)
            }
    }


markCursorRow : State -> State
markCursorRow state =
    markRow (screen state).y state


markScrollRegion : State -> State
markScrollRegion state =
    let
        { scrollTop, scrollBottom } =
            screen state
    in
    markRows scrollTop scrollBottom state



-- CURSOR


{-| Moves the cursor into the screen, or into the scroll region in origin mode.
-}
restrictCursor : State -> State
restrictCursor state =
    restrictCursorTo (state.screens.cols - 1) state


{-| The same with a column other than the last one as the limit.
-}
restrictCursorTo : Int -> State -> State
restrictCursorTo maxCol state =
    let
        { x, y } =
            screen state
    in
    placeCursor maxCol x y state


placeCursor : Int -> Int -> Int -> State -> State
placeCursor maxCol x y state =
    let
        place current =
            { current
                | x = clamp 0 maxCol x
                , y =
                    if state.modes.origin then
                        clamp current.scrollTop current.scrollBottom y

                    else
                        clamp 0 (state.screens.rows - 1) y
            }
    in
    markCursorRow (updateScreen place state)


setCursor : Int -> Int -> State -> State
setCursor x y state =
    let
        top =
            if state.modes.origin then
                (screen state).scrollTop

            else
                0
    in
    placeCursor (state.screens.cols - 1) x (top + y) (markCursorRow state)


moveCursor : Int -> Int -> State -> State
moveCursor x y state =
    let
        restricted =
            restrictCursor state

        cursor =
            screen restricted
    in
    setCursor (cursor.x + x) (cursor.y + y) restricted
