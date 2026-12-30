module Input.Cursor exposing
    ( backspace
    , backwardTab
    , carriageReturn
    , charAbsolute
    , down
    , forward
    , backward
    , forwardTab
    , index
    , lineAbsolute
    , lineFeed
    , nextLine
    , nextRow
    , position
    , precedingRow
    , restore
    , reverseIndex
    , save
    , setScrollRegion
    , tab
    , tabClear
    , tabSet
    , up
    , verticalRelative
    )

{-| Cursor movement, tab stops, line feeds and what DECSC keeps.
-}

import Buffer.CircularList as CircularList
import Buffer.Line as Line
import Buffer.Screen as Screen exposing (Screen)
import Input.State as State exposing (State)
import Parser.Params as Params exposing (Param)
import Set


lineFeed : State -> State
lineFeed state =
    let
        { cols, rows } =
            state.screens

        screen =
            State.screen state

        isInLine col =
            if col >= cols then
                col - 1

            else
                col

        x =
            isInLine
                (if state.convertEol then
                    0

                 else
                    screen.x
                )

        marked =
            State.markCursorRow state
    in
    State.markCursorRow
        (if screen.y == screen.scrollBottom then
            State.updateScreen (\changed -> { changed | x = x }) (State.scroll False marked)

         else if screen.y + 1 >= rows then
            State.updateScreen (\changed -> { changed | x = x, y = rows - 1 }) marked

         else
            State.updateScreen
                (\changed ->
                    Screen.updateCursorLine (Line.setWrapped False) { changed | x = x, y = changed.y + 1 }
                )
                marked
        )


setCol : Int -> State -> State
setCol x =
    State.updateScreen (\screen -> { screen | x = x })


carriageReturn : State -> State
carriageReturn =
    setCol 0


backspace : State -> State
backspace state =
    let
        stepBack screen =
            { screen | x = max (screen.x - 1) 0 }

        stepBackOrUnwrap screen =
            if screen.x > 0 then
                stepBack screen

            else
                unwrap state.screens.cols screen
    in
    if state.modes.reverseWraparound then
        State.restrictCursorTo state.screens.cols state
            |> State.updateScreen stepBackOrUnwrap
            |> State.restrictCursor

    else
        State.restrictCursor state |> State.updateScreen stepBack


{-| Goes back to the end of the row above if the cursor's row continues it.
-}
unwrap : Int -> Screen -> Screen
unwrap cols screen =
    if screen.y > screen.scrollTop && screen.y <= screen.scrollBottom && (Screen.cursorLine screen).isWrapped then
        let
            unwrapped =
                Screen.updateCursorLine (Line.setWrapped False) screen

            above =
                { unwrapped | y = screen.y - 1, x = cols - 1 }

            line =
                Screen.cursorLine above
        in
        -- A wide character that did not fit leaves an empty last cell.
        if Line.hasWidth above.x line && not (Line.hasContent above.x line) then
            { above | x = above.x - 1 }

        else
            above

    else
        screen


tab : State -> State
tab =
    forwardTab []


index : State -> State
index state =
    let
        restricted =
            State.restrictCursor state

        screen =
            State.screen restricted
    in
    State.restrictCursor
        (if screen.y == screen.scrollBottom then
            State.scroll False restricted

         else
            State.updateScreen (\changed -> { changed | y = min (changed.y + 1) (state.screens.rows - 1) }) restricted
        )


nextLine : State -> State
nextLine =
    carriageReturn >> index


reverseIndex : State -> State
reverseIndex state =
    let
        restricted =
            State.restrictCursor state

        insertBlank screen =
            { screen
                | lines =
                    screen.lines
                        |> CircularList.shiftUp (Screen.row screen) (screen.scrollBottom - screen.scrollTop)
                        |> CircularList.set (Screen.row screen)
                            (Line.make state.screens.cols (State.eraseAttributes state))
            }

        { y, scrollTop } =
            State.screen restricted
    in
    if y == scrollTop then
        restricted |> State.updateScreen insertBlank |> State.markScrollRegion

    else
        restricted
            |> State.updateScreen (\screen -> { screen | y = screen.y - 1 })
            |> State.restrictCursor



-- TABS


tabSet : State -> State
tabSet =
    State.updateScreen (\screen -> { screen | tabs = Set.insert screen.x screen.tabs })


tabClear : List Param -> State -> State
tabClear params =
    case Params.value params of
        0 ->
            State.updateScreen (\screen -> { screen | tabs = Set.remove screen.x screen.tabs })

        3 ->
            State.updateScreen (\screen -> { screen | tabs = Set.empty })

        _ ->
            identity


forwardTab : List Param -> State -> State
forwardTab =
    moveToTab Screen.nextStop


backwardTab : List Param -> State -> State
backwardTab =
    moveToTab Screen.previousStop


moveToTab : (Int -> Int -> Screen -> Int) -> List Param -> State -> State
moveToTab stop params state =
    let
        { cols } =
            state.screens

        move left screen =
            if left == 0 then
                screen

            else
                move (left - 1) { screen | x = stop cols screen.x screen }
    in
    if (State.screen state).x < cols then
        State.updateScreen (move (Params.count params)) state

    else
        state



-- MOVEMENT


up : List Param -> State -> State
up params state =
    let
        { y, scrollTop } =
            State.screen state
    in
    if y >= scrollTop then
        State.moveCursor 0 -(min (Params.count params) (y - scrollTop)) state

    else
        State.moveCursor 0 -(Params.count params) state


down : List Param -> State -> State
down params state =
    let
        { y, scrollBottom } =
            State.screen state
    in
    if y <= scrollBottom then
        State.moveCursor 0 (min (Params.count params) (scrollBottom - y)) state

    else
        State.moveCursor 0 (Params.count params) state


forward : List Param -> State -> State
forward params =
    State.moveCursor (Params.count params) 0


backward : List Param -> State -> State
backward params =
    State.moveCursor -(Params.count params) 0


nextRow : List Param -> State -> State
nextRow params =
    down params >> carriageReturn


precedingRow : List Param -> State -> State
precedingRow params =
    up params >> carriageReturn


charAbsolute : List Param -> State -> State
charAbsolute params state =
    State.setCursor (Params.count params - 1) (State.screen state).y state


lineAbsolute : List Param -> State -> State
lineAbsolute params state =
    State.setCursor (State.screen state).x (Params.count params - 1) state


position : List Param -> State -> State
position params =
    State.setCursor (Params.count (List.drop 1 params) - 1) (Params.count params - 1)


verticalRelative : List Param -> State -> State
verticalRelative params =
    State.moveCursor 0 (Params.count params)


setScrollRegion : List Param -> State -> State
setScrollRegion params state =
    let
        { rows } =
            state.screens

        top =
            Params.count params

        bottom =
            case Params.second params of
                0 ->
                    rows

                given ->
                    min given rows
    in
    if bottom > top then
        state
            |> State.updateScreen (\screen -> { screen | scrollTop = top - 1, scrollBottom = bottom - 1 })
            |> State.setCursor 0 0

    else
        state


save : State -> State
save state =
    let
        { fg, bg } =
            state.attributes

        saveIn screen =
            { screen
                | saved =
                    { x = screen.x
                    , y = Screen.row screen
                    , fg = fg
                    , bg = bg
                    , charset = state.charsets.inUse
                    }
            }
    in
    State.updateScreen saveIn state


{-| Extended attributes are not saved.
-}
restore : State -> State
restore state =
    let
        { attributes, charsets } =
            state

        { saved } =
            State.screen state
    in
    { state
        | attributes = { attributes | fg = saved.fg, bg = saved.bg }
        , charsets = { charsets | inUse = saved.charset }
    }
        |> State.updateScreen (\screen -> { screen | x = saved.x, y = max (saved.y - screen.ybase) 0 })
        |> State.restrictCursor
