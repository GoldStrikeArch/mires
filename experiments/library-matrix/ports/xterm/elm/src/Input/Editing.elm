module Input.Editing exposing
    ( alignmentPattern
    , deleteChars
    , deleteColumns
    , deleteLines
    , eraseChars
    , eraseInDisplay
    , eraseInLine
    , insertChars
    , insertColumns
    , insertLines
    , scrollDown
    , scrollLeft
    , scrollRight
    , scrollUp
    , selectProtected
    )

{-| Erasing, inserting, deleting and scrolling of cells and lines.
-}

import Bits
import Buffer.Attributes as Attributes exposing (Attributes)
import Buffer.CircularList as CircularList
import Buffer.Line as Line exposing (Line)
import Buffer.Links as Links
import Buffer.Screen as Screen exposing (Screen)
import Input.State as State exposing (State)
import Parser.Params as Params exposing (Param)


type alias Erase =
    { respectProtect : Bool }



-- ERASING


{-| Erases cells from `start` up to, but not including, `end`.
-}
eraseCells : Erase -> Int -> Int -> Int -> State -> State
eraseCells { respectProtect } y start end state =
    let
        erase =
            if respectProtect then
                Line.replaceUnprotected start end (State.eraseAttributes state)

            else
                Line.replaceCells start end (State.eraseAttributes state)
    in
    updateRow y erase state


updateRow : Int -> (Line -> Line) -> State -> State
updateRow y change =
    State.updateScreen (\screen -> Screen.updateLine (screen.ybase + y) change screen)


unwrapRow : Int -> State -> State
unwrapRow y =
    updateRow y (Line.setWrapped False)


resetRows : Erase -> Int -> Int -> State -> State
resetRows erase first last state =
    if first > last then
        state

    else
        resetRows erase (first + 1) last (resetRow erase first state)


resetRow : Erase -> Int -> State -> State
resetRow { respectProtect } y state =
    let
        cell =
            Line.emptyCell (State.eraseAttributes state)

        fill =
            if respectProtect then
                Line.fillProtected cell

            else
                Line.fill cell

        reset screen =
            { screen | markers = Links.clearRow (screen.ybase + y) screen.markers }
                |> Screen.updateLine (screen.ybase + y) (fill >> Line.setWrapped False)
    in
    State.updateScreen reset state


eraseInDisplay : Erase -> List Param -> State -> State
eraseInDisplay erase params state =
    let
        { cols, rows } =
            state.screens

        restricted =
            State.restrictCursorTo cols state

        { x, y } =
            State.screen restricted
    in
    case Params.value params of
        0 ->
            restricted
                |> State.markRow y
                |> eraseCells erase y x cols
                |> unwrapIf (x == 0) y
                |> resetRows erase (y + 1) (rows - 1)
                |> State.markRow rows

        1 ->
            restricted
                |> State.markRow y
                |> eraseCells erase y 0 (x + 1)
                |> unwrapRow y
                |> (if x + 1 >= cols then
                        -- The original leaves out the scrollback here and changes line y + 1 of it.
                        State.updateScreen (Screen.updateLine (y + 1) (Line.setWrapped False))

                    else
                        identity
                   )
                |> resetRows erase 0 (y - 1)
                |> State.markRow 0

        2 ->
            restricted
                |> State.markRow (rows - 1)
                |> resetRows erase 0 (rows - 1)
                |> State.markRow 0

        3 ->
            State.updateScreen (eraseScrollback rows) restricted

        _ ->
            restricted


unwrapIf : Bool -> Int -> State -> State
unwrapIf condition y state =
    if condition then
        unwrapRow y state

    else
        state


eraseScrollback : Int -> Screen -> Screen
eraseScrollback rows screen =
    let
        scrollback =
            screen.lines.length - rows
    in
    if scrollback > 0 then
        Screen.change (CircularList.trimStart scrollback)
            { screen
                | ybase = max (screen.ybase - scrollback) 0
                , ydisp = max (screen.ydisp - scrollback) 0
            }

    else
        screen


eraseInLine : Erase -> List Param -> State -> State
eraseInLine erase params state =
    let
        { cols } =
            state.screens

        restricted =
            State.restrictCursorTo cols state

        { x, y } =
            State.screen restricted
    in
    State.markCursorRow
        (case Params.value params of
            0 ->
                restricted |> eraseCells erase y x cols |> unwrapIf (x == 0) y

            1 ->
                eraseCells erase y 0 (x + 1) restricted

            2 ->
                restricted |> eraseCells erase y 0 cols |> unwrapRow y

            _ ->
                restricted
        )



-- CELLS


{-| Changes the cursor's line, starting at the cursor.
-}
editLine : (Int -> Attributes -> Line -> Line) -> State -> State
editLine edit state =
    let
        restricted =
            State.restrictCursor state

        change screen =
            Screen.updateCursorLine (edit screen.x (State.eraseAttributes state)) screen
    in
    State.updateScreen change restricted


insertChars : List Param -> State -> State
insertChars params =
    editLine (\x -> Line.insertCells x (Params.count params))


deleteChars : List Param -> State -> State
deleteChars params =
    editLine (\x -> Line.deleteCells x (Params.count params))


eraseChars : List Param -> State -> State
eraseChars params =
    editLine (\x -> Line.replaceCells x (x + Params.count params))



-- LINES


isInScrollRegion : Screen -> Bool
isInScrollRegion { y, scrollTop, scrollBottom } =
    y >= scrollTop && y <= scrollBottom


{-| Repeatedly takes one line out and puts a blank one in elsewhere.
-}
rotateLines : Int -> { from : Int, to : Int } -> Line -> Screen -> Screen
rotateLines count { from, to } blank screen =
    if count == 0 then
        screen

    else
        screen
            |> Screen.change (CircularList.remove (screen.ybase + from))
            |> Screen.change (CircularList.insert (screen.ybase + to) blank)
            |> rotateLines (count - 1) { from = from, to = to } blank


blankLine : Attributes -> State -> Line
blankLine attributes state =
    Line.make state.screens.cols attributes


{-| Rotates lines between the cursor and the end of the scroll region.
-}
editLines : (Screen -> { from : Int, to : Int }) -> List Param -> State -> State
editLines ends params state =
    let
        restricted =
            State.restrictCursor state

        screen =
            State.screen restricted

        edit changed =
            rotateLines (Params.count params)
                (ends screen)
                (blankLine (State.eraseAttributes state) state)
                { changed | x = 0 }
    in
    if isInScrollRegion screen then
        restricted
            |> State.updateScreen edit
            |> State.markRows screen.y screen.scrollBottom

    else
        restricted


insertLines : List Param -> State -> State
insertLines =
    editLines (\screen -> { from = screen.scrollBottom, to = screen.y })


deleteLines : List Param -> State -> State
deleteLines =
    editLines (\screen -> { from = screen.y, to = screen.scrollBottom })


scrollUp : List Param -> State -> State
scrollUp params state =
    let
        scroll screen =
            rotateLines (Params.count params)
                { from = screen.scrollTop, to = screen.scrollBottom }
                (blankLine (State.eraseAttributes state) state)
                screen
    in
    State.updateScreen scroll state |> State.markScrollRegion


scrollDown : List Param -> State -> State
scrollDown params state =
    let
        scroll screen =
            rotateLines (Params.count params)
                { from = screen.scrollBottom, to = screen.scrollTop }
                (blankLine Attributes.default state)
                screen
    in
    State.updateScreen scroll state |> State.markScrollRegion



-- COLUMNS


{-| Changes every line of the scroll region if the cursor is inside of it.
-}
editRegion : (Attributes -> Line -> Line) -> State -> State
editRegion edit state =
    let
        { scrollTop, scrollBottom } =
            State.screen state

        editRow y =
            updateRow y (edit (State.eraseAttributes state) >> Line.setWrapped False)
    in
    if isInScrollRegion (State.screen state) then
        List.foldl editRow state (List.range scrollTop scrollBottom)
            |> State.markScrollRegion

    else
        state


scrollLeft : List Param -> State -> State
scrollLeft params =
    editRegion (Line.deleteCells 0 (Params.count params))


scrollRight : List Param -> State -> State
scrollRight params =
    editRegion (Line.insertCells 0 (Params.count params))


insertColumns : List Param -> State -> State
insertColumns params state =
    editRegion (Line.insertCells (State.screen state).x (Params.count params)) state


deleteColumns : List Param -> State -> State
deleteColumns params state =
    editRegion (Line.deleteCells (State.screen state).x (Params.count params)) state



-- OTHER


{-| DECSCA.
-}
selectProtected : List Param -> State -> State
selectProtected params =
    let
        updateBg change attributes =
            { attributes | bg = change Attributes.bg.protected attributes.bg }
    in
    case Params.value params of
        0 ->
            State.updateAttributes (updateBg Bits.clear)

        1 ->
            State.updateAttributes (updateBg Bits.set)

        2 ->
            State.updateAttributes (updateBg Bits.clear)

        _ ->
            identity


{-| DECALN: fills the screen with E.
-}
alignmentPattern : State -> State
alignmentPattern state =
    let
        { rows } =
            state.screens

        fillRow row =
            updateRow row (Line.fill (Line.cellOf 0x45 1 state.attributes) >> Line.setWrapped False)

        placed =
            State.setCursor 0 0 state

        { y } =
            State.screen placed
    in
    List.foldl fillRow placed (List.range y (y + rows - 1))
        |> State.markRows 0 (rows - 1)
        |> State.setCursor 0 0
