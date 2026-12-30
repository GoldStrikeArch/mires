module Input.Print exposing (print, repeatPrecedingCharacter)

{-| Printing characters into the grid.
-}

import Buffer.Attributes exposing (Attributes)
import Buffer.CircularList as CircularList
import Buffer.Line as Line exposing (Line)
import Buffer.Charset as Charset exposing (Charset)
import Buffer.Screen as Screen
import Buffer.Screens as Screens
import Input.CharProperties as CharProperties exposing (Properties)
import Input.State as State exposing (State)
import Input.Utf16 as Utf16
import Parser.Params as Params exposing (Param)


{-| What stays the same for a run of characters.
-}
type alias Context =
    { attributes : Attributes
    , charset : Maybe Charset
    , cols : Int
    , wraparound : Bool
    , insert : Bool
    }


{-| Prints a run of characters.
-}
print : List Int -> State -> State
print codes state =
    let
        context =
            { attributes = state.attributes
            , charset = state.charsets.inUse
            , cols = state.screens.cols
            , wraparound = state.modes.wraparound
            , insert = state.modes.insert
            }

        screen =
            State.screen state

        line =
            Screen.cursorLine screen

        -- Printing over the second half of a wide character clears the first.
        prepared =
            if screen.x > 0 && Line.width (screen.x - 1) line == 2 then
                Line.clearCell (screen.x - 1) context.attributes line

            else
                line
    in
    if List.isEmpty codes then
        State.markCursorRow state

    else
        printRun context codes screen.x state.preceding prepared (State.markCursorRow state)


{-| `line` is the cursor's line and `x` its column; both go into the state at the end of the run or where
the line wraps.
-}
printRun : Context -> List Int -> Int -> Properties -> Line -> State -> State
printRun context codes x preceding line state =
    case codes of
        [] ->
            finish context x preceding line state

        next :: rest ->
            let
                code =
                    translate context.charset next

                properties =
                    CharProperties.joinedTo preceding code

                width =
                    CharProperties.width properties

                oldWidth =
                    if CharProperties.shouldJoin properties then
                        CharProperties.width preceding

                    else
                        0

                linked =
                    if context.attributes.extended.urlId == 0 then
                        state

                    else
                        { state | screens = Screens.markLink context.attributes.extended.urlId state.screens }
            in
            if x + width - oldWidth <= context.cols then
                printRun context
                    rest
                    (nextCol properties x width oldWidth)
                    properties
                    (put context code properties x width oldWidth line)
                    linked

            else if context.wraparound then
                let
                    wrapped =
                        wrap context x oldWidth line linked
                in
                printRun context
                    rest
                    (nextCol properties oldWidth width oldWidth)
                    properties
                    (put context code properties oldWidth width oldWidth (Screen.cursorLine (State.screen wrapped)))
                    wrapped

            else if width == 2 then
                -- A wide character is dropped where it can neither fit nor wrap.
                printRun context rest (context.cols - 1) properties line linked

            else
                printRun context
                    rest
                    (nextCol properties (context.cols - 1) width oldWidth)
                    properties
                    (put context code properties (context.cols - 1) width oldWidth line)
                    linked


translate : Maybe Charset -> Int -> Int
translate maybeCharset code =
    case maybeCharset of
        Just charset ->
            if code < 127 then
                Charset.translate code charset

            else
                code

        Nothing ->
            code


joins : Properties -> Int -> Bool
joins properties x =
    CharProperties.shouldJoin properties && x > 0


{-| Where the cursor goes from column `x`. A character takes at least one cell unless it joins the one
before it.
-}
nextCol : Properties -> Int -> Int -> Int -> Int
nextCol properties x width oldWidth =
    if joins properties x then
        x + max (width - oldWidth) 0

    else
        x + max width 1


{-| Writes a character at column `x`.
-}
put : Context -> Int -> Properties -> Int -> Int -> Int -> Line -> Line
put { attributes, cols, insert } code properties x width oldWidth line =
    if joins properties x then
        let
            offset =
                if Line.width (x - 1) line > 0 then
                    1

                else
                    2
        in
        line
            |> Line.addCodepoint (x - offset) code width
            |> putEmpty attributes x (width - oldWidth)

    else
        (if insert then
            insertCells attributes cols x (width - oldWidth) line

         else
            line
        )
            |> Line.setCodepoint x code width attributes
            |> putEmpty attributes (x + 1) (width - 1)


{-| The cells behind the first one of a wide character.
-}
putEmpty : Attributes -> Int -> Int -> Line -> Line
putEmpty attributes x count line =
    if count <= 0 then
        line

    else
        putEmpty attributes (x + 1) (count - 1) (Line.setCodepoint x 0 0 attributes line)


insertCells : Attributes -> Int -> Int -> Int -> Line -> Line
insertCells attributes cols x count line =
    let
        inserted =
            Line.insertCells x count attributes line
    in
    if Line.width (cols - 1) inserted == 2 then
        Line.clearCell (cols - 1) attributes inserted

    else
        inserted


{-| Continues on the next row. The last `oldWidth` cells move along when the character that is being
extended no longer fits.
-}
wrap : Context -> Int -> Int -> Line -> State -> State
wrap { attributes, cols } x oldWidth line state =
    let
        old =
            State.updateScreen
                (\screen -> Screen.updateCursorLine (always line) { screen | x = oldWidth })
                state

        { y, scrollBottom, lines } =
            State.screen old

        scrolls =
            y == scrollBottom

        wrapped =
            if scrolls then
                State.scroll True old

            else
                State.updateScreen
                    (\screen ->
                        { screen | y = min (y + 1) (state.screens.rows - 1) }
                            |> Screen.updateCursorLine (Line.setWrapped True)
                    )
                    old

        row =
            Screen.row (State.screen wrapped)

        -- The old line is now the one above. It is the same line if there is no other to go to: on the
        -- last row below a scroll region, or in a list of one line.
        oldRow =
            if row /= Screen.row (State.screen old) || (scrolls && CircularList.maxLength lines > 1) then
                row - 1

            else
                row

        oldCol =
            x - oldWidth

        span =
            { from = oldCol, to = 0, count = oldWidth }

        copyOld screen =
            if oldWidth == 0 then
                screen

            else if oldRow == row then
                Screen.updateLine row (Line.copyWithin span) screen

            else
                case CircularList.get oldRow screen.lines of
                    Just oldLine ->
                        Screen.updateLine row (Line.copyFrom oldLine span) screen

                    Nothing ->
                        screen
    in
    State.updateScreen
        (copyOld >> Screen.updateLine oldRow (Line.clearRange oldCol cols attributes))
        wrapped


finish : Context -> Int -> Properties -> Line -> State -> State
finish { attributes, cols } x preceding line state =
    let
        -- What is left of a wide character whose first half was overwritten.
        finished =
            if x < cols && Line.width x line == 0 && not (Line.hasContent x line) then
                Line.clearCell x attributes line

            else
                line

        printed =
            State.updateScreen
                (\screen -> Screen.updateCursorLine (always finished) { screen | x = x })
                state
    in
    State.markCursorRow { printed | preceding = preceding }


{-| REP.
-}
repeatPrecedingCharacter : List Param -> State -> State
repeatPrecedingCharacter params state =
    let
        screen =
            State.screen state

        codes =
            Screen.cursorLine screen
                |> Line.text (screen.x - CharProperties.width state.preceding)
                |> Utf16.codePoints
    in
    if state.preceding == CharProperties.none then
        state

    else
        print (List.concat (List.repeat (Params.count params) codes)) state
