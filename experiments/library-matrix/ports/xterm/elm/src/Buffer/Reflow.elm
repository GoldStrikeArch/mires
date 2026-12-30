module Buffer.Reflow exposing (Insertion, insertLines, removeLines, unwrapLines, wrapGroup)

{-| Rewrapping of wrapped lines when the width changes. A group is a line and the wrapped lines below
it.
-}

import Array exposing (Array)
import Buffer.Attributes as Attributes
import Buffer.CircularList as CircularList exposing (Change(..), CircularList)
import Buffer.Line as Line exposing (Line)


type alias Group =
    Array Line


type alias Range =
    { start : Int
    , count : Int
    }


type alias Insertion =
    { start : Int
    , lines : List Line
    }


emptyLine : Line
emptyLine =
    Line.make 0 Attributes.default


lineAt : Int -> Group -> Line
lineAt index group =
    Array.get index group |> Maybe.withDefault emptyLine


updateLine : Int -> (Line -> Line) -> Group -> Group
updateLine index change group =
    Array.set index (change (lineAt index group)) group


{-| Copies cells between two lines, which may be the same.
-}
copyCells : Int -> Int -> Line.Span -> Group -> Group
copyCells from into span group =
    if from == into then
        updateLine into (Line.copyWithin span) group

    else
        updateLine into (Line.copyFrom (lineAt from group) span) group


{-| The length of a line of a group, without the empty last cell that a wide character leaves when it
wraps.
-}
wrappedLength : Int -> Int -> Group -> Int
wrappedLength cols index group =
    let
        line =
            lineAt index group

        endsEmpty =
            not (Line.hasContent (cols - 1) line) && Line.width (cols - 1) line == 1
    in
    case Array.get (index + 1) group of
        Nothing ->
            Line.trimmedLength line

        Just next ->
            if endsEmpty && Line.width 0 next == 2 then
                cols - 1

            else
                cols



-- WIDER


type alias Position =
    { line : Int
    , col : Int
    }


{-| Moves cells up within every group and returns the lines that are left empty.
-}
unwrapLines :
    { oldCols : Int, newCols : Int, cursorRow : Int, reflowCursorLine : Bool }
    -> CircularList Line
    -> ( CircularList Line, List Range )
unwrapLines options lines =
    unwrapFrom options 0 lines []


unwrapFrom :
    { oldCols : Int, newCols : Int, cursorRow : Int, reflowCursorLine : Bool }
    -> Int
    -> CircularList Line
    -> List Range
    -> ( CircularList Line, List Range )
unwrapFrom options y lines toRemove =
    if y >= lines.length - 1 then
        ( lines, List.reverse toRemove )

    else
        let
            end =
                endOfGroup (y + 1) lines

            hasCursor =
                options.cursorRow >= y && options.cursorRow < end
        in
        if end - y == 1 || (hasCursor && not options.reflowCursorLine) then
            unwrapFrom options end lines toRemove

        else
            let
                ( group, count ) =
                    unwrapGroup options.oldCols options.newCols (groupAt y (end - y) lines)
            in
            unwrapFrom options
                end
                (setAll y (Array.toList group) lines)
                (if count > 0 then
                    { start = end - count, count = count } :: toRemove

                 else
                    toRemove
                )


endOfGroup : Int -> CircularList Line -> Int
endOfGroup y lines =
    case CircularList.get y lines of
        Just line ->
            if y < lines.length && line.isWrapped then
                endOfGroup (y + 1) lines

            else
                y

        Nothing ->
            y


groupAt : Int -> Int -> CircularList Line -> Group
groupAt start count lines =
    Array.initialize count (\i -> CircularList.get (start + i) lines |> Maybe.withDefault emptyLine)


setAll : Int -> List Line -> CircularList Line -> CircularList Line
setAll start group lines =
    case group of
        [] ->
            lines

        line :: rest ->
            setAll (start + 1) rest (CircularList.set start line lines)


{-| Also returns how many lines at the end of the group are left empty.
-}
unwrapGroup : Int -> Int -> Group -> ( Group, Int )
unwrapGroup oldCols newCols group =
    let
        ( unwrapped, end ) =
            moveUp oldCols newCols { line = 1, col = 0 } { line = 0, col = wrappedLength oldCols 0 group } group

        cleared =
            updateLine end.line (Line.replaceCells end.col newCols Attributes.default) unwrapped

        lastUsed index =
            if index > 0 && (index > end.line || Line.trimmedLength (lineAt index cleared) == 0) then
                lastUsed (index - 1)

            else
                index

        last =
            Array.length group - 1
    in
    ( cleared, last - lastUsed last )


moveUp : Int -> Int -> Position -> Position -> Group -> ( Group, Position )
moveUp oldCols newCols from into group =
    if from.line >= Array.length group then
        ( group, into )

    else
        let
            fromLength =
                wrappedLength oldCols from.line group

            count =
                min (fromLength - from.col) (newCols - into.col)

            moved =
                copyCells from.line into.line { from = from.col, to = into.col, count = count } group

            nextFrom =
                if from.col + count == fromLength then
                    { line = from.line + 1, col = 0 }

                else
                    { line = from.line, col = from.col + count }

            nextInto =
                if into.col + count == newCols then
                    { line = into.line + 1, col = 0 }

                else
                    { line = into.line, col = into.col + count }

            above =
                nextInto.line - 1
        in
        if nextInto.col == 0 && above >= 0 && Line.width (newCols - 1) (lineAt above moved) == 2 then
            -- A wide character must not be cut at the end of the line above.
            moved
                |> copyCells above nextInto.line { from = newCols - 1, to = 0, count = 1 }
                |> updateLine above (Line.clearCell (newCols - 1) Attributes.default)
                |> moveUp oldCols newCols nextFrom { nextInto | col = 1 }

        else
            moveUp oldCols newCols nextFrom nextInto moved


{-| Takes the emptied lines out in one pass.
-}
removeLines : List Range -> CircularList Line -> ( CircularList Line, List Change )
removeLines ranges lines =
    removeFrom 0 0 ranges [] lines


removeFrom : Int -> Int -> List Range -> List Change -> CircularList Line -> ( CircularList Line, List Change )
removeFrom index removed ranges changes lines =
    case ranges of
        { start, count } :: rest ->
            if start == index then
                removeFrom (start + count) (removed + count) rest (Delete (start - removed) count :: changes) lines

            else
                removeFrom (index + 1) removed ranges changes (keepLine index removed lines)

        [] ->
            if index < lines.length then
                removeFrom (index + 1) removed ranges changes (keepLine index removed lines)

            else
                ( CircularList.setLength (lines.length - removed) lines, List.reverse changes )


{-| Moves a line up by the number of removed ones.
-}
keepLine : Int -> Int -> CircularList Line -> CircularList Line
keepLine index removed lines =
    case CircularList.get index lines of
        Just line ->
            CircularList.set (index - removed) line lines

        Nothing ->
            lines



-- NARROWER


{-| The line lengths of a group at a smaller width. A line is one cell shorter if a wide character
would be cut.
-}
narrowerLengths : Int -> Int -> Group -> Array Int
narrowerLengths oldCols newCols group =
    let
        oldLengths =
            Array.indexedMap (\index _ -> wrappedLength oldCols index group) group

        needed =
            Array.foldl (+) 0 oldLengths

        lengthAt index =
            Array.get index oldLengths |> Maybe.withDefault 0

        -- `col` is where the new line would end, in the old line `line`.
        collect line col available lengths =
            if available >= needed then
                Array.fromList (List.reverse lengths)

            else if needed - available < newCols then
                collect line col needed (needed - available :: lengths)

            else
                let
                    isPastEnd =
                        col + newCols > lengthAt line

                    endLine =
                        if isPastEnd then
                            line + 1

                        else
                            line

                    endCol =
                        if isPastEnd then
                            col + newCols - lengthAt line

                        else
                            col + newCols
                in
                if Line.width (endCol - 1) (lineAt endLine group) == 2 then
                    collect endLine (endCol - 1) (available + newCols - 1) (newCols - 1 :: lengths)

                else
                    collect endLine endCol (available + newCols) (newCols :: lengths)
    in
    collect 0 0 0 []


{-| Rewraps the group of `oldCount` lines from `start` on to a smaller width. Also returns the lines it
needs in addition and how many those are; -1 if a line of empty cells needs none at all.
-}
wrapGroup :
    Int
    -> Int
    -> Int
    -> Int
    -> CircularList Line
    -> { lines : CircularList Line, added : List Line, linesToAdd : Int }
wrapGroup oldCols newCols start oldCount lines =
    let
        group =
            groupAt start oldCount lines

        lengths =
            narrowerLengths oldCols newCols group

        linesToAdd =
            Array.length lengths - oldCount

        addedLine =
            Line.make newCols Attributes.default |> Line.setWrapped True

        intoLine =
            Array.length lengths - 1

        wrapped =
            Array.append group (Array.repeat linesToAdd addedLine)
                |> moveDown oldCols
                    lengths
                    { line = oldCount - 1, col = Line.trimmedLength (lineAt (oldCount - 1) group) }
                    { line = intoLine, col = lengthOf intoLine lengths }

        -- A wide character that moved to the next line leaves an empty cell.
        clearEnd index line =
            case Array.get index lengths of
                Just length ->
                    if length < newCols then
                        Line.clearCell length Attributes.default line

                    else
                        line

                Nothing ->
                    line

        cleared =
            Array.toList (Array.indexedMap clearEnd wrapped)
    in
    { lines = setAll start (List.take oldCount cleared) lines
    , added = List.drop oldCount cleared
    , linesToAdd = linesToAdd
    }


lengthOf : Int -> Array Int -> Int
lengthOf index lengths =
    Array.get index lengths |> Maybe.withDefault 0


{-| Backwards, because the cells move down within the same lines.
-}
moveDown : Int -> Array Int -> Position -> Position -> Group -> Group
moveDown oldCols lengths from into group =
    if from.line < 0 || into.line < 0 then
        group

    else
        let
            count =
                min from.col into.col

            fromCol =
                from.col - count

            intoCol =
                into.col - count

            moved =
                copyCells from.line into.line { from = fromCol, to = intoCol, count = count } group

            nextInto =
                if intoCol == 0 then
                    { line = into.line - 1, col = lengthOf (into.line - 1) lengths }

                else
                    { line = into.line, col = intoCol }

            nextFrom =
                if fromCol == 0 then
                    { line = from.line - 1
                    , col = wrappedLength oldCols (max (from.line - 1) 0) moved
                    }

                else
                    { line = from.line, col = fromCol }
        in
        moveDown oldCols lengths nextFrom nextInto moved


{-| Puts the added lines into the list in one pass, dropping lines at the start that do not fit.
`insertions` start with the last one.
-}
insertLines : List Insertion -> Int -> CircularList Line -> ( CircularList Line, List Change )
insertLines insertions inserted lines =
    let
        length =
            min (CircularList.maxLength lines) (lines.length + inserted)

        overflow =
            lines.length + inserted - length

        ( filled, changes ) =
            placeLines lines (length - 1) (lines.length - 1) 0 insertions [] (CircularList.setLength length lines)
    in
    ( filled
    , if overflow > 0 then
        insertRanges changes ++ [ Trim overflow ]

      else
        insertRanges changes
    )


placeLines :
    CircularList Line
    -> Int
    -> Int
    -> Int
    -> List Insertion
    -> List Range
    -> CircularList Line
    -> ( CircularList Line, List Range )
placeLines originals index original inserted insertions changes lines =
    let
        placeOriginal () =
            case CircularList.get original originals of
                Just line ->
                    if original >= 0 then
                        CircularList.set index line lines

                    else
                        lines

                Nothing ->
                    lines
    in
    if index < 0 then
        ( lines, changes )

    else
        case insertions of
            insertion :: rest ->
                if insertion.start > original + inserted then
                    let
                        count =
                            List.length insertion.lines
                    in
                    placeLines originals
                        (index - count)
                        original
                        (inserted + count)
                        rest
                        ({ start = original + 1, count = count } :: changes)
                        (setAllUnchecked (index - count + 1) insertion.lines lines)

                else
                    placeLines originals (index - 1) (original - 1) inserted insertions changes (placeOriginal ())

            [] ->
                placeLines originals (index - 1) (original - 1) inserted insertions changes (placeOriginal ())


setAllUnchecked : Int -> List Line -> CircularList Line -> CircularList Line
setAllUnchecked start added lines =
    case added of
        [] ->
            lines

        line :: rest ->
            setAllUnchecked (start + 1) rest (CircularList.setUnchecked start line lines)


{-| The changes that insert one range after the other.
-}
insertRanges : List Range -> List Change
insertRanges ranges =
    let
        insertRange { start, count } ( inserted, changes ) =
            ( inserted + count, Insert (start + inserted) count :: changes )
    in
    List.foldl insertRange ( 0, [] ) ranges |> Tuple.second |> List.reverse
