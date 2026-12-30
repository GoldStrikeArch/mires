module Buffer.Line exposing
    ( Cell
    , Line
    , Span
    , addCodepoint
    , cellOf
    , clearCell
    , combinedAt
    , clearRange
    , copyFrom
    , copyWithin
    , deleteCells
    , emptyCell
    , extendedAt
    , fill
    , fillProtected
    , hasContent
    , hasWidth
    , insertCells
    , isCombined
    , make
    , length
    , replaceCells
    , replaceUnprotected
    , resize
    , setCodepoint
    , setWrapped
    , text
    , trimmedLength
    , trimmedText
    , width
    )

{-| One row of cells. Combined text and extended attributes live beside the cells and are only
meaningful where a cell's flags say so.
-}

import Array exposing (Array)
import Bits
import Bitwise
import Buffer.Attributes as Attributes exposing (Attributes, Extended)
import Dict exposing (Dict)


type alias Line =
    { cells : Array Cell
    , combined : Dict Int String
    , extended : Dict Int Extended
    , isWrapped : Bool
    }


{-| Three words: code point and width, foreground, background.
-}
type alias Cell =
    { content : Int
    , fg : Int
    , bg : Int
    }



-- CELLS


codepointMask : Int
codepointMask =
    0x001FFFFF


combinedFlag : Int
combinedFlag =
    0x00200000


contentMask : Int
contentMask =
    0x003FFFFF


widthMask : Int
widthMask =
    0x00C00000


withWidth : Int -> Int -> Int
withWidth cellWidth codepoint =
    Bitwise.or codepoint (Bitwise.shiftLeftBy 22 cellWidth)


cellOf : Int -> Int -> { a | fg : Int, bg : Int } -> Cell
cellOf codepoint cellWidth attributes =
    { content = withWidth cellWidth codepoint, fg = attributes.fg, bg = attributes.bg }


emptyCell : { a | fg : Int, bg : Int } -> Cell
emptyCell =
    cellOf 0 1


{-| What is read outside of a line: a wide character cut off at the end of a line reports a trimmed
length one past the line, and the cursor may stand past the last column.
-}
noCell : Cell
noCell =
    { content = 0, fg = 0, bg = 0 }


isCombined : Cell -> Bool
isCombined cell =
    Bits.has combinedFlag cell.content


cellWidthOf : Cell -> Int
cellWidthOf cell =
    Bitwise.shiftRightZfBy 22 cell.content


isProtected : Cell -> Bool
isProtected cell =
    Bits.has Attributes.bg.protected cell.bg



-- READING


{-| A line of empty cells.
-}
make : Int -> Attributes -> Line
make cols attributes =
    { cells = Array.repeat cols (emptyCell attributes)
    , combined = Dict.empty
    , extended = Dict.empty
    , isWrapped = False
    }


length : Line -> Int
length line =
    Array.length line.cells


cellAt : Int -> Line -> Cell
cellAt index line =
    case Array.get index line.cells of
        Just cell ->
            cell

        Nothing ->
            noCell


width : Int -> Line -> Int
width index line =
    cellWidthOf (cellAt index line)


hasWidth : Int -> Line -> Bool
hasWidth index line =
    Bits.has widthMask (cellAt index line).content


hasContent : Int -> Line -> Bool
hasContent index line =
    Bits.has contentMask (cellAt index line).content


combinedAt : Int -> Line -> String
combinedAt index line =
    Dict.get index line.combined |> Maybe.withDefault ""


extendedAt : Int -> Line -> Extended
extendedAt index line =
    Dict.get index line.extended |> Maybe.withDefault Attributes.noExtended


{-| The text of a cell, empty for an empty cell.
-}
text : Int -> Line -> String
text index line =
    let
        cell =
            cellAt index line
    in
    if isCombined cell then
        combinedAt index line

    else
        case Bitwise.and codepointMask cell.content of
            0 ->
                ""

            codepoint ->
                stringOf codepoint


stringOf : Int -> String
stringOf codepoint =
    String.fromChar (Char.fromCode codepoint)


trimmedLength : Line -> Int
trimmedLength line =
    trimmedLengthFrom (length line - 1) line


trimmedLengthFrom : Int -> Line -> Int
trimmedLengthFrom index line =
    if index < 0 then
        0

    else if hasContent index line then
        index + width index line

    else
        trimmedLengthFrom (index - 1) line


{-| The text of the line up to its last cell with content.
-}
trimmedText : Line -> String
trimmedText line =
    let
        end =
            min (length line) (trimmedLength line)

        collect col trimmed =
            if col >= end then
                String.concat (List.reverse trimmed)

            else
                let
                    cell =
                        text col line
                in
                collect (col + max (width col line) 1)
                    ((if String.isEmpty cell then
                        " "

                      else
                        cell
                     )
                        :: trimmed
                    )
    in
    collect 0 []



-- WRITING


setWrapped : Bool -> Line -> Line
setWrapped isWrapped line =
    if line.isWrapped == isWrapped then
        line

    else
        { line | isWrapped = isWrapped }


{-| Writes outside of the line are dropped.
-}
setCodepoint : Int -> Int -> Int -> Attributes -> Line -> Line
setCodepoint index codepoint cellWidth attributes line =
    let
        cells =
            Array.set index (cellOf codepoint cellWidth attributes) line.cells
    in
    if Attributes.hasExtended attributes then
        { line | cells = cells, extended = Dict.insert index attributes.extended line.extended }

    else
        { line | cells = cells }


{-| Empties a cell.
-}
clearCell : Int -> Attributes -> Line -> Line
clearCell index attributes line =
    setCodepoint index 0 1 attributes line


{-| Stacks a combining character onto a cell. A width of 0 keeps the cell's width.
-}
addCodepoint : Int -> Int -> Int -> Line -> Line
addCodepoint index codepoint newWidth line =
    let
        cell =
            cellAt index line

        base =
            Bitwise.and codepointMask cell.content

        resized content =
            if newWidth == 0 then
                content

            else
                withWidth newWidth (Bits.clear widthMask content)

        stack previous content =
            { line
                | cells = Array.set index { cell | content = resized content } line.cells
                , combined = Dict.insert index (previous ++ stringOf codepoint) line.combined
            }
    in
    if isCombined cell then
        stack (combinedAt index line) cell.content

    else if base /= 0 then
        stack (stringOf base) (Bits.set combinedFlag (Bits.clear codepointMask cell.content))

    else
        { line | cells = Array.set index { cell | content = resized (withWidth 1 codepoint) } line.cells }


{-| Copies a cell with its text and extended attributes, where its flags announce them.
-}
moveCell : Int -> Int -> Line -> Line
moveCell from to line =
    let
        cell =
            cellAt from line
    in
    { line
        | cells = Array.set to cell line.cells
        , combined =
            if isCombined cell then
                Dict.insert to (combinedAt from line) line.combined

            else
                line.combined
        , extended =
            if Attributes.hasExtended cell then
                Dict.insert to (extendedAt from line) line.extended

            else
                line.extended
    }


{-| Calls a function with every index from `start` up to, but not including, `end`.
-}
eachUp : Int -> Int -> (Int -> Line -> Line) -> Line -> Line
eachUp start end change line =
    if start >= end then
        line

    else
        eachUp (start + 1) end change (change start line)


{-| The same from the last index to the first.
-}
eachDown : Int -> Int -> (Int -> Line -> Line) -> Line -> Line
eachDown start end change line =
    if start >= end then
        line

    else
        eachDown start (end - 1) change (change (end - 1) line)


clearRange : Int -> Int -> Attributes -> Line -> Line
clearRange start end attributes =
    eachUp start end (\index -> clearCell index attributes)


when : Bool -> (Line -> Line) -> Line -> Line
when condition change line =
    if condition then
        change line

    else
        line


insertCells : Int -> Int -> Attributes -> Line -> Line
insertCells col count attributes line =
    let
        cols =
            length line

        at =
            modBy cols col

        insert =
            if count < cols - at then
                eachDown at (cols - count) (\index -> moveCell index (index + count))
                    >> clearRange at (at + count) attributes

            else
                clearRange at cols attributes

        clearCut changed =
            when (width (cols - 1) changed == 2) (clearCell (cols - 1) attributes) changed
    in
    line
        |> when (at > 0 && width (at - 1) line == 2) (clearCell (at - 1) attributes)
        |> insert
        |> clearCut


deleteCells : Int -> Int -> Attributes -> Line -> Line
deleteCells col count attributes line =
    let
        cols =
            length line

        at =
            modBy cols col

        delete =
            if count < cols - at then
                eachUp at (cols - count) (\index -> moveCell (index + count) index)
                    >> clearRange (cols - count) cols attributes

            else
                clearRange at cols attributes

        clearCutBefore changed =
            when (at > 0 && width (at - 1) changed == 2) (clearCell (at - 1) attributes) changed

        clearCutAt changed =
            when (width at changed == 0 && not (hasContent at changed)) (clearCell at attributes) changed
    in
    line |> delete |> clearCutBefore |> clearCutAt


{-| Replaces cells and the halves of wide characters that the range cuts.
-}
replaceCells : Int -> Int -> Attributes -> Line -> Line
replaceCells =
    replaceIf (always True)


{-| Leaves cells alone that DECSCA protects.
-}
replaceUnprotected : Int -> Int -> Attributes -> Line -> Line
replaceUnprotected =
    replaceIf (not << isProtected)


replaceIf : (Cell -> Bool) -> Int -> Int -> Attributes -> Line -> Line
replaceIf isOpen start end attributes line =
    let
        replace index changed =
            when (isOpen (cellAt index changed)) (clearCell index attributes) changed

        clearIfWide index neighbour changed =
            when (width index changed == 2 && isOpen (cellAt neighbour changed))
                (clearCell neighbour attributes)
                changed
    in
    line
        |> when (start > 0) (clearIfWide (start - 1) (start - 1))
        |> when (end < length line) (clearIfWide (end - 1) end)
        |> eachUp start (min end (length line)) replace


fill : Cell -> Line -> Line
fill cell line =
    { line
        | cells = Array.repeat (length line) cell
        , combined = Dict.empty
        , extended = Dict.empty
    }


fillProtected : Cell -> Line -> Line
fillProtected cell line =
    { line
        | cells =
            Array.map
                (\old ->
                    if isProtected old then
                        old

                    else
                        cell
                )
                line.cells
    }


{-| New cells are empty and have no attributes.
-}
resize : Int -> Line -> Line
resize cols line =
    let
        oldLength =
            length line

        isLeft index _ =
            index < cols
    in
    if cols > oldLength then
        { line | cells = Array.append line.cells (Array.repeat (cols - oldLength) (emptyCell Attributes.default)) }

    else if cols < oldLength then
        { line
            | cells = Array.slice 0 cols line.cells
            , combined = Dict.filter isLeft line.combined
            , extended = Dict.filter isLeft line.extended
        }

    else
        line



-- COPYING BETWEEN LINES


type alias Span =
    { from : Int
    , to : Int
    , count : Int
    }


{-| Copies cells of another line, and all of its combined text from `from` on.
-}
copyFrom : Line -> Span -> Line -> Line
copyFrom source { from, to, count } target =
    copyCells source from to (from + count) target
        |> copyCombined from to (Dict.keys source.combined) (always source)


copyCells : Line -> Int -> Int -> Int -> Line -> Line
copyCells source from to end target =
    if from >= end then
        target

    else
        copyCells source (from + 1) (to + 1) end (copyCell source from to target)


copyCell : Line -> Int -> Int -> Line -> Line
copyCell source from to target =
    let
        cell =
            cellAt from source

        cells =
            Array.set to cell target.cells
    in
    if Attributes.hasExtended cell then
        { target | cells = cells, extended = Dict.insert to (extendedAt from source) target.extended }

    else
        { target | cells = cells }


{-| Copies cells within one line. The ranges may overlap: cells are read before they are overwritten,
but combined text may not be.
-}
copyWithin : Span -> Line -> Line
copyWithin { from, to, count } line =
    copyCells line from to (from + count) line
        |> copyCombined from to (Dict.keys line.combined) identity


copyCombined : Int -> Int -> List Int -> (Line -> Line) -> Line -> Line
copyCombined from to indexes sourceOf target =
    case indexes of
        [] ->
            target

        index :: rest ->
            if index < from then
                copyCombined from to rest sourceOf target

            else
                copyCombined from
                    to
                    rest
                    sourceOf
                    { target | combined = Dict.insert (index - from + to) (combinedAt index (sourceOf target)) target.combined }
