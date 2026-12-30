module Buffer.Screen exposing
    ( Options
    , SavedCursor
    , Screen
    , addMarker
    , change
    , clear
    , cursorLine
    , extendTabStops
    , fillRows
    , make
    , nextStop
    , previousStop
    , resize
    , row
    , updateCursorLine
    , updateLine
    )

{-| One screen with its scrollback: the `Buffer` of the original.
-}

import Buffer.Attributes as Attributes exposing (Attributes)
import Buffer.Charset exposing (Charset)
import Buffer.CircularList as CircularList exposing (Change, CircularList)
import Buffer.Line as Line exposing (Line)
import Buffer.Links as Links exposing (Markers)
import Buffer.Reflow as Reflow exposing (Insertion)
import Set exposing (Set)


type alias Options =
    { scrollback : Int
    , reflowCursorLine : Bool
    }


type alias Screen =
    { hasScrollback : Bool
    , lines : CircularList Line

    -- The rows of links, as indexes into `lines`.
    , markers : Markers

    -- First row of the viewport and first row of the screen.
    , ydisp : Int
    , ybase : Int

    -- The cursor, relative to the screen. `x` is one past the last column before a wrap.
    , x : Int
    , y : Int
    , scrollTop : Int
    , scrollBottom : Int
    , tabs : Set Int
    , saved : SavedCursor
    }


{-| What DECSC saves.
-}
type alias SavedCursor =
    { x : Int
    , y : Int
    , fg : Int
    , bg : Int
    , charset : Maybe Charset
    }


type alias Size =
    { cols : Int
    , rows : Int
    }


maxLines : Options -> Bool -> Int -> Int
maxLines options hasScrollback rows =
    if hasScrollback then
        rows + options.scrollback

    else
        rows


make : Options -> Bool -> Size -> Screen
make options hasScrollback { cols, rows } =
    { hasScrollback = hasScrollback
    , lines = CircularList.make (maxLines options hasScrollback rows)
    , markers = Links.noMarkers
    , ydisp = 0
    , ybase = 0
    , x = 0
    , y = 0
    , scrollTop = 0
    , scrollBottom = rows - 1
    , tabs = addTabStops 0 cols Set.empty
    , saved = { x = 0, y = 0, fg = 0, bg = 0, charset = Nothing }
    }


{-| Leaves what DECSC saved.
-}
clear : Options -> Size -> Screen -> Screen
clear options size screen =
    let
        cleared =
            make options screen.hasScrollback size
    in
    { cleared | saved = screen.saved }



-- LINES


{-| Index in `lines` of the cursor's row.
-}
row : Screen -> Int
row screen =
    screen.ybase + screen.y


cursorLine : Screen -> Line
cursorLine screen =
    CircularList.get (row screen) screen.lines
        |> Maybe.withDefault (Line.make 0 Attributes.default)


updateLine : Int -> (Line -> Line) -> Screen -> Screen
updateLine index update screen =
    { screen | lines = CircularList.update index update screen.lines }


updateCursorLine : (Line -> Line) -> Screen -> Screen
updateCursorLine update screen =
    updateLine (row screen) update screen


{-| Changes the list, and the markers with it.
-}
change : (CircularList Line -> ( CircularList Line, List Change )) -> Screen -> Screen
change changeLines screen =
    let
        ( lines, changes ) =
            changeLines screen.lines
    in
    if List.isEmpty changes || Links.isEmpty screen.markers then
        { screen | lines = lines }

    else
        { screen | lines = lines, markers = List.foldl Links.follow screen.markers changes }


addMarker : Int -> String -> Screen -> Screen
addMarker id uri screen =
    { screen | markers = Links.addRow id uri (row screen) screen.markers }


push : Line -> Screen -> Screen
push line =
    change (CircularList.push line)


pop : Screen -> Screen
pop screen =
    { screen | lines = CircularList.pop screen.lines }


repeat : Int -> (a -> a) -> a -> a
repeat count update value =
    if count <= 0 then
        value

    else
        repeat (count - 1) update (update value)


fillRows : Size -> Attributes -> Screen -> Screen
fillRows { cols, rows } attributes screen =
    if screen.lines.length == 0 then
        repeat rows (push (Line.make cols attributes)) screen

    else
        screen



-- RESIZING


resize : Options -> Size -> Size -> Screen -> Screen
resize options old new screen =
    let
        maxLength =
            maxLines options screen.hasScrollback new.rows

        setMaxLength changed =
            { changed | lines = CircularList.setMaxLength maxLength changed.lines }

        grow changed =
            if maxLength > CircularList.maxLength changed.lines then
                setMaxLength changed

            else
                changed

        shrink changed =
            if maxLength < CircularList.maxLength changed.lines then
                setMaxLength (dropExcess (changed.lines.length - maxLength) changed)

            else
                changed

        resizeCells changed =
            if old.cols < new.cols then
                resizeLines new.cols changed

            else
                changed

        moveCursor addToY changed =
            let
                { saved } =
                    changed
            in
            { changed
                | x = min changed.x (new.cols - 1)
                , y = min changed.y (new.rows - 1) + addToY
                , saved = { saved | x = min saved.x (new.cols - 1) }
                , scrollTop = 0
            }

        resizeFilled changed =
            let
                ( resized, addToY ) =
                    resizeRows old new (resizeCells changed)
            in
            resized |> shrink |> moveCursor addToY
    in
    screen
        |> grow
        |> (if screen.lines.length > 0 then
                resizeFilled

            else
                identity
           )
        |> (\changed -> { changed | scrollBottom = new.rows - 1 })
        |> (if screen.hasScrollback then
                reflow options old new

            else
                identity
           )


resizeLines : Int -> Screen -> Screen
resizeLines cols screen =
    let
        resizeFrom index lines =
            if index >= lines.length then
                lines

            else
                resizeFrom (index + 1) (CircularList.update index (Line.resize cols) lines)
    in
    { screen | lines = resizeFrom 0 screen.lines }


{-| Drops lines at the start.
-}
dropExcess : Int -> Screen -> Screen
dropExcess excess screen =
    let
        { saved } =
            screen
    in
    if excess > 0 then
        change (CircularList.trimStart excess)
            { screen
                | ybase = max (screen.ybase - excess) 0
                , ydisp = max (screen.ydisp - excess) 0
                , saved = { saved | y = max (saved.y - excess) 0 }
            }

    else
        screen


{-| Adds or removes rows. Also returns how far the cursor moves down for it.
-}
resizeRows : Size -> Size -> Screen -> ( Screen, Int )
resizeRows old new screen =
    ( screen, 0 )
        |> repeat (new.rows - old.rows) (addRow new)
        |> repeat (old.rows - new.rows) (Tuple.mapFirst (removeRow new))


addRow : Size -> ( Screen, Int ) -> ( Screen, Int )
addRow new ( screen, addToY ) =
    if screen.lines.length >= new.rows + screen.ybase then
        ( screen, addToY )

    else if screen.ybase > 0 && screen.lines.length <= row screen + addToY + 1 then
        -- There is scrollback and nothing below the cursor: scroll up.
        ( { screen | ybase = screen.ybase - 1, ydisp = max (screen.ydisp - 1) 0 }, addToY + 1 )

    else
        ( push (Line.make new.cols Attributes.default) screen, addToY )


removeRow : Size -> Screen -> Screen
removeRow new screen =
    if screen.lines.length <= new.rows + screen.ybase then
        screen

    else if screen.lines.length > row screen + 1 then
        -- A line below the cursor.
        pop screen

    else
        { screen | ybase = screen.ybase + 1, ydisp = screen.ydisp + 1 }



-- REFLOW


reflow : Options -> Size -> Size -> Screen -> Screen
reflow options old new screen =
    if new.cols > old.cols then
        reflowLarger options old new screen

    else if new.cols < old.cols then
        reflowSmaller options old new screen
            |> resizeLines new.cols

    else
        screen


reflowLarger : Options -> Size -> Size -> Screen -> Screen
reflowLarger options old new screen =
    let
        ( unwrapped, toRemove ) =
            Reflow.unwrapLines
                { oldCols = old.cols
                , newCols = new.cols
                , cursorRow = row screen
                , reflowCursorLine = options.reflowCursorLine
                }
                screen.lines

        removed =
            List.sum (List.map .count toRemove)

        moveSaved changed =
            let
                { saved } =
                    changed
            in
            { changed | saved = { saved | y = max (saved.y - removed) 0 } }
    in
    if List.isEmpty toRemove then
        { screen | lines = unwrapped }

    else
        { screen | lines = unwrapped }
            |> change (Reflow.removeLines toRemove)
            |> repeat removed (moveViewportUp new)
            |> moveSaved


{-| Follows one removed line.
-}
moveViewportUp : Size -> Screen -> Screen
moveViewportUp new screen =
    if screen.ybase == 0 then
        { screen | y = max (screen.y - 1) 0 }
            |> (if screen.lines.length < new.rows then
                    push (Line.make new.cols Attributes.default)

                else
                    identity
               )

    else
        { screen
            | ybase = screen.ybase - 1
            , ydisp =
                if screen.ydisp == screen.ybase then
                    screen.ydisp - 1

                else
                    screen.ydisp
        }


{-| Makes room on the screen for one of the `inserted` lines.
-}
moveViewportDown : Size -> Int -> Screen -> Screen
moveViewportDown new inserted screen =
    if screen.ybase > 0 then
        if screen.ybase < min (CircularList.maxLength screen.lines) (screen.lines.length + inserted) - new.rows then
            { screen
                | ybase = screen.ybase + 1
                , ydisp =
                    if screen.ybase == screen.ydisp then
                        screen.ydisp + 1

                    else
                        screen.ydisp
            }

        else
            screen

    else if screen.y < new.rows - 1 then
        pop { screen | y = screen.y + 1 }

    else
        { screen | ybase = screen.ybase + 1, ydisp = screen.ydisp + 1 }


{-| Backwards, because lines at the start may be trimmed.
-}
reflowSmaller : Options -> Size -> Size -> Screen -> Screen
reflowSmaller options old new screen =
    let
        ( wrapped, insertions, inserted ) =
            wrapBefore options old new screen.lines.length [] 0 screen
    in
    if List.isEmpty insertions then
        wrapped

    else
        change (Reflow.insertLines (List.reverse insertions) inserted) wrapped


wrapBefore : Options -> Size -> Size -> Int -> List Insertion -> Int -> Screen -> ( Screen, List Insertion, Int )
wrapBefore options old new end insertions inserted screen =
    if end <= 0 then
        ( screen, insertions, inserted )

    else if not (needsWrap new.cols (end - 1) screen.lines) then
        wrapBefore options old new (end - 1) insertions inserted screen

    else
        let
            start =
                startOfGroup (end - 1) screen.lines
        in
        if row screen >= start && row screen < end && not options.reflowCursorLine then
            wrapBefore options old new start insertions inserted screen

        else
            let
                { lines, added, linesToAdd } =
                    Reflow.wrapGroup old.cols new.cols start (end - start) screen.lines

                filled =
                    if screen.ybase == 0 && screen.y /= screen.lines.length - 1 then
                        screen.y

                    else
                        screen.lines.length

                trimmed =
                    max 0 (filled - CircularList.maxLength screen.lines + linesToAdd)

                insertedAfter =
                    inserted + max linesToAdd 0
            in
            wrapBefore options
                old
                new
                start
                (if linesToAdd > 0 then
                    { start = end + inserted, lines = added } :: insertions

                 else
                    insertions
                )
                insertedAfter
                ({ screen | lines = lines }
                    |> repeat (linesToAdd - trimmed) (moveViewportDown new insertedAfter)
                    |> moveSavedDown new linesToAdd
                )


moveSavedDown : Size -> Int -> Screen -> Screen
moveSavedDown new linesToAdd screen =
    let
        { saved } =
            screen
    in
    { screen | saved = { saved | y = min (saved.y + linesToAdd) (screen.ybase + new.rows - 1) } }


needsWrap : Int -> Int -> CircularList Line -> Bool
needsWrap cols index lines =
    case CircularList.get index lines of
        Just line ->
            line.isWrapped || Line.trimmedLength line > cols

        Nothing ->
            False


startOfGroup : Int -> CircularList Line -> Int
startOfGroup index lines =
    case CircularList.get index lines of
        Just line ->
            if index > 0 && line.isWrapped then
                startOfGroup (index - 1) lines

            else
                index

        Nothing ->
            index



-- TAB STOPS


addTabStops : Int -> Int -> Set Int -> Set Int
addTabStops col cols tabs =
    if col < cols then
        addTabStops (col + 8) cols (Set.insert col tabs)

    else
        tabs


previousStop : Int -> Int -> Screen -> Int
previousStop cols from screen =
    clamp 0 (cols - 1) (searchStop -1 (\col -> col <= 0) (from - 1) screen.tabs)


nextStop : Int -> Int -> Screen -> Int
nextStop cols from screen =
    clamp 0 (cols - 1) (searchStop 1 (\col -> col >= cols) (from + 1) screen.tabs)


searchStop : Int -> (Int -> Bool) -> Int -> Set Int -> Int
searchStop step isEnd col tabs =
    if Set.member col tabs || isEnd col then
        col

    else
        searchStop step isEnd (col + step) tabs


{-| Continues the tab stops after a resize from the last one before the new width.
-}
extendTabStops : Int -> Screen -> Screen
extendTabStops cols screen =
    let
        from =
            if Set.member cols screen.tabs then
                cols

            else
                previousStop cols cols screen
    in
    { screen | tabs = addTabStops from cols screen.tabs }
