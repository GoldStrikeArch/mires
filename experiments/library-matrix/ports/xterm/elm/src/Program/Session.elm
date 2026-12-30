module Program.Session exposing (Session, finish, make, resize, writeBytes, writeUnits)

{-| The terminal under test and the running record of what it did.
-}

import Array
import Buffer.Attributes as Attributes
import Buffer.CircularList as CircularList exposing (CircularList)
import Buffer.Line as Line exposing (Cell, Line)
import Buffer.Links as Links
import Buffer.Screen exposing (Options, Screen)
import Buffer.Screens as Screens
import Input.State as State exposing (State)
import Program.Record as Record exposing (Record)
import Set
import Terminal exposing (Terminal)


type alias Session =
    { terminal : Terminal
    , hash : Record
    , writes : Int
    , bytes : Int
    , resizes : Int
    , replyCount : Int

    -- The newest first.
    , replies : List String
    }


make : Options -> { cols : Int, rows : Int } -> Session
make options size =
    { terminal = Terminal.make options size
    , hash = Record.start
    , writes = 0
    , bytes = 0
    , resizes = 0
    , replyCount = 0
    , replies = []
    }


writeUnits : List Int -> Session -> Session
writeUnits units session =
    recordWrite (List.length units) (Terminal.writeUnits units session.terminal) session


writeBytes : List Int -> Session -> Session
writeBytes bytes session =
    recordWrite (List.length bytes) (Terminal.writeBytes bytes session.terminal) session


{-| The terminal keeps its replies until they are taken here.
-}
recordWrite : Int -> Terminal -> Session -> Session
recordWrite length ({ state } as terminal) session =
    let
        screen =
            State.screen state

        hash =
            List.foldr Record.addText session.hash state.replies
                |> Record.addAll
                    [ screen.x
                    , screen.y
                    , screen.ybase
                    , screen.ydisp
                    , screen.lines.length
                    , state.dirtyRows.start
                    , state.dirtyRows.end
                    ]
    in
    { terminal = { terminal | state = { state | replies = [] } }
    , hash = hash
    , writes = session.writes + 1
    , bytes = session.bytes + length
    , resizes = session.resizes
    , replyCount = session.replyCount + List.length state.replies
    , replies = state.replies ++ session.replies
    }


resize : { cols : Int, rows : Int } -> Session -> Session
resize size session =
    let
        terminal =
            Terminal.resize size session.terminal

        screen =
            State.screen terminal.state
    in
    { session
        | terminal = terminal
        , resizes = session.resizes + 1
        , hash =
            session.hash
                |> Record.add screen.x
                |> Record.add screen.y
                |> addLines screen.lines screen.ybase (screen.ybase + terminal.state.screens.rows)
    }


{-| Adds everything that is left to compare and returns the hash.
-}
finish : Session -> Record
finish { terminal, hash } =
    let
        { screens, attributes } =
            terminal.state

        addLink ( id, uri, rows ) =
            Record.add id >> Record.addText uri >> Record.addAll rows
    in
    hash
        |> addScreen screens.cols screens.normal
        |> addScreen screens.cols screens.alternate
        |> Record.add attributes.fg
        |> Record.add attributes.bg
        |> (\added -> List.foldl addLink added (Screens.links screens))


addScreen : Int -> Screen -> Record -> Record
addScreen cols screen hash =
    hash
        |> Record.addAll
            [ screen.x
            , screen.y
            , screen.ybase
            , screen.ydisp
            , screen.scrollTop
            , screen.scrollBottom
            , screen.saved.x
            , screen.saved.y
            ]
        |> (\added -> List.foldl (\x -> Record.addBool (Set.member x screen.tabs)) added (List.range 0 (cols - 1)))
        |> Record.add (Links.count screen.markers)
        |> Record.add screen.lines.length
        |> addLines screen.lines 0 screen.lines.length


addLines : CircularList Line -> Int -> Int -> Record -> Record
addLines lines index end hash =
    if index >= end then
        hash

    else
        addLines lines
            (index + 1)
            end
            (if index >= lines.length then
                -- Some resizes leave fewer lines than the viewport needs (CONTRACT.md).
                Record.add -1 hash

             else
                case CircularList.get index lines of
                    Just line ->
                        addLine line hash

                    Nothing ->
                        hash
            )


addLine : Line -> Record -> Record
addLine line hash =
    hash
        |> Record.addBool line.isWrapped
        |> Record.add (Line.length line)
        |> (\added -> Array.foldl (addCell line) ( 0, added ) line.cells)
        |> Tuple.second


addCell : Line -> Cell -> ( Int, Record ) -> ( Int, Record )
addCell line cell ( x, hash ) =
    ( x + 1
    , hash
        |> Record.add cell.content
        |> Record.add cell.fg
        |> Record.add cell.bg
        |> (if Line.isCombined cell then
                Record.addText (Line.combinedAt x line)

            else
                identity
           )
        |> (if Attributes.hasExtended cell then
                addExtended (Line.extendedAt x line)

            else
                identity
           )
    )


addExtended : Attributes.Extended -> Record -> Record
addExtended extended =
    Record.add (Attributes.packed extended) >> Record.add extended.urlId
