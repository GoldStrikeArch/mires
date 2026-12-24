module Markers exposing (Search(..), find, update)

{-| The search markers of AbstractType.js: up to 80 remembered positions per list, by which an index
is found without walking from the start.
-}

import Model exposing (..)


{-| The marker for an index and the document with it, or no marker.
-}
type Search
    = At Marker Doc
    | NoMarker


maxSearchMarker : Int
maxSearchMarker =
    80


{-| The marker that is closest to `index`. Of two that are equally close upstream takes the later one,
which comes first here.
-}
closest : Int -> List Marker -> Marker -> Marker
closest index markers best =
    case markers of
        marker :: rest ->
            closest index
                rest
                (if abs (index - marker.index) - abs (index - best.index) < 0 then
                    marker

                 else
                    best
                )

        [] ->
            best


oldest : List Marker -> Marker -> Marker
oldest markers best =
    case markers of
        marker :: rest ->
            oldest rest
                (if marker.timestamp - best.timestamp < 0 then
                    marker

                 else
                    best
                )

        [] ->
            best


{-| Puts a new marker in the place of an old one.
-}
replace : Marker -> Marker -> List Marker -> List Marker
replace old new markers =
    List.map
        (\marker ->
            if marker.timestamp - old.timestamp == 0 then
                new

            else
                marker
        )
        markers


tick : Int -> Doc -> Doc
tick count doc =
    { clientId = doc.clientId, share = doc.share, listeners = doc.listeners, outbox = doc.outbox, failure = doc.failure, items = doc.items, types = doc.types, store = doc.store, timestamp = doc.timestamp + count, transaction = doc.transaction }


{-| Moves a marker to the item `p` at `index`.
-}
overwrite : Int -> List Marker -> Marker -> Int -> Int -> Doc -> Search
overwrite list markers old p index doc =
    let
        marker =
            { p = p, index = index, timestamp = doc.timestamp }

        marked =
            if old.p - p == 0 then
                setMarker True p doc

            else
                setMarker True p (setMarker False old.p doc)
    in
    At marker (tick 1 (setMarkers list (replace old marker markers) marked))


markPosition : Int -> List Marker -> Int -> Int -> Doc -> Search
markPosition list markers p index doc =
    case markers of
        first :: rest ->
            if List.length markers >= maxSearchMarker then
                overwrite list markers (oldest rest first) p index doc

            else
                addMarker list markers p index doc

        [] ->
            addMarker list markers p index doc


addMarker : Int -> List Marker -> Int -> Int -> Doc -> Search
addMarker list markers p index doc =
    let
        marker =
            { p = p, index = index, timestamp = doc.timestamp }
    in
    At marker (tick 1 (setMarkers list (marker :: markers) (setMarker True p doc)))


{-| An item and the index at which it starts.
-}
type Position
    = Position Int Item Int


find : Int -> Int -> Doc -> Search
find list index doc =
    let
        shared =
            getShared list doc
    in
    if shared.start < 0 || index == 0 then
        NoMarker

    else
        case shared.markers of
            [] ->
                let
                    (Position p _ start) =
                        walk index shared.start 0 doc
                in
                markPosition list [] p start doc

            first :: rest ->
                let
                    marker =
                        closest index rest first

                    (Position p _ start) =
                        walk index marker.p marker.index doc
                in
                if toFloat (abs (marker.index - start)) - toFloat shared.length / toFloat maxSearchMarker < 0 then
                    -- adjust the existing marker; its use counts as well, hence two ticks
                    overwrite list shared.markers marker p start (tick 1 doc)

                else
                    markPosition list
                        (replace marker { p = marker.p, index = marker.index, timestamp = doc.timestamp } shared.markers)
                        p
                        start
                        (tick 1 doc)


walk : Int -> Int -> Int -> Doc -> Position
walk index p start doc =
    walkRight index p (getItem p doc) start doc
        |> walkLeft index doc
        |> skipMergeable doc


walkRight : Int -> Int -> Item -> Int -> Doc -> Position
walkRight index p item start doc =
    if item.right >= 0 && start - index < 0 then
        let
            length =
                visibleLength item
        in
        if length > 0 && index - start - length < 0 then
            Position p item start

        else
            walkRight index item.right (getItem item.right doc) (start + length) doc

    else
        Position p item start


{-| It might be that the item starts after `index`.
-}
walkLeft : Int -> Doc -> Position -> Position
walkLeft index doc ((Position _ item start) as position) =
    if item.left >= 0 && start - index > 0 then
        let
            left =
                getItem item.left doc
        in
        walkLeft index doc (Position item.left left (start - visibleLength left))

    else
        position


{-| Makes sure that the item can't be merged with its left neighbour.
-}
skipMergeable : Doc -> Position -> Position
skipMergeable doc ((Position _ item start) as position) =
    if item.left >= 0 then
        let
            left =
                getItem item.left doc
        in
        if left.id.client - item.id.client == 0 && left.id.clock + left.length - item.id.clock == 0 then
            skipMergeable doc (Position item.left left (start - visibleLength left))

        else
            position

    else
        position


{-| Moves the markers of a list after `len` units were inserted (or, when negative, deleted) at
`index`.
-}
update : Int -> Int -> Int -> Doc -> Doc
update list index len doc =
    case (getShared list doc).markers of
        [] ->
            doc

        markers ->
            updateEach list index len markers [] doc


{-| From the latest marker to the first, as upstream.
-}
updateEach : Int -> Int -> Int -> List Marker -> List Marker -> Doc -> Doc
updateEach list index len markers updated doc =
    case markers of
        marker :: rest ->
            if len > 0 then
                let
                    item =
                        getItem marker.p doc
                in
                if isVisible item && isMarked item then
                    -- the position is countable: it keeps its item, and its mark is taken and set again
                    updateEach list index len rest (shift index len marker :: updated) doc

                else
                    let
                        cleared =
                            setMarker False marker.p doc

                        (Position p previous start) =
                            previousVisible marker.p item marker.index doc
                    in
                    if p < 0 || isMarked (getItem p cleared) then
                        -- the updated position is gone or is already marked
                        updateEach list index len rest updated cleared

                    else
                        updateEach list
                            index
                            len
                            rest
                            (shift index len { p = p, index = start, timestamp = marker.timestamp } :: updated)
                            (setItem p (setInfo (previous.info + 8) previous) cleared)

            else
                updateEach list index len rest (shift index len marker :: updated) doc

        [] ->
            setMarkers list (List.reverse updated) doc


isVisible : Item -> Bool
isVisible item =
    isCountable item && not (isDeleted item)


{-| The item itself or the nearest one to its left that is undeleted and countable.
-}
previousVisible : Int -> Item -> Int -> Doc -> Position
previousVisible p item start doc =
    if isVisible item then
        Position p item start

    else if item.left < 0 then
        Position -1 item start

    else
        let
            left =
                getItem item.left doc
        in
        previousVisible item.left left (start - visibleLength left) doc


shift : Int -> Int -> Marker -> Marker
shift index len marker =
    if index - marker.index < 0 || (len > 0 && index - marker.index == 0) then
        { p = marker.p
        , index =
            if marker.index + len - index < 0 then
                index

            else
                marker.index + len
        , timestamp = marker.timestamp
        }

    else
        marker
