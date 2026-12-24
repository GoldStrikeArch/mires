module YText exposing (delete, insert, toString)

{-| YText.js without formatting.
-}

import Array
import Doc
import Markers
import Model exposing (..)
import Store exposing (Found(..))
import Struct


{-| A position between two items, with the number of characters before it.
-}
type Position
    = Position Int Int Int Doc


findPosition : Int -> Int -> Doc -> Position
findPosition text index doc =
    case Markers.find text index doc of
        Markers.At marker found ->
            forward (index - marker.index) (Position (getItem marker.p found).left marker.p marker.index found)

        Markers.NoMarker ->
            forward index (Position -1 (getShared text doc).start 0 doc)


forward : Int -> Position -> Position
forward count ((Position _ right index doc) as position) =
    if right < 0 || count <= 0 then
        position

    else
        let
            item =
                getItem right doc
        in
        if isDeleted item then
            forward count (Position right item.right index doc)

        else if count - item.length < 0 then
            let
                split =
                    splitAt item count doc
            in
            Position right (getItem right split).right (index + count) split

        else
            forward (count - item.length) (Position right item.right (index + item.length) doc)


{-| Makes sure that an item starts `offset` units into another.
-}
splitAt : Item -> Int -> Doc -> Doc
splitAt item offset doc =
    let
        (Found _ split) =
            Store.getItemCleanStart { client = item.id.client, clock = item.id.clock + offset } doc
    in
    split


{-| The walks of `minimizeAttributeChanges` and `insertNegatedAttributes` without attributes: past the
deleted items.
-}
skipDeleted : Position -> Position
skipDeleted ((Position _ right index doc) as position) =
    if right < 0 then
        position

    else
        let
            item =
                getItem right doc
        in
        if isDeleted item then
            skipDeleted (Position right item.right index doc)

        else
            position


insert : Int -> Int -> String -> Doc -> Doc
insert text index string doc =
    if String.isEmpty string then
        doc

    else
        Doc.transact
            (\current ->
                let
                    (Position left right at found) =
                        skipDeleted (findPosition text index current)

                    this =
                        Array.length found.items

                    inserted =
                        Markers.update text at (String.length string) found
                            |> Struct.insertItem text left right Nothing (Str string)

                    (Position _ _ _ result) =
                        skipDeleted (Position this (getItem this inserted).right (at + String.length string) inserted)
                in
                result
            )
            doc


delete : Int -> Int -> Int -> Doc -> Doc
delete text index length doc =
    if length <= 0 then
        doc

    else
        Doc.transact
            (\current ->
                let
                    (Position left right at found) =
                        findPosition text index current

                    (Deletion rest deleted) =
                        deleteFrom length right found

                    checked =
                        if right >= 0 && cleanupFormattingGap right deleted > 0 then
                            fail "a text has formats" deleted

                        else
                            deleted
                in
                Markers.update text at (rest - length) checked
            )
            doc


type Deletion
    = Deletion Int Doc


deleteFrom : Int -> Int -> Doc -> Deletion
deleteFrom rest index doc =
    if rest <= 0 || index < 0 then
        Deletion rest doc

    else
        let
            item =
                getItem index doc
        in
        if isDeleted item then
            deleteFrom rest item.right doc

        else if rest - item.length < 0 then
            Deletion 0 (Struct.delete index (splitAt item rest doc))

        else
            deleteFrom (rest - item.length) item.right (Struct.delete index doc)


{-| Looks for formats from `start` to the next visible character. This port has no format contents, so
it walks and finds nothing.
-}
cleanupFormattingGap : Int -> Doc -> Int
cleanupFormattingGap start doc =
    countFormats start (nextVisible start doc) 0 doc


nextVisible : Int -> Doc -> Int
nextVisible index doc =
    if index < 0 then
        index

    else
        let
            item =
                getItem index doc
        in
        if isDeleted item || not (isCountable item) then
            nextVisible item.right doc

        else
            index


countFormats : Int -> Int -> Int -> Doc -> Int
countFormats index end count doc =
    if index < 0 || index - end == 0 then
        count

    else
        let
            item =
                getItem index doc
        in
        countFormats item.right
            end
            (if isDeleted item || isCountable item then
                count

             else
                count + 1
            )
            doc


toString : Int -> Doc -> String
toString text doc =
    appendFrom (getShared text doc).start "" doc


appendFrom : Int -> String -> Doc -> String
appendFrom index string doc =
    if index < 0 then
        string

    else
        let
            item =
                getItem index doc
        in
        case item.content of
            Str str ->
                appendFrom item.right
                    (if isDeleted item then
                        string

                     else
                        string ++ str
                    )
                    doc

            _ ->
                appendFrom item.right string doc
