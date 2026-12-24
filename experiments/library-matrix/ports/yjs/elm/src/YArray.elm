module YArray exposing (delete, get, insert, toList)

{-| YArray.js and the list functions of AbstractType.js.
-}

import Doc
import Markers
import Model exposing (..)
import Store exposing (Found(..))
import Struct


insert : Int -> Int -> List YValue -> Doc -> Doc
insert list index values doc =
    Doc.transact (Struct.listInsert list index values) doc


{-| Looking for an index can move a search marker, so the document is returned as well.
-}
get : Int -> Int -> Doc -> ( Maybe YValue, Doc )
get list index doc =
    case Markers.find list index doc of
        Markers.At marker found ->
            ( valueFrom marker.p (index - marker.index) found, found )

        Markers.NoMarker ->
            ( valueFrom (getShared list doc).start index doc, doc )


valueFrom : Int -> Int -> Doc -> Maybe YValue
valueFrom index offset doc =
    if index < 0 then
        Nothing

    else
        let
            item =
                getItem index doc

            length =
                visibleLength item
        in
        if offset - length < 0 then
            Just (Doc.valueAt offset item.content)

        else
            valueFrom item.right (offset - length) doc


delete : Int -> Int -> Int -> Doc -> Doc
delete list index length doc =
    if length <= 0 then
        doc

    else
        Doc.transact
            (\current ->
                let
                    -- compute the first item to be deleted
                    (Found first found) =
                        case Markers.find list index current of
                            Markers.At marker moved ->
                                findFirst marker.p (index - marker.index) moved

                            Markers.NoMarker ->
                                findFirst (getShared list current).start index current
                in
                deleteFrom list index length length first found
            )
            doc


findFirst : Int -> Int -> Doc -> Found
findFirst index offset doc =
    if index < 0 || offset <= 0 then
        Found index doc

    else
        let
            item =
                getItem index doc

            length =
                visibleLength item
        in
        if length > 0 && offset - length < 0 then
            Store.getItemCleanStart { client = item.id.client, clock = item.id.clock + offset } doc

        else
            findFirst item.right (offset - length) doc


{-| Deletes all items until done.
-}
deleteFrom : Int -> Int -> Int -> Int -> Int -> Doc -> Doc
deleteFrom list index length rest itemIndex doc =
    if rest <= 0 then
        Markers.update list index (rest - length) doc

    else if itemIndex < 0 then
        fail "the deletion goes past the end of the list" doc

    else
        let
            item =
                getItem itemIndex doc
        in
        if isDeleted item then
            deleteFrom list index length rest item.right doc

        else if rest - item.length < 0 then
            let
                (Found _ split) =
                    Store.getItemCleanStart { client = item.id.client, clock = item.id.clock + rest } doc
            in
            deleteFrom list index length 0 -1 (Struct.delete itemIndex split)

        else
            deleteFrom list index length (rest - item.length) item.right (Struct.delete itemIndex doc)


toList : (YValue -> a) -> Int -> Doc -> List a
toList convert list doc =
    collect convert (getShared list doc).start [] doc


collect : (YValue -> a) -> Int -> List a -> Doc -> List a
collect convert index values doc =
    if index < 0 then
        List.reverse values

    else
        let
            item =
                getItem index doc
        in
        collect convert item.right (collectItem convert item.content 0 (visibleLength item) values) doc


collectItem : (YValue -> a) -> Content -> Int -> Int -> List a -> List a
collectItem convert content position length values =
    if position - length < 0 then
        collectItem convert content (position + 1) length (convert (Doc.valueAt position content) :: values)

    else
        values
