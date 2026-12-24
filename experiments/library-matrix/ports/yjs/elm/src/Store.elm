module Store exposing
    ( Found(..)
    , addStruct
    , endOf
    , findIndex
    , getItemCleanEnd
    , getItemCleanStart
    , getState
    , itemWith
    , noteMerge
    , replaceStruct
    , spliceContent
    , splitAt
    , splitItem
    , stateVector
    , structAt
    , structsOf
    )

{-| StructStore.js: finding and splitting the structs of a client. The structs of a client are an
array of indices into the document's items.
-}

import Array exposing (Array)
import Bitwise exposing (and)
import Dict exposing (Dict)
import Model exposing (..)


{-| An item and the document after it was made to start or end where it should.
-}
type Found
    = Found Int Doc


endOf : Item -> Int
endOf struct =
    struct.id.clock + struct.length


{-| The index into the items of the struct at a position.
-}
structAt : Int -> Array Int -> Int
structAt position structs =
    case Array.get position structs of
        Just index ->
            index

        Nothing ->
            -1


endOfStructs : Array Int -> Doc -> Int
endOfStructs structs doc =
    endOf (getItem (structAt (Array.length structs - 1) structs) doc)


stateVector : Doc -> Dict Int Int
stateVector doc =
    Dict.map (\_ structs -> endOfStructs structs doc) doc.store


getState : Int -> Doc -> Int
getState client doc =
    case Dict.get client doc.store of
        Just structs ->
            endOfStructs structs doc

        Nothing ->
            0


structsOf : Int -> Doc -> Array Int
structsOf client doc =
    case Dict.get client doc.store of
        Just structs ->
            structs

        Nothing ->
            Array.empty


addStruct : Int -> Item -> Doc -> Doc
addStruct index struct doc =
    let
        client =
            struct.id.client
    in
    case Dict.get client doc.store of
        Nothing ->
            setStructs client (Array.push index Array.empty) doc

        Just structs ->
            if endOfStructs structs doc - struct.id.clock == 0 then
                setStructs client (Array.push index structs) doc

            else
                fail "a struct does not follow the last one of its client" doc


{-| Binary search with a pivot guess: the position of the struct that contains `clock`.
-}
findIndex : Array Int -> Int -> Doc -> Int
findIndex structs clock doc =
    let
        right =
            Array.length structs - 1

        last =
            getItem (structAt right structs) doc
    in
    if last.id.clock - clock == 0 then
        right

    else
        search structs clock doc 0 right (floor (toFloat clock / toFloat (endOf last - 1) * toFloat right))


search : Array Int -> Int -> Doc -> Int -> Int -> Int -> Int
search structs clock doc left right position =
    if left - right > 0 then
        -- not reached with a clock below the client's state
        -1

    else
        let
            mid =
                getItem (structAt position structs) doc

            start =
                mid.id.clock
        in
        if start - clock <= 0 then
            if clock - start - mid.length < 0 then
                position

            else
                search structs clock doc (position + 1) right ((position + 1 + right) // 2)

        else
            search structs clock doc left (position - 1) ((left + position - 1) // 2)


{-| The item that contains an id.
-}
itemWith : Id -> Doc -> Int
itemWith id doc =
    let
        structs =
            structsOf id.client doc
    in
    structAt (findIndex structs id.clock doc) structs


{-| Splits a content: the first `offset` units, and the rest.
-}
spliceContent : Content -> Int -> ( Content, Content )
spliceContent content offset =
    case content of
        Deleted len ->
            ( Deleted offset, Deleted (len - offset) )

        Str str ->
            if dividesPair str offset then
                -- both halves of the surrogate pair become replacement characters
                ( Str (String.left (offset - 1) str ++ "\u{FFFD}"), Str ("\u{FFFD}" ++ String.dropLeft (offset + 1) str) )

            else
                ( Str (String.left offset str), Str (String.dropLeft offset str) )

        Any arr ->
            ( Any (Array.slice 0 offset arr), Any (Array.slice offset (Array.length arr) arr) )

        _ ->
            ( content, content )


dividesPair : String -> Int -> Bool
dividesPair str offset =
    case String.uncons (String.slice (offset - 1) (offset + 1) str) of
        Just ( char, _ ) ->
            Char.toCode char > 0xFFFF

        Nothing ->
            False


{-| Splits an item after `diff` units. The new right half is the last of the document's items; it is
not in the store yet.
-}
splitItem : Int -> Int -> Doc -> Doc
splitItem leftIndex diff doc =
    let
        left =
            getItem leftIndex doc

        { client, clock } =
            left.id

        ( leftContent, rightContent ) =
            spliceContent left.content diff

        rightIndex =
            Array.length doc.items

        right =
            { id = { client = client, clock = clock + diff }
            , length = left.length - diff
            , origin = { client = client, clock = clock + diff - 1 }
            , left = leftIndex
            , right = left.right
            , rightOrigin = left.rightOrigin
            , parent = left.parent
            , parentSub = left.parentSub
            , redone =
                if left.redone.client < 0 then
                    noId

                else
                    { client = left.redone.client, clock = left.redone.clock + diff }
            , content = rightContent

            -- the keep, countable and deleted bits; a new item has no marker
            , info = and 7 left.info
            }

        -- the left half keeps its rightOrigin: changing it would lead to problems when syncing
        split =
            pushItem right (setItem leftIndex (setContent leftContent diff rightIndex left) doc)

        linked =
            if left.right >= 0 then
                setItem left.right (setLeft rightIndex (getItem left.right doc)) split

            else
                case left.parentSub of
                    Just key ->
                        let
                            parent =
                                getShared left.parent doc
                        in
                        setShared left.parent { parent | map = Dict.insert key rightIndex parent.map } split

                    Nothing ->
                        split
    in
    noteMerge rightIndex linked


{-| Remembers an item that may be merged when the transaction ends.
-}
noteMerge : Int -> Doc -> Doc
noteMerge index doc =
    let
        transaction =
            doc.transaction
    in
    setTransaction
        { active = transaction.active
        , local = transaction.local
        , origin = transaction.origin
        , beforeState = transaction.beforeState
        , afterState = transaction.afterState
        , deleteSet = transaction.deleteSet
        , changed = transaction.changed
        , changedParentTypes = transaction.changedParentTypes
        , mergeStructs = index :: transaction.mergeStructs
        }
        doc


{-| Splits the struct at `position` and puts the right half after it.
-}
splitAt : Int -> Array Int -> Int -> Int -> Doc -> Found
splitAt client structs position diff doc =
    let
        rightIndex =
            Array.length doc.items
    in
    Found rightIndex
        (setStructs client
            (insertAt (position + 1) rightIndex structs)
            (splitItem (structAt position structs) diff doc)
        )


insertAt : Int -> a -> Array a -> Array a
insertAt position value array =
    let
        length =
            Array.length array
    in
    if position - length == 0 then
        Array.push value array

    else
        Array.append (Array.push value (Array.slice 0 position array)) (Array.slice position length array)


{-| The struct that starts at `id`; an item that contains it is split.
-}
getItemCleanStart : Id -> Doc -> Found
getItemCleanStart id doc =
    let
        structs =
            structsOf id.client doc

        position =
            findIndex structs id.clock doc

        index =
            structAt position structs

        struct =
            getItem index doc
    in
    if struct.id.clock - id.clock < 0 && not (isCollected struct) then
        splitAt id.client structs position (id.clock - struct.id.clock) doc

    else
        Found index doc


{-| The struct that ends with `id`; an item that contains it is split.
-}
getItemCleanEnd : Id -> Doc -> Found
getItemCleanEnd id doc =
    let
        structs =
            structsOf id.client doc

        position =
            findIndex structs id.clock doc

        index =
            structAt position structs

        struct =
            getItem index doc
    in
    if endOf struct - 1 - id.clock == 0 || isCollected struct then
        Found index doc

    else
        let
            (Found _ split) =
                splitAt id.client structs position (id.clock - struct.id.clock + 1) doc
        in
        Found index split


{-| Puts a new struct in the place of one of the store. The old one keeps its links.
-}
replaceStruct : Item -> Item -> Doc -> Doc
replaceStruct struct replacement doc =
    let
        client =
            struct.id.client

        structs =
            structsOf client doc
    in
    setStructs client
        (Array.set (findIndex structs struct.id.clock doc) (Array.length doc.items) structs)
        (pushItem replacement doc)
