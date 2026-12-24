module Model exposing
    ( Content(..)
    , DeleteItem
    , DeleteSet
    , Doc
    , Event
    , Id
    , Item
    , Kind(..)
    , Listener
    , Marker
    , Prelim(..)
    , Shared
    , Subs
    , Transaction
    , YValue(..)
    , addChangedType
    , addToDeleteSet
    , fail
    , getItem
    , getShared
    , isCollected
    , isCountable
    , isDeleted
    , isKept
    , isListItem
    , isMarked
    , makeCollected
    , makeItem
    , newShared
    , noId
    , pushItem
    , sameId
    , setContent
    , setInfo
    , setItem
    , setLeft
    , setMarker
    , setMarkers
    , setRight
    , setShared
    , setStructs
    , setTransaction
    , stateBefore
    , visibleLength
    )

{-| The records of a document. Upstream these are the classes ID, Item, GC, AbstractType and its
subclasses, Doc, StructStore, DeleteSet, Transaction and YEvent, linked by references.

Elm has neither mutation nor references. A document is one value that every operation takes and
returns. Its items and types are in two persistent arrays, and a link is an index into them, or a
negative number for upstream's null. The setters write their record out in full, because
`{ record | field = .. }` compiles to a loop over the field names.

-}

import Array exposing (Array)
import Bitwise exposing (and, or)
import Bytes exposing (Bytes)
import Dict exposing (Dict)
import Set exposing (Set)
import Value exposing (Value)


type alias Id =
    { client : Int, clock : Int }


noId : Id
noId =
    { client = -1, clock = -1 }


sameId : Id -> Id -> Bool
sameId a b =
    a.client - b.client == 0 && a.clock - b.clock == 0


type alias DeleteItem =
    { start : Int, len : Int }


{-| The deleted clock ranges of each client.
-}
type alias DeleteSet =
    Dict Int (List DeleteItem)


{-| A struct of the store. A garbage-collected one (upstream's `GC`) has the content `Collected`: its
id and length count, the rest is unused. The bits of `info`: 1 keep, 2 countable, 4 deleted, 8 marker.
-}
type alias Item =
    { id : Id
    , length : Int
    , origin : Id
    , left : Int
    , right : Int
    , rightOrigin : Id
    , parent : Int
    , parentSub : Maybe String
    , redone : Id
    , content : Content
    , info : Int
    }


{-| `NewType` is a decoded type, which gets its place in the document when it is integrated.
-}
type Content
    = Collected
    | Deleted Int
    | Str String
    | Any (Array Value)
    | Type Int
    | NewType Kind


type Kind
    = TextKind
    | MapKind
    | ListKind


{-| A text, map or array. The search markers are in reverse order: the latest first.
-}
type alias Shared =
    { kind : Kind
    , item : Int
    , map : Dict String Int
    , start : Int
    , length : Int
    , markers : List Marker
    , prelim : Prelim
    }


{-| What was put into a map (latest first) or an array before it was part of the document.
-}
type Prelim
    = Integrated
    | MapPrelim (List ( String, YValue ))
    | ListPrelim (List YValue)


{-| A value of a map or an array: plain data or another shared type.
-}
type YValue
    = Plain Value
    | SharedValue Int


{-| A search marker: the item that starts at `index`. The timestamp also identifies it.
-}
type alias Marker =
    { p : Int, index : Int, timestamp : Int }


{-| `timestamp` orders the uses of the search markers. It is global upstream; only markers of one type
are compared, so a counter per document gives the same order. A listener returns what it adds to the
outbox, which the program empties.
-}
type alias Doc =
    { clientId : Int
    , share : Dict String Int
    , listeners : Dict String (List Listener)
    , outbox : List Bytes
    , failure : Maybe String
    , items : Array Item
    , types : Array Shared
    , store : Dict Int (Array Int)
    , timestamp : Int
    , transaction : Transaction
    }


{-| Only `update` events carry an update and the origin of the transaction.
-}
type alias Listener =
    Maybe Bytes -> Maybe String -> List Bytes -> List Bytes


type alias Transaction =
    { active : Bool
    , local : Bool
    , origin : Maybe String
    , beforeState : Dict Int Int
    , afterState : Dict Int Int
    , deleteSet : DeleteSet
    , changed : Dict Int Subs
    , changedParentTypes : Dict Int (List Event)
    , mergeStructs : List Int
    }


{-| The changed keys of a type; `list` says that its list changed (upstream's key null).
-}
type alias Subs =
    { list : Bool, keys : Set String }


type alias Event =
    { target : Int, childListChanged : Bool, keysChanged : Set String }


isKept : Item -> Bool
isKept item =
    and 1 item.info > 0


isCountable : Item -> Bool
isCountable item =
    and 2 item.info > 0


isDeleted : Item -> Bool
isDeleted item =
    and 4 item.info > 0


isMarked : Item -> Bool
isMarked item =
    and 8 item.info > 0


isCollected : Item -> Bool
isCollected item =
    case item.content of
        Collected ->
            True

        _ ->
            False


isListItem : Item -> Bool
isListItem item =
    case item.parentSub of
        Nothing ->
            True

        Just _ ->
            False


{-| The units that an item adds to the length of its list.
-}
visibleLength : Item -> Int
visibleLength item =
    if and 6 item.info == 2 then
        item.length

    else
        0


makeItem : Id -> Int -> Id -> Int -> Id -> Int -> Maybe String -> Content -> Item
makeItem id left origin right rightOrigin parent parentSub content =
    { id = id
    , length =
        case content of
            Collected ->
                0

            Deleted len ->
                len

            Str str ->
                String.length str

            Any arr ->
                Array.length arr

            _ ->
                1
    , origin = origin
    , left = left
    , right = right
    , rightOrigin = rightOrigin
    , parent = parent
    , parentSub = parentSub
    , redone = noId
    , content = content
    , info =
        case content of
            Collected ->
                0

            Deleted _ ->
                0

            _ ->
                2
    }


makeCollected : Id -> Int -> Item
makeCollected id length =
    { id = id
    , length = length
    , origin = noId
    , left = -1
    , right = -1
    , rightOrigin = noId
    , parent = -1
    , parentSub = Nothing
    , redone = noId
    , content = Collected
    , info = 4
    }


setLeft : Int -> Item -> Item
setLeft left item =
    { id = item.id, length = item.length, origin = item.origin, left = left, right = item.right, rightOrigin = item.rightOrigin, parent = item.parent, parentSub = item.parentSub, redone = item.redone, content = item.content, info = item.info }


setRight : Int -> Item -> Item
setRight right item =
    { id = item.id, length = item.length, origin = item.origin, left = item.left, right = right, rightOrigin = item.rightOrigin, parent = item.parent, parentSub = item.parentSub, redone = item.redone, content = item.content, info = item.info }


setInfo : Int -> Item -> Item
setInfo info item =
    { id = item.id, length = item.length, origin = item.origin, left = item.left, right = item.right, rightOrigin = item.rightOrigin, parent = item.parent, parentSub = item.parentSub, redone = item.redone, content = item.content, info = info }


setContent : Content -> Int -> Int -> Item -> Item
setContent content length right item =
    { id = item.id, length = length, origin = item.origin, left = item.left, right = right, rightOrigin = item.rightOrigin, parent = item.parent, parentSub = item.parentSub, redone = item.redone, content = content, info = item.info }


{-| The item at a link that is not null.
-}
getItem : Int -> Doc -> Item
getItem index doc =
    case Array.get index doc.items of
        Just item ->
            item

        Nothing ->
            nil


nil : Item
nil =
    makeCollected noId 0


setItems : Array Item -> Doc -> Doc
setItems items doc =
    { clientId = doc.clientId, share = doc.share, listeners = doc.listeners, outbox = doc.outbox, failure = doc.failure, items = items, types = doc.types, store = doc.store, timestamp = doc.timestamp, transaction = doc.transaction }


setItem : Int -> Item -> Doc -> Doc
setItem index item doc =
    setItems (Array.set index item doc.items) doc


{-| The new item has the index `Array.length doc.items`.
-}
pushItem : Item -> Doc -> Doc
pushItem item doc =
    setItems (Array.push item doc.items) doc


setMarker : Bool -> Int -> Doc -> Doc
setMarker marked index doc =
    let
        item =
            getItem index doc
    in
    if isMarked item then
        if marked then
            doc

        else
            setItem index (setInfo (item.info - 8) item) doc

    else if marked then
        setItem index (setInfo (item.info + 8) item) doc

    else
        doc


getShared : Int -> Doc -> Shared
getShared index doc =
    case Array.get index doc.types of
        Just shared ->
            shared

        Nothing ->
            newShared TextKind


newShared : Kind -> Shared
newShared kind =
    { kind = kind
    , item = -1
    , map = Dict.empty
    , start = -1
    , length = 0
    , markers = []
    , prelim =
        case kind of
            TextKind ->
                Integrated

            MapKind ->
                MapPrelim []

            ListKind ->
                ListPrelim []
    }


setShared : Int -> Shared -> Doc -> Doc
setShared index shared doc =
    { clientId = doc.clientId, share = doc.share, listeners = doc.listeners, outbox = doc.outbox, failure = doc.failure, items = doc.items, types = Array.set index shared doc.types, store = doc.store, timestamp = doc.timestamp, transaction = doc.transaction }


{-| Replaces the search markers of a type.
-}
setMarkers : Int -> List Marker -> Doc -> Doc
setMarkers index markers doc =
    let
        shared =
            getShared index doc
    in
    setShared index
        { kind = shared.kind, item = shared.item, map = shared.map, start = shared.start, length = shared.length, markers = markers, prelim = shared.prelim }
        doc


setStructs : Int -> Array Int -> Doc -> Doc
setStructs client structs doc =
    { clientId = doc.clientId, share = doc.share, listeners = doc.listeners, outbox = doc.outbox, failure = doc.failure, items = doc.items, types = doc.types, store = Dict.insert client structs doc.store, timestamp = doc.timestamp, transaction = doc.transaction }


setTransaction : Transaction -> Doc -> Doc
setTransaction transaction doc =
    { clientId = doc.clientId, share = doc.share, listeners = doc.listeners, outbox = doc.outbox, failure = doc.failure, items = doc.items, types = doc.types, store = doc.store, timestamp = doc.timestamp, transaction = transaction }


{-| Where upstream throws, the document remembers why; the program then reports the first failure
instead of a result.
-}
fail : String -> Doc -> Doc
fail message doc =
    case doc.failure of
        Just _ ->
            doc

        Nothing ->
            { doc | failure = Just message }


addToDeleteSet : Int -> Int -> Int -> Transaction -> Transaction
addToDeleteSet client start len transaction =
    let
        items =
            case Dict.get client transaction.deleteSet of
                Just list ->
                    list

                Nothing ->
                    []
    in
    { active = transaction.active
    , local = transaction.local
    , origin = transaction.origin
    , beforeState = transaction.beforeState
    , afterState = transaction.afterState
    , deleteSet = Dict.insert client ({ start = start, len = len } :: items) transaction.deleteSet
    , changed = transaction.changed
    , changedParentTypes = transaction.changedParentTypes
    , mergeStructs = transaction.mergeStructs
    }


{-| The state of a client before the transaction.
-}
stateBefore : Int -> Transaction -> Int
stateBefore client transaction =
    case Dict.get client transaction.beforeState of
        Just clock ->
            clock

        Nothing ->
            0


addChangedType : Int -> Maybe String -> Doc -> Doc
addChangedType index parentSub doc =
    let
        transaction =
            doc.transaction

        shared =
            getShared index doc

        isChanged =
            shared.item
                < 0
                || (let
                        item =
                            getItem shared.item doc
                    in
                    item.id.clock - stateBefore item.id.client transaction < 0 && not (isDeleted item)
                   )
    in
    if isChanged then
        let
            subs =
                case Dict.get index transaction.changed of
                    Just known ->
                        known

                    Nothing ->
                        { list = False, keys = Set.empty }

            added =
                case parentSub of
                    Just key ->
                        { list = subs.list, keys = Set.insert key subs.keys }

                    Nothing ->
                        { list = True, keys = subs.keys }
        in
        setTransaction
            { active = transaction.active
            , local = transaction.local
            , origin = transaction.origin
            , beforeState = transaction.beforeState
            , afterState = transaction.afterState
            , deleteSet = transaction.deleteSet
            , changed = Dict.insert index added transaction.changed
            , changedParentTypes = transaction.changedParentTypes
            , mergeStructs = transaction.mergeStructs
            }
            doc

    else
        doc
