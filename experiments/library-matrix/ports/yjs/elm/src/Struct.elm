module Struct exposing
    ( Decoded
    , Resolved(..)
    , delete
    , gc
    , getMissing
    , insertItem
    , integrate
    , integrateType
    , listInsert
    , mapSet
    , mergeWith
    , write
    )

{-| Item.js, GC.js and the contents: what happens to a struct once it is in a document.
-}

import Array exposing (Array)
import Bitwise exposing (and, or)
import Dict
import Encoder exposing (Encoder)
import Markers
import Model exposing (..)
import Set exposing (Set)
import Store exposing (Found(..))
import Value exposing (Value)



-- INTEGRATION OF REMOTE STRUCTS


{-| A decoded struct. `parentId` is the item that holds its parent type, when the update names one.
-}
type alias Decoded =
    { struct : Item, parentId : Id }


type Resolved
    = Missing Int
    | Resolved Item Doc


{-| Whether the struct with an id is in the store, or comes earlier from the same client.
-}
isKnown : Id -> Int -> Doc -> Bool
isKnown id client doc =
    id.client < 0 || id.client - client == 0 || id.clock - Store.getState id.client doc < 0


{-| The client whose structs must be integrated first. When there is none, the ids of the item are
resolved to its neighbours and its parent.
-}
getMissing : Decoded -> Doc -> Resolved
getMissing { struct, parentId } doc =
    let
        client =
            struct.id.client
    in
    if isCollected struct then
        Resolved struct doc

    else if not (isKnown struct.origin client doc) then
        Missing struct.origin.client

    else if not (isKnown struct.rightOrigin client doc) then
        Missing struct.rightOrigin.client

    else if not (isKnown parentId client doc) then
        Missing parentId.client

    else
        let
            (Found left doc1) =
                if struct.origin.client < 0 then
                    Found -1 doc

                else
                    Store.getItemCleanEnd struct.origin doc

            (Found right doc2) =
                if struct.rightOrigin.client < 0 then
                    Found -1 doc1

                else
                    Store.getItemCleanStart struct.rightOrigin doc1

            isGone index =
                index >= 0 && isCollected (getItem index doc2)

            neighbour =
                if left >= 0 then
                    left

                else
                    right

            inherits =
                struct.parent < 0 && parentId.client < 0 && neighbour >= 0

            parent =
                if isGone left || isGone right then
                    -1

                else if parentId.client >= 0 then
                    case (getItem (Store.itemWith parentId doc2) doc2).content of
                        Type shared ->
                            shared

                        _ ->
                            -1

                else if inherits then
                    (getItem neighbour doc2).parent

                else
                    struct.parent
        in
        Resolved
            { id = struct.id
            , length = struct.length
            , origin =
                if left >= 0 then
                    lastId (getItem left doc2)

                else
                    noId
            , left = left
            , right = right
            , rightOrigin =
                if right >= 0 then
                    (getItem right doc2).id

                else
                    noId
            , parent = parent
            , parentSub =
                if inherits then
                    (getItem neighbour doc2).parentSub

                else
                    struct.parentSub
            , redone = struct.redone
            , content = struct.content
            , info = struct.info
            }
            doc2


{-| The id of the last unit.
-}
lastId : Item -> Id
lastId item =
    if item.length == 1 then
        item.id

    else
        { client = item.id.client, clock = item.id.clock + item.length - 1 }


{-| Puts a struct into the document. The first `offset` units are known already.
-}
integrate : Item -> Int -> Doc -> Doc
integrate struct offset doc =
    if offset > 0 then
        let
            id =
                { client = struct.id.client, clock = struct.id.clock + offset }
        in
        if isCollected struct then
            attach (makeCollected id (struct.length - offset)) doc

        else
            let
                (Found left split) =
                    Store.getItemCleanEnd { client = id.client, clock = id.clock - 1 } doc
            in
            attach
                { id = id
                , length = struct.length - offset
                , origin = lastId (getItem left split)
                , left = left
                , right = struct.right
                , rightOrigin = struct.rightOrigin
                , parent = struct.parent
                , parentSub = struct.parentSub
                , redone = struct.redone
                , content = Tuple.second (Store.spliceContent struct.content offset)
                , info = struct.info
                }
                split

    else
        attach struct doc


{-| The new item gets the next index of the document's items.
-}
attach : Item -> Doc -> Doc
attach item doc =
    let
        this =
            Array.length doc.items
    in
    if item.parent < 0 then
        -- without a parent the struct is garbage
        let
            struct =
                makeCollected item.id item.length
        in
        Store.addStruct this struct (pushItem struct doc)

    else
        case item.content of
            NewType kind ->
                -- the place of a decoded type
                attachTo item.parent
                    this
                    item
                    (Type (Array.length doc.types))
                    { doc | types = Array.push (newShared kind) doc.types }

            content ->
                attachTo item.parent this item content doc


attachTo : Int -> Int -> Item -> Content -> Doc -> Doc
attachTo parentIndex this item content doc =
    let
        parent =
            getShared parentIndex doc

        hasConflicts =
            if item.left >= 0 then
                (getItem item.left doc).right - item.right /= 0

            else
                item.right < 0 || (getItem item.right doc).left >= 0

        left =
            if hasConflicts then
                resolveConflicts item parent doc

            else
                item.left

        right =
            if left >= 0 then
                (getItem left doc).right

            else
                firstSibling item parent doc

        placed =
            pushItem
                { id = item.id
                , length = item.length
                , origin = item.origin
                , left = left
                , right = right
                , rightOrigin = item.rightOrigin
                , parent = parentIndex
                , parentSub = item.parentSub
                , redone = item.redone
                , content = content
                , info =
                    case content of
                        Deleted _ ->
                            or 4 item.info

                        _ ->
                            item.info
                }
                doc

        -- reconnect left and right, and the parent's map or start if necessary
        linkedLeft =
            if left >= 0 then
                setItem left (setRight this (getItem left placed)) placed

            else
                placed

        linked =
            if right >= 0 then
                setItem right (setLeft this (getItem right linkedLeft)) linkedLeft

            else
                linkedLeft

        withParent =
            setShared parentIndex
                { kind = parent.kind
                , item = parent.item
                , map =
                    case item.parentSub of
                        Just key ->
                            if right < 0 then
                                Dict.insert key this parent.map

                            else
                                parent.map

                        Nothing ->
                            parent.map
                , start =
                    if left < 0 && isListItem item then
                        this

                    else
                        parent.start
                , length =
                    if isListItem item then
                        parent.length + visibleLength item

                    else
                        parent.length
                , markers = parent.markers
                , prelim = parent.prelim
                }
                linked

        -- this is the current value of the key now
        replaced =
            if right < 0 && left >= 0 && not (isListItem item) then
                delete left withParent

            else
                withParent

        stored =
            Store.addStruct this item replaced

        integrated =
            case content of
                Type shared ->
                    integrateType shared this stored

                Deleted len ->
                    setTransaction (addToDeleteSet item.id.client item.id.clock len stored.transaction) stored

                _ ->
                    stored

        changed =
            addChangedType parentIndex item.parentSub integrated
    in
    if (parent.item >= 0 && isDeleted (getItem parent.item changed)) || (right >= 0 && not (isListItem item)) then
        -- the parent is deleted, or this is not the current value of the key
        delete this changed

    else
        changed


{-| The first item among the siblings of an item: of the list, or of the map entry.
-}
firstSibling : Item -> Shared -> Doc -> Int
firstSibling item parent doc =
    case item.parentSub of
        Nothing ->
            parent.start

        Just key ->
            case Dict.get key parent.map of
                Just index ->
                    leftmost index doc

                Nothing ->
                    -1


leftmost : Int -> Doc -> Int
leftmost index doc =
    let
        left =
            (getItem index doc).left
    in
    if left >= 0 then
        leftmost left doc

    else
        index


{-| The left neighbour of an item with concurrent siblings (the YATA algorithm).
-}
resolveConflicts : Item -> Shared -> Doc -> Int
resolveConflicts item parent doc =
    let
        -- the first conflicting item
        first =
            if item.left >= 0 then
                (getItem item.left doc).right

            else
                firstSibling item parent doc
    in
    conflictLoop item doc first item.left Set.empty Set.empty


{-| Let c in conflicting, b in beforeOrigin: \*\*\*{origin}bbbb{this}{c,b}{c,b}{o}\*\*\*
-}
conflictLoop : Item -> Doc -> Int -> Int -> Set Int -> Set Int -> Int
conflictLoop item doc o left conflicting beforeOrigin =
    if o < 0 || o - item.right == 0 then
        left

    else
        let
            other =
                getItem o doc

            before =
                Set.insert o beforeOrigin
        in
        if sameId item.origin other.origin then
            if other.id.client - item.id.client < 0 then
                conflictLoop item doc other.right o Set.empty before

            else if sameId item.rightOrigin other.rightOrigin then
                -- both point to the same integration points; the client id decides
                left

            else
                conflictLoop item doc other.right left (Set.insert o conflicting) before

        else if other.origin.client >= 0 then
            let
                origin =
                    Store.itemWith other.origin doc
            in
            if Set.member origin before then
                if Set.member origin conflicting || origin - o == 0 then
                    conflictLoop item doc other.right left (Set.insert o conflicting) before

                else
                    conflictLoop item doc other.right o Set.empty before

            else
                left

        else
            left


{-| Makes a type part of the document, with what was put into it before.
-}
integrateType : Int -> Int -> Doc -> Doc
integrateType index item doc =
    let
        shared =
            getShared index doc

        attached =
            setShared index
                { kind = shared.kind
                , item = item
                , map = shared.map
                , start = shared.start
                , length = shared.length
                , markers = shared.markers
                , prelim = Integrated
                }
                doc
    in
    case shared.prelim of
        Integrated ->
            attached

        MapPrelim entries ->
            List.foldr (\( key, value ) current -> mapSet index key value current) attached entries

        ListPrelim values ->
            listInsert index 0 values attached



-- LOCAL CHANGES


{-| Creates the next item of this client and integrates it. Its index is the length of the
document's items before the call.
-}
insertItem : Int -> Int -> Int -> Maybe String -> Content -> Doc -> Doc
insertItem parent left right parentSub content doc =
    let
        id =
            { client = doc.clientId, clock = Store.getState doc.clientId doc }

        origin =
            if left >= 0 then
                lastId (getItem left doc)

            else
                noId

        rightOrigin =
            if right >= 0 then
                (getItem right doc).id

            else
                noId
    in
    attach (makeItem id left origin right rightOrigin parent parentSub content) doc


mapSet : Int -> String -> YValue -> Doc -> Doc
mapSet parent key value doc =
    let
        left =
            case Dict.get key (getShared parent doc).map of
                Just index ->
                    index

                Nothing ->
                    -1

        content =
            case value of
                Plain plain ->
                    Any (Array.push plain Array.empty)

                SharedValue shared ->
                    Type shared
    in
    insertItem parent left -1 (Just key) content doc


listInsertAfter : Int -> Int -> List YValue -> Doc -> Doc
listInsertAfter parent reference values doc =
    let
        right =
            if reference >= 0 then
                (getItem reference doc).right

            else
                (getShared parent doc).start
    in
    insertValues parent reference right Array.empty values doc


{-| `plain` holds the values that are packed into one item.
-}
insertValues : Int -> Int -> Int -> Array Value -> List YValue -> Doc -> Doc
insertValues parent left right plain values doc =
    case values of
        (Plain value) :: rest ->
            insertValues parent left right (Array.push value plain) rest doc

        (SharedValue shared) :: rest ->
            if Array.isEmpty plain then
                insertValues parent
                    (Array.length doc.items)
                    right
                    plain
                    rest
                    (insertItem parent left right Nothing (Type shared) doc)

            else
                insertValues parent
                    (Array.length doc.items)
                    right
                    Array.empty
                    values
                    (insertItem parent left right Nothing (Any plain) doc)

        [] ->
            if Array.isEmpty plain then
                doc

            else
                insertItem parent left right Nothing (Any plain) doc


listInsert : Int -> Int -> List YValue -> Doc -> Doc
listInsert parent index values doc =
    let
        shared =
            getShared parent doc
    in
    if index - shared.length > 0 then
        fail "the index is past the end of the list" doc

    else if index == 0 then
        listInsertAfter parent -1 values (Markers.update parent index (List.length values) doc)

    else
        let
            (Found reference split) =
                case Markers.find parent index doc of
                    Markers.At marker found ->
                        if index - marker.index == 0 then
                            -- the undeleted item to the left, so that the index can decrease
                            let
                                previous =
                                    undeletedLeft (getItem marker.p found).left found

                                rest =
                                    if previous >= 0 && isCountable (getItem previous found) then
                                        (getItem previous found).length

                                    else
                                        0
                            in
                            referenceItem previous rest found

                        else
                            referenceItem marker.p (index - marker.index) found

                    Markers.NoMarker ->
                        referenceItem shared.start index doc
        in
        listInsertAfter parent reference values (Markers.update parent index (List.length values) split)


undeletedLeft : Int -> Doc -> Int
undeletedLeft index doc =
    if index < 0 then
        index

    else
        let
            item =
                getItem index doc
        in
        if isDeleted item then
            undeletedLeft item.left doc

        else
            index


{-| The item that ends `rest` units after the start of an item. An item in which they end is split.
-}
referenceItem : Int -> Int -> Doc -> Found
referenceItem index rest doc =
    if index < 0 then
        Found index doc

    else
        let
            item =
                getItem index doc

            length =
                visibleLength item
        in
        if isDeleted item || not (isCountable item) then
            referenceItem item.right rest doc

        else if rest - length == 0 then
            Found index doc

        else if rest - length < 0 then
            let
                (Found _ split) =
                    Store.getItemCleanStart { client = item.id.client, clock = item.id.clock + rest } doc
            in
            Found index split

        else
            referenceItem item.right (rest - length) doc



-- DELETION


delete : Int -> Doc -> Doc
delete index doc =
    let
        item =
            getItem index doc
    in
    if isDeleted item then
        doc

    else
        let
            parent =
                getShared item.parent doc

            shortened =
                if isListItem item && isCountable item then
                    setShared item.parent
                        { kind = parent.kind
                        , item = parent.item
                        , map = parent.map
                        , start = parent.start
                        , length = parent.length - item.length
                        , markers = parent.markers
                        , prelim = parent.prelim
                        }
                        doc

                else
                    doc

            marked =
                setItem index (setInfo (item.info + 4) item) shortened

            noted =
                setTransaction (addToDeleteSet item.id.client item.id.clock item.length marked.transaction) marked

            changed =
                addChangedType item.parent item.parentSub noted
        in
        case item.content of
            Type shared ->
                deleteType shared changed

            _ ->
                changed


deleteType : Int -> Doc -> Doc
deleteType index doc =
    let
        shared =
            getShared index doc

        emptied =
            Dict.foldl (\_ child current -> deleteChild child current)
                (deleteChildren shared.start doc)
                shared.map

        transaction =
            emptied.transaction
    in
    setTransaction { transaction | changed = Dict.remove index transaction.changed } emptied


deleteChildren : Int -> Doc -> Doc
deleteChildren index doc =
    if index < 0 then
        doc

    else
        deleteChildren (getItem index doc).right (deleteChild index doc)


deleteChild : Int -> Doc -> Doc
deleteChild index doc =
    let
        child =
            getItem index doc
    in
    if not (isDeleted child) then
        delete index doc

    else if child.id.clock - stateBefore child.id.client doc.transaction < 0 then
        -- This will be gc'd later. It is not in the delete set, so merging it is noted here.
        Store.noteMerge index doc

    else
        doc


{-| Drops the content of a deleted item. When its parent is dropped as well, the item becomes a
collected struct.
-}
gc : Int -> Bool -> Doc -> Doc
gc index parentGcd doc =
    let
        item =
            getItem index doc

        emptied =
            case item.content of
                Type sharedIndex ->
                    let
                        shared =
                            getShared sharedIndex doc

                        collected =
                            Dict.foldl (\_ child current -> gcLeft child current)
                                (gcRight shared.start doc)
                                shared.map
                    in
                    setShared sharedIndex { shared | start = -1, map = Dict.empty } collected

                _ ->
                    doc
    in
    if not (isDeleted item) then
        fail "an item that is not deleted is collected" doc

    else if parentGcd then
        Store.replaceStruct item (makeCollected item.id item.length) emptied

    else
        setItem index (setContent (Deleted item.length) item.length item.right item) emptied


gcRight : Int -> Doc -> Doc
gcRight index doc =
    if index < 0 then
        doc

    else
        gcRight (getItem index doc).right (gc index True doc)


gcLeft : Int -> Doc -> Doc
gcLeft index doc =
    if index < 0 then
        doc

    else
        gcLeft (getItem index doc).left (gc index True doc)



-- MERGING


mergeContent : Content -> Content -> Maybe Content
mergeContent left right =
    case left of
        Str a ->
            case right of
                Str b ->
                    Just (Str (a ++ b))

                _ ->
                    Nothing

        Any a ->
            case right of
                Any b ->
                    Just (Any (Array.append a b))

                _ ->
                    Nothing

        Deleted a ->
            case right of
                Deleted b ->
                    Just (Deleted (a + b))

                _ ->
                    Nothing

        _ ->
            Nothing


{-| Appends the struct `rightIndex` to the struct `leftIndex` when they are contiguous in every
respect.
-}
mergeWith : Int -> Int -> Doc -> Maybe Doc
mergeWith leftIndex rightIndex doc =
    let
        left =
            getItem leftIndex doc

        right =
            getItem rightIndex doc
    in
    if and 4 left.info - and 4 right.info /= 0 then
        Nothing

    else if isCollected left || isCollected right then
        if isCollected left && isCollected right then
            Just (setItem leftIndex (setContent Collected (left.length + right.length) -1 left) doc)

        else
            Nothing

    else if
        (right.origin.client - left.id.client == 0)
            && (right.origin.clock - left.id.clock - left.length + 1 == 0)
            && (left.right - rightIndex == 0)
            && sameId left.rightOrigin right.rightOrigin
            && (left.id.client - right.id.client == 0)
            && (left.id.clock + left.length - right.id.clock == 0)
            && (left.redone.client < 0)
            && (right.redone.client < 0)
    then
        case mergeContent left.content right.content of
            Just content ->
                let
                    kept =
                        if isKept right then
                            setInfo (or 1 left.info) left

                        else
                            left

                    merged =
                        setItem leftIndex
                            (setContent content (left.length + right.length) right.right kept)
                            (moveMarkers leftIndex left rightIndex doc)
                in
                Just
                    (if right.right >= 0 then
                        setItem right.right (setLeft leftIndex (getItem right.right merged)) merged

                     else
                        merged
                    )

            Nothing ->
                Nothing

    else
        Nothing


{-| The right item is going to be forgotten: its markers move to the left one.
-}
moveMarkers : Int -> Item -> Int -> Doc -> Doc
moveMarkers leftIndex left rightIndex doc =
    let
        markers =
            (getShared left.parent doc).markers
    in
    if List.any (\marker -> marker.p - rightIndex == 0) markers then
        setMarkers left.parent
            (List.map
                (\marker ->
                    if marker.p - rightIndex == 0 then
                        { p = leftIndex, index = marker.index - visibleLength left, timestamp = marker.timestamp }

                    else
                        marker
                )
                markers
            )
            doc

    else
        doc



-- ENCODING


contentRef : Content -> Int
contentRef content =
    case content of
        Collected ->
            0

        Deleted _ ->
            1

        Str _ ->
            4

        Type _ ->
            7

        NewType _ ->
            7

        Any _ ->
            8


writeId : Id -> Encoder -> Encoder
writeId id encoder =
    Encoder.writeVarUint id.clock (Encoder.writeVarUint id.client encoder)


writeContent : Content -> Int -> Doc -> Encoder -> Encoder
writeContent content offset doc encoder =
    case content of
        Deleted len ->
            Encoder.writeVarUint (len - offset) encoder

        Str str ->
            Encoder.writeVarString
                (if offset == 0 then
                    str

                 else
                    String.dropLeft offset str
                )
                encoder

        Any arr ->
            let
                values =
                    if offset == 0 then
                        arr

                    else
                        Array.slice offset (Array.length arr) arr
            in
            Array.foldl Encoder.writeAny (Encoder.writeVarUint (Array.length values) encoder) values

        Type index ->
            Encoder.writeVarUint (kindRef (getShared index doc).kind) encoder

        NewType kind ->
            Encoder.writeVarUint (kindRef kind) encoder

        Collected ->
            encoder


kindRef : Kind -> Int
kindRef kind =
    case kind of
        ListKind ->
            0

        MapKind ->
            1

        TextKind ->
            2


{-| The name under which a root type is shared.
-}
rootKey : Int -> List ( String, Int ) -> String
rootKey index entries =
    case entries of
        ( key, shared ) :: rest ->
            if shared - index == 0 then
                key

            else
                rootKey index rest

        [] ->
            ""


write : Int -> Int -> Doc -> Encoder -> Encoder
write index offset doc encoder =
    let
        item =
            getItem index doc
    in
    if isCollected item then
        Encoder.writeVarUint (item.length - offset) (Encoder.write 0 encoder)

    else
        let
            origin =
                if offset > 0 then
                    { client = item.id.client, clock = item.id.clock + offset - 1 }

                else
                    item.origin

            hasOrigin =
                origin.client >= 0

            hasRightOrigin =
                item.rightOrigin.client >= 0

            flag present bit =
                if present then
                    bit

                else
                    0

            info =
                or (or (contentRef item.content) (flag hasOrigin 128))
                    (or (flag hasRightOrigin 64) (flag (not (isListItem item)) 32))

            withOrigin =
                if hasOrigin then
                    writeId origin (Encoder.write info encoder)

                else
                    Encoder.write info encoder

            withRightOrigin =
                if hasRightOrigin then
                    writeId item.rightOrigin withOrigin

                else
                    withOrigin

            withParent =
                if hasOrigin || hasRightOrigin then
                    withRightOrigin

                else
                    let
                        parentItem =
                            (getShared item.parent doc).item

                        named =
                            if parentItem >= 0 then
                                writeId (getItem parentItem doc).id (Encoder.writeVarUint 0 withRightOrigin)

                            else
                                Encoder.writeVarString (rootKey item.parent (Dict.toList doc.share))
                                    (Encoder.writeVarUint 1 withRightOrigin)
                    in
                    case item.parentSub of
                        Just key ->
                            Encoder.writeVarString key named

                        Nothing ->
                            named
        in
        writeContent item.content offset doc withParent
