module ImmutableMap exposing (Map, empty, foldl, get, has, hashInt, hashText, insert, remove, size, update)

{-| Map.js of Immutable.js 5.2.1 for `Int` values: a persistent hash trie, 32 ways per level. An
update copies the path to the changed leaf.

Elm cannot change a value in place. So there are no owner ids, a `withMutations` session is a
sequence of persistent updates, and reads return the map with any newly built collision index.

-}

import Array exposing (Array)
import Bitwise
import Dict exposing (Dict)
import Slots


type alias Hashers key =
    { primary : key -> Int, secondary : key -> Int }


type Map key
    = Map (Hashers key) Int (Node key)


type alias Index =
    Dict Int (List Int)


type alias Entry key =
    { key : key, value : Int }


type Node key
    = Empty
    | ArrayMap (Array (Entry key))
      -- The bitmap says which slots exist.
    | BitmapIndexed Int (Array (Node key))
      -- The number of children, and 32 slots.
    | HashArrayMap Int (Array (Node key))
    | HashCollision Int (Array (Entry key)) (Maybe Index)
    | Value Int (Entry key)


type Change
    = Set Int
    | Remove


{-| What an update makes of a node. The number is the change of the map's size.
-}
type Updated key
    = Same
    | Updated Int (Node key)


maxArrayMapSize : Int
maxArrayMapSize =
    8


maxBitmapIndexedSize : Int
maxBitmapIndexedSize =
    16


minHashArrayMapSize : Int
minHashArrayMapSize =
    8



-- HASHES


{-| Copies the sign bit into bit 30, so every hash is a 31-bit small integer.
-}
smi : Int -> Int
smi n =
    Bitwise.or (Bitwise.and 0x40000000 (Bitwise.shiftRightZfBy 1 n)) (Bitwise.and 0xBFFFFFFF n)


{-| `hashString`, the JVM's string hash.
-}
hashText : Hashers String
hashText =
    { primary = polynomial 31 >> smi, secondary = polynomial 0x9E37 }


polynomial : Int -> String -> Int
polynomial base =
    String.foldl (\char hashed -> Bitwise.or 0 (base * hashed + Char.toCode char)) 0


hashInt : Hashers Int
hashInt =
    { primary = smi, secondary = smi }



-- MAPS


{-| An empty map for keys with the hash function.
-}
empty : Hashers key -> Map key
empty hash =
    Map hash 0 Empty


size : Map key -> Int
size (Map _ count _) =
    count


get : key -> Int -> Map key -> ( Int, Map key )
get key notSet map =
    let
        ( entry, indexed ) =
            find key map
    in
    ( Maybe.withDefault notSet (Maybe.map .value entry), indexed )


has : key -> Map key -> ( Bool, Map key )
has key map =
    let
        ( entry, indexed ) =
            find key map
    in
    ( entry /= Nothing, indexed )


insert : key -> Int -> Map key -> Map key
insert key value map =
    change key (Set value) map


remove : key -> Map key -> Map key
remove key map =
    change key Remove map


update : key -> Int -> (Int -> Int) -> Map key -> Map key
update key notSet updater map =
    let
        ( value, indexed ) =
            get key notSet map

        updated =
            updater value
    in
    if updated - value == 0 then
        indexed

    else
        insert key updated indexed


{-| `updateMap`
-}
change : key -> Change -> Map key -> Map key
change key op ((Map hash count root) as map) =
    case root of
        Empty ->
            case op of
                Set value ->
                    Map hash 1 (ArrayMap (Array.push { key = key, value = value } Array.empty))

                Remove ->
                    map

        _ ->
            case updateRoot hash key op root of
                Same ->
                    map

                Updated growth newRoot ->
                    Map hash (count + growth) newRoot


foldl : (key -> Int -> result -> result) -> result -> Map key -> result
foldl step result (Map _ _ root) =
    foldNode step root result



-- NODES


isLeaf : Node key -> Bool
isLeaf node =
    case node of
        Value _ _ ->
            True

        HashCollision _ _ _ ->
            True

        _ ->
            False


{-| The position of the key from idx on, or the number of entries.
-}
scan : key -> Int -> Array (Entry key) -> Int
scan key idx entries =
    case Array.get idx entries of
        Just entry ->
            if entry.key == key then
                idx

            else
                scan key (idx + 1) entries

        Nothing ->
            idx


buildIndex : (key -> Int) -> Array (Entry key) -> Index
buildIndex secondary entries =
    let
        add entry ( i, index ) =
            ( i - 1
            , Dict.update (secondary entry.key) (\positions -> Just (i :: Maybe.withDefault [] positions)) index
            )
    in
    Tuple.second (Array.foldr add ( Array.length entries - 1, Dict.empty ) entries)


position : (key -> Int) -> key -> Array (Entry key) -> Maybe Index -> Int
position secondary key entries index =
    case index of
        Nothing ->
            scan key 0 entries

        Just buckets ->
            checkPositions key entries (Maybe.withDefault [] (Dict.get (secondary key) buckets))


checkPositions : key -> Array (Entry key) -> List Int -> Int
checkPositions key entries positions =
    case positions of
        [] ->
            Array.length entries

        i :: rest ->
            case Array.get i entries of
                Just entry ->
                    if entry.key == key then
                        i

                    else
                        checkPositions key entries rest

                Nothing ->
                    checkPositions key entries rest


{-| Only the first read of a large collision bucket replaces nodes along its path.
-}
type Lookup key
    = Found (Maybe (Entry key))
    | Indexed (Maybe (Entry key)) (Node key)


find : key -> Map key -> ( Maybe (Entry key), Map key )
find key ((Map hash count root) as map) =
    let
        keyHash =
            case root of
                BitmapIndexed _ _ ->
                    hash.primary key

                HashArrayMap _ _ ->
                    hash.primary key

                _ ->
                    0
    in
    case findAt hash.secondary 0 keyHash key root of
        Found entry ->
            ( entry, map )

        Indexed entry indexed ->
            ( entry, Map hash count indexed )


findAt : (key -> Int) -> Int -> Int -> key -> Node key -> Lookup key
findAt secondary shift keyHash key node =
    case node of
        Empty ->
            Found Nothing

        ArrayMap entries ->
            Found (Array.get (scan key 0 entries) entries)

        BitmapIndexed bitmap nodes ->
            let
                bit =
                    Bitwise.shiftLeftBy (Slots.slotOf shift keyHash) 1

                idx =
                    popCount (Bitwise.and bitmap (bit - 1))
            in
            if Bitwise.and bitmap bit == 0 then
                Found Nothing

            else
                case findAt secondary (shift + 5) keyHash key (Slots.at idx Empty nodes) of
                    Indexed entry child ->
                        Indexed entry (BitmapIndexed bitmap (Array.set idx child nodes))

                    found ->
                        found

        HashArrayMap count nodes ->
            let
                idx =
                    Slots.slotOf shift keyHash
            in
            case findAt secondary (shift + 5) keyHash key (Slots.at idx Empty nodes) of
                Indexed entry child ->
                    Indexed entry (HashArrayMap count (Array.set idx child nodes))

                found ->
                    found

        HashCollision nodeHash entries index ->
            case index of
                Nothing ->
                    if Array.length entries >= 16 then
                        let
                            built =
                                Just (buildIndex secondary entries)
                        in
                        Indexed (Array.get (position secondary key entries built) entries) (HashCollision nodeHash entries built)

                    else
                        Found (Array.get (scan key 0 entries) entries)

                Just _ ->
                    Found (Array.get (position secondary key entries index) entries)

        Value _ entry ->
            if entry.key == key then
                Found (Just entry)

            else
                Found Nothing


{-| An update from the root, which computes the hash of the key when a node needs it.
-}
updateRoot : Hashers key -> key -> Change -> Node key -> Updated key
updateRoot hash key op root =
    case root of
        ArrayMap entries ->
            updateArrayMap hash key op entries

        Value _ _ ->
            updateNode hash 0 0 key op root

        _ ->
            updateNode hash 0 (hash.primary key) key op root


updateArrayMap : Hashers key -> key -> Change -> Array (Entry key) -> Updated key
updateArrayMap hash key op entries =
    let
        idx =
            scan key 0 entries

        length =
            Array.length entries
    in
    case op of
        Remove ->
            if idx - length == 0 then
                Same

            else if length == 1 then
                Updated -1 Empty

            else
                Updated -1 (ArrayMap (swapPop idx entries))

        Set value ->
            case Array.get idx entries of
                Just current ->
                    if current.value - value == 0 then
                        Same

                    else
                        Updated 0 (ArrayMap (Array.set idx { key = key, value = value } entries))

                Nothing ->
                    if length >= maxArrayMapSize then
                        Updated 1 (createNodes hash { key = key, value = value } entries)

                    else
                        Updated 1 (ArrayMap (Array.push { key = key, value = value } entries))


{-| Moves the last entry into the gap of a removed one.
-}
swapPop : Int -> Array (Entry key) -> Array (Entry key)
swapPop idx entries =
    case Array.get (Array.length entries - 1) entries of
        Just last ->
            Array.slice 0 -1 (Array.set idx last entries)

        Nothing ->
            entries


updateNode : Hashers key -> Int -> Int -> key -> Change -> Node key -> Updated key
updateNode hash shift keyHash key op node =
    case node of
        Empty ->
            case op of
                Set value ->
                    Updated 1 (Value keyHash { key = key, value = value })

                Remove ->
                    Same

        BitmapIndexed bitmap nodes ->
            let
                frag =
                    Slots.slotOf shift keyHash

                bit =
                    Bitwise.shiftLeftBy frag 1

                idx =
                    popCount (Bitwise.and bitmap (bit - 1))
            in
            if Bitwise.and bitmap bit == 0 then
                case updateNode hash (shift + 5) keyHash key op Empty of
                    Same ->
                        Same

                    Updated growth added ->
                        Updated growth
                            (if Array.length nodes - maxBitmapIndexedSize >= 0 then
                                expandNodes nodes bitmap frag added

                             else
                                BitmapIndexed (Bitwise.or bitmap bit) (Slots.insertAt idx added nodes)
                            )

            else
                case updateNode hash (shift + 5) keyHash key op (Slots.at idx Empty nodes) of
                    Same ->
                        Same

                    Updated growth child ->
                        Updated growth (replaceChild bitmap bit idx child nodes)

        HashArrayMap count nodes ->
            let
                idx =
                    Slots.slotOf shift keyHash

                child =
                    Slots.at idx Empty nodes
            in
            case updateNode hash (shift + 5) keyHash key op child of
                Same ->
                    Same

                Updated growth newChild ->
                    Updated growth
                        (case newChild of
                            Empty ->
                                if count - 1 < minHashArrayMapSize then
                                    packNodes nodes idx 31 0 []

                                else
                                    HashArrayMap (count - 1) (Array.set idx Empty nodes)

                            _ ->
                                HashArrayMap (countWith child count) (Array.set idx newChild nodes)
                        )

        HashCollision nodeHash entries index ->
            updateHashCollision hash.secondary index nodeHash shift keyHash key op entries node

        Value nodeHash entry ->
            let
                keyMatch =
                    entry.key == key
            in
            case op of
                Remove ->
                    if keyMatch then
                        Updated -1 Empty

                    else
                        Same

                Set value ->
                    if keyMatch then
                        if entry.value - value == 0 then
                            Same

                        else
                            Updated 0 (Value nodeHash { key = key, value = value })

                    else
                        Updated 1 (mergeIntoNode node nodeHash shift (hash.primary key) { key = key, value = value })

        ArrayMap entries ->
            updateArrayMap hash key op entries


{-| The number of children once the child is there.
-}
countWith : Node key -> Int -> Int
countWith child count =
    case child of
        Empty ->
            count + 1

        _ ->
            count


{-| A bitmap node with a new child in an existing slot. A leaf without siblings replaces its parent.
-}
replaceChild : Int -> Int -> Int -> Node key -> Array (Node key) -> Node key
replaceChild bitmap bit idx child nodes =
    let
        length =
            Array.length nodes
    in
    case child of
        Empty ->
            let
                sibling =
                    Slots.at (Bitwise.xor idx 1) Empty nodes
            in
            if length == 2 && isLeaf sibling then
                sibling

            else
                BitmapIndexed (Bitwise.xor bitmap bit) (Slots.removeAt idx nodes)

        _ ->
            if length == 1 && isLeaf child then
                child

            else
                BitmapIndexed bitmap (Array.set idx child nodes)


updateHashCollision : (key -> Int) -> Maybe Index -> Int -> Int -> Int -> key -> Change -> Array (Entry key) -> Node key -> Updated key
updateHashCollision secondary index nodeHash shift keyHash key op entries node =
    if keyHash - nodeHash == 0 then
        let
            idx =
                position secondary key entries index

            length =
                Array.length entries
        in
        case op of
            Remove ->
                if idx - length == 0 then
                    Same

                else if length == 2 then
                    case Array.get (Bitwise.xor idx 1) entries of
                        Just left ->
                            Updated -1 (Value keyHash left)

                        Nothing ->
                            Same

                else
                    Updated -1 (HashCollision keyHash (swapPop idx entries) Nothing)

            Set value ->
                case Array.get idx entries of
                    Just current ->
                        if current.value - value == 0 then
                            Same

                        else
                            Updated 0 (HashCollision keyHash (Array.set idx { key = key, value = value } entries) Nothing)

                    Nothing ->
                        Updated 1 (HashCollision keyHash (Array.push { key = key, value = value } entries) Nothing)

    else
        case op of
            Remove ->
                Same

            Set value ->
                Updated 1 (mergeIntoNode node nodeHash shift keyHash { key = key, value = value })


{-| Puts a leaf and a new entry under a common node. Only a value node can meet its own hash here.
-}
mergeIntoNode : Node key -> Int -> Int -> Int -> Entry key -> Node key
mergeIntoNode node nodeHash shift keyHash entry =
    case node of
        Value _ first ->
            if nodeHash - keyHash == 0 then
                HashCollision keyHash (Array.fromList [ first, entry ]) Nothing

            else
                branch node nodeHash shift keyHash entry

        _ ->
            branch node nodeHash shift keyHash entry


branch : Node key -> Int -> Int -> Int -> Entry key -> Node key
branch node nodeHash shift keyHash entry =
    let
        idx1 =
            Slots.slotOf shift nodeHash

        idx2 =
            Slots.slotOf shift keyHash

        bitmap =
            Bitwise.or (Bitwise.shiftLeftBy idx1 1) (Bitwise.shiftLeftBy idx2 1)
    in
    if idx1 - idx2 == 0 then
        BitmapIndexed bitmap (Array.fromList [ branch node nodeHash (shift + 5) keyHash entry ])

    else if idx1 - idx2 < 0 then
        BitmapIndexed bitmap (Array.fromList [ node, Value keyHash entry ])

    else
        BitmapIndexed bitmap (Array.fromList [ Value keyHash entry, node ])


{-| Replaces a full array map by a trie.
-}
createNodes : Hashers key -> Entry key -> Array (Entry key) -> Node key
createNodes hash added entries =
    Array.foldl
        (\entry root ->
            case updateRoot hash entry.key (Set entry.value) root of
                Same ->
                    root

                Updated _ newRoot ->
                    newRoot
        )
        (Value (hash.primary added.key) added)
        entries


{-| Collects the children from slot i down, without the excluded one.
-}
packNodes : Array (Node key) -> Int -> Int -> Int -> List (Node key) -> Node key
packNodes nodes excluding i bitmap packed =
    if i < 0 then
        BitmapIndexed bitmap (Array.fromList packed)

    else if i - excluding == 0 then
        packNodes nodes excluding (i - 1) bitmap packed

    else
        case Slots.at i Empty nodes of
            Empty ->
                packNodes nodes excluding (i - 1) bitmap packed

            node ->
                packNodes nodes excluding (i - 1) (Bitwise.or bitmap (Bitwise.shiftLeftBy i 1)) (node :: packed)


expandNodes : Array (Node key) -> Int -> Int -> Node key -> Node key
expandNodes nodes bitmap including node =
    let
        count =
            Array.length nodes
    in
    HashArrayMap (count + 1) (Array.set including node (Array.fromList (expand nodes bitmap 31 (count - 1) [])))


{-| Lists slot i and the ones below it, of which the last is the child at position idx.
-}
expand : Array (Node key) -> Int -> Int -> Int -> List (Node key) -> List (Node key)
expand nodes bitmap i idx expanded =
    if i < 0 then
        expanded

    else if Bitwise.and 1 (Bitwise.shiftRightZfBy i bitmap) == 0 then
        expand nodes bitmap (i - 1) idx (Empty :: expanded)

    else
        expand nodes bitmap (i - 1) (idx - 1) (Slots.at idx Empty nodes :: expanded)


popCount : Int -> Int
popCount bits =
    let
        pairs =
            bits - Bitwise.and 0x55555555 (Bitwise.shiftRightBy 1 bits)

        nibbles =
            Bitwise.and 0x33333333 pairs + Bitwise.and 0x33333333 (Bitwise.shiftRightBy 2 pairs)

        bytes =
            Bitwise.and 0x0F0F0F0F (nibbles + Bitwise.shiftRightBy 4 nibbles)

        halves =
            bytes + Bitwise.shiftRightBy 8 bytes
    in
    Bitwise.and 0x7F (halves + Bitwise.shiftRightBy 16 halves)


foldNode : (key -> Int -> result -> result) -> Node key -> result -> result
foldNode step node result =
    case node of
        Empty ->
            result

        ArrayMap entries ->
            foldEntries step entries result

        HashCollision _ entries _ ->
            foldEntries step entries result

        BitmapIndexed _ nodes ->
            Array.foldl (foldNode step) result nodes

        HashArrayMap _ nodes ->
            Array.foldl (foldNode step) result nodes

        Value _ entry ->
            step entry.key entry.value result


foldEntries : (key -> Int -> result -> result) -> Array (Entry key) -> result -> result
foldEntries step entries result =
    Array.foldl (\entry folded -> step entry.key entry.value folded) result entries
