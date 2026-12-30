module Fragment exposing
    ( append
    , child
    , childCount
    , children
    , cut
    , cutByIndex
    , cutNode
    , empty
    , findIndex
    , firstChild
    , fromArray
    , fromJoined
    , lastChild
    , nodeSize
    , nodeToString
    , push
    , replaceChild
    , sameMarkup
    , singleton
    , toString
    , withMarks
    )

{-| Lists of sibling nodes, and what they need to know of a node.
-}

import Array exposing (Array)
import Arrays
import Error exposing (Error(..))
import Model exposing (Body(..), Fragment, Mark, Node)
import Text


empty : Fragment
empty =
    { nodes = Array.empty, size = 0 }


singleton : Node -> Fragment
singleton node =
    { nodes = Array.fromList [ node ], size = nodeSize node }


{-| Joins adjacent text nodes with the same marks.
-}
fromArray : Array Node -> Fragment
fromArray nodes =
    fromJoined (Array.foldl push Array.empty nodes)


{-| Takes nodes that have no text to join.
-}
fromJoined : Array Node -> Fragment
fromJoined nodes =
    { nodes = nodes, size = Array.foldl (\node size -> size + nodeSize node) 0 nodes }


{-| Adds a node, or joins it with the text at the end.
-}
push : Node -> Array Node -> Array Node
push node nodes =
    case Maybe.andThen (\last -> joinText last node) (Arrays.last nodes) of
        Just joined ->
            Array.set (Array.length nodes - 1) joined nodes

        Nothing ->
            Array.push node nodes


joinText : Node -> Node -> Maybe Node
joinText before after =
    case ( before.body, after.body ) of
        ( Text start, Text end ) ->
            if sameMarkup before after then
                Just { before | body = Text (start ++ end) }

            else
                Nothing

        _ ->
            Nothing


{-| The number of positions that a node takes up in its parent.
-}
nodeSize : Node -> Int
nodeSize node =
    case node.body of
        Text text ->
            String.length text

        Children content ->
            if Model.isLeaf node.type_ then
                1

            else
                content.size + 2


sameMarkup : Node -> Node -> Bool
sameMarkup a b =
    a.type_.id == b.type_.id && a.attrs == b.attrs && a.marks == b.marks


withMarks : Array Mark -> Node -> Node
withMarks marks node =
    { node | marks = marks }


childCount : Fragment -> Int
childCount fragment =
    Array.length fragment.nodes


children : Fragment -> List Node
children fragment =
    Array.toList fragment.nodes


child : Int -> Fragment -> Maybe Node
child index fragment =
    Array.get index fragment.nodes


firstChild : Fragment -> Maybe Node
firstChild =
    child 0


lastChild : Fragment -> Maybe Node
lastChild fragment =
    child (childCount fragment - 1) fragment


{-| Joins the text at the end of `first` with the text at the start of `second`.
-}
append : Fragment -> Fragment -> Fragment
append first second =
    if second.size == 0 then
        first

    else if first.size == 0 then
        second

    else
        { nodes =
            case Maybe.andThen identity (Maybe.map2 joinText (lastChild first) (firstChild second)) of
                Just joined ->
                    Array.append
                        (Array.set (childCount first - 1) joined first.nodes)
                        (Array.slice 1 (childCount second) second.nodes)

                Nothing ->
                    Array.append first.nodes second.nodes
        , size = first.size + second.size
        }


cut : Int -> Int -> Fragment -> Fragment
cut from to fragment =
    if from == 0 && to == fragment.size then
        fragment

    else if to <= from then
        empty

    else
        fromJoined (cutChildren from to 0 0 Array.empty fragment)


{-| Adds the nodes in the range, from the child at `index` on, which starts at `pos`.
-}
cutChildren : Int -> Int -> Int -> Int -> Array Node -> Fragment -> Array Node
cutChildren from to index pos taken fragment =
    case child index fragment of
        Just node ->
            let
                end =
                    pos + nodeSize node
            in
            if pos >= to then
                taken

            else if end <= from then
                cutChildren from to (index + 1) end taken fragment

            else if pos < from || end > to then
                cutChildren from to (index + 1) end (Array.push (cutNode (from - pos) (to - pos) node) taken) fragment

            else
                cutChildren from to (index + 1) end (Array.push node taken) fragment

        Nothing ->
            taken


{-| Takes positions that are relative to the start of the node, and can be outside of it.
-}
cutNode : Int -> Int -> Node -> Node
cutNode from to node =
    case node.body of
        Text text ->
            { node | body = Text (String.slice (max 0 from) (max 0 to) text) }

        Children content ->
            { node | body = Children (cut (max 0 (from - 1)) (min content.size (to - 1)) content) }


cutByIndex : Int -> Int -> Fragment -> Fragment
cutByIndex from to fragment =
    if from == 0 && to == childCount fragment then
        fragment

    else
        let
            nodes =
                Array.slice from to fragment.nodes
        in
        fromJoined nodes


replaceChild : Int -> Node -> Fragment -> Fragment
replaceChild index node fragment =
    case child index fragment of
        Just current ->
            { nodes = Array.set index node fragment.nodes
            , size = fragment.size + nodeSize node - nodeSize current
            }

        Nothing ->
            fragment


{-| The index of the child at or after a position, and where it starts.
-}
findIndex : Int -> Fragment -> Result Error { index : Int, offset : Int }
findIndex pos fragment =
    if pos == 0 then
        Ok { index = 0, offset = 0 }

    else if pos == fragment.size then
        Ok { index = childCount fragment, offset = pos }

    else if pos < 0 || pos > fragment.size then
        Err
            (RangeError
                ("Position " ++ String.fromInt pos ++ " outside of fragment (" ++ toString fragment ++ ")")
            )

    else
        Ok (searchIndex pos 0 0 fragment)


searchIndex : Int -> Int -> Int -> Fragment -> { index : Int, offset : Int }
searchIndex pos index start fragment =
    case child index fragment of
        Just node ->
            let
                end =
                    start + nodeSize node
            in
            if end > pos then
                { index = index, offset = start }

            else
                searchIndex pos (index + 1) end fragment

        Nothing ->
            { index = index, offset = start }


toString : Fragment -> String
toString fragment =
    "<" ++ String.join ", " (List.map nodeToString (children fragment)) ++ ">"


nodeToString : Node -> String
nodeToString node =
    let
        name =
            case node.body of
                Text text ->
                    Text.quote text

                Children content ->
                    if content.size > 0 then
                        node.type_.name
                            ++ "("
                            ++ String.join ", " (List.map nodeToString (children content))
                            ++ ")"

                    else
                        node.type_.name
    in
    Array.foldr (\mark inner -> mark.type_.name ++ "(" ++ inner ++ ")") name node.marks
