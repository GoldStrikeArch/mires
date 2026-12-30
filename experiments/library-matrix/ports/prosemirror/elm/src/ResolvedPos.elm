module ResolvedPos exposing
    ( NodeRange
    , ResolvedPos
    , after
    , afterNode
    , before
    , beforeNode
    , blockRange
    , depth
    , doc
    , end
    , index
    , indexAfter
    , marks
    , node
    , nodeAfter
    , nodeBefore
    , parent
    , rangeEnd
    , rangeEndIndex
    , rangeParent
    , rangeStart
    , rangeStartIndex
    , resolve
    , sharedDepth
    , start
    , textOffset
    , toString
    )

{-| Positions with the nodes around them, and flat ranges between two of them.
-}

import Array exposing (Array)
import Arrays
import Error exposing (Error(..))
import Fragment
import Model exposing (Body(..), Mark, Node)


type alias ResolvedPos =
    { pos : Int
    , parentOffset : Int
    , innermost : Level
    , outer : Array Level -- The ancestors of the innermost level by depth.
    }


{-| An ancestor of a position, the index of the child that the position is in or before, and where that
child starts.
-}
type alias Level =
    { node : Node, index : Int, offset : Int }


resolve : Node -> Int -> Result Error ResolvedPos
resolve root pos =
    if pos < 0 || pos > (Model.content root).size then
        Err (RangeError ("Position " ++ String.fromInt pos ++ " out of range"))

    else
        descend pos root 0 pos Array.empty


descend : Int -> Node -> Int -> Int -> Array Level -> Result Error ResolvedPos
descend pos current contentStart parentOffset outer =
    case Fragment.findIndex parentOffset (Model.content current) of
        Err error ->
            Err error

        Ok found ->
            let
                level =
                    { node = current
                    , index = found.index
                    , offset = contentStart + found.offset
                    }

                rest =
                    parentOffset - found.offset

                here =
                    Ok { pos = pos, parentOffset = parentOffset, innermost = level, outer = outer }
            in
            if rest == 0 then
                here

            else
                case Fragment.child found.index (Model.content current) of
                    Just child ->
                        if Model.isText child then
                            here

                        else
                            descend pos child (level.offset + 1) (rest - 1) (Array.push level outer)

                    Nothing ->
                        here


depth : ResolvedPos -> Int
depth resolved =
    Array.length resolved.outer


{-| The level at a depth, or the innermost one when there are not that many.
-}
levelAt : Int -> ResolvedPos -> Level
levelAt wanted resolved =
    Maybe.withDefault resolved.innermost (Array.get wanted resolved.outer)


node : Int -> ResolvedPos -> Node
node at resolved =
    (levelAt at resolved).node


parent : ResolvedPos -> Node
parent resolved =
    resolved.innermost.node


doc : ResolvedPos -> Node
doc =
    node 0


index : Int -> ResolvedPos -> Int
index at resolved =
    (levelAt at resolved).index


{-| The distance to the start of the text node that the position is in.
-}
textOffset : ResolvedPos -> Int
textOffset resolved =
    resolved.pos - resolved.innermost.offset


{-| The index after the position in the ancestor at a depth.
-}
indexAfter : Int -> ResolvedPos -> Int
indexAfter at resolved =
    if at == depth resolved && textOffset resolved == 0 then
        resolved.innermost.index

    else
        index at resolved + 1


{-| Where the content of the ancestor at a depth starts.
-}
start : Int -> ResolvedPos -> Int
start at resolved =
    if at == 0 then
        0

    else
        (levelAt (at - 1) resolved).offset + 1


{-| Where the content of the ancestor at a depth ends.
-}
end : Int -> ResolvedPos -> Int
end at resolved =
    start at resolved + (Model.content (node at resolved)).size


{-| The position before the ancestor at a depth. One more than the depth stands for the position itself.
-}
before : Int -> ResolvedPos -> Result Error Int
before at resolved =
    if at == 0 then
        Err (RangeError "There is no position before the top-level node")

    else
        Ok (beforeNode at resolved)


after : Int -> ResolvedPos -> Result Error Int
after at resolved =
    if at == 0 then
        Err (RangeError "There is no position after the top-level node")

    else
        Ok (afterNode at resolved)


{-| `before` for a depth that is known to be above zero.
-}
beforeNode : Int -> ResolvedPos -> Int
beforeNode at resolved =
    if at > depth resolved then
        resolved.pos

    else
        (levelAt (at - 1) resolved).offset


{-| `after` for a depth that is known to be above zero.
-}
afterNode : Int -> ResolvedPos -> Int
afterNode at resolved =
    if at > depth resolved then
        resolved.pos

    else
        beforeNode at resolved + Fragment.nodeSize (node at resolved)


{-| The node after the position. In a text node it is the rest of it.
-}
nodeAfter : ResolvedPos -> Maybe Node
nodeAfter resolved =
    Fragment.child resolved.innermost.index (Model.content (parent resolved))
        |> Maybe.map
            (\child ->
                if textOffset resolved > 0 then
                    Fragment.cutNode (textOffset resolved) (Fragment.nodeSize child) child

                else
                    child
            )


nodeBefore : ResolvedPos -> Maybe Node
nodeBefore resolved =
    let
        siblings =
            Model.content (parent resolved)
    in
    if textOffset resolved > 0 then
        Fragment.child resolved.innermost.index siblings
            |> Maybe.map (Fragment.cutNode 0 (textOffset resolved))

    else
        Fragment.child (resolved.innermost.index - 1) siblings


{-| The marks that text typed here gets.
-}
marks : ResolvedPos -> Array Mark
marks resolved =
    let
        childAt at =
            Fragment.child at (Model.content (parent resolved))

        here =
            resolved.innermost.index

        inherited main other =
            Array.filter (\mark -> mark.type_.spec.inclusive || Arrays.member mark other) main.marks
    in
    if textOffset resolved > 0 then
        Maybe.withDefault Array.empty (Maybe.map .marks (childAt here))

    else
        case ( childAt (here - 1), childAt here ) of
            ( Just main, Just other ) ->
                inherited main other.marks

            ( Just main, Nothing ) ->
                inherited main Array.empty

            ( Nothing, Just main ) ->
                inherited main Array.empty

            ( Nothing, Nothing ) ->
                Array.empty


{-| The depth of the deepest ancestor that a position is also in.
-}
sharedDepth : Int -> ResolvedPos -> Int
sharedDepth pos resolved =
    let
        search at =
            if at > 0 && (start at resolved > pos || end at resolved < pos) then
                search (at - 1)

            else
                at
    in
    search (depth resolved)


toString : ResolvedPos -> String
toString resolved =
    let
        describe at =
            (node at resolved).type_.name ++ "_" ++ String.fromInt (index (at - 1) resolved)
    in
    String.join "/" (List.map describe (List.range 1 (depth resolved)))
        ++ ":"
        ++ String.fromInt resolved.parentOffset


{-| A flat range of siblings between two positions, at a depth that both share.
-}
type alias NodeRange =
    { from : ResolvedPos, to : ResolvedPos, depth : Int }


{-| The range around two positions in the closest ancestor that `accept` allows. As upstream, `accept`
only counts when the positions are in order.
-}
blockRange : (Node -> Bool) -> ResolvedPos -> ResolvedPos -> Maybe NodeRange
blockRange accept other resolved =
    if other.pos < resolved.pos then
        blockRange (always True) resolved other

    else
        let
            search at =
                if at < 0 then
                    Nothing

                else if other.pos <= end at resolved && accept (node at resolved) then
                    Just { from = resolved, to = other, depth = at }

                else
                    search (at - 1)
        in
        if (parent resolved).type_.inlineContent || resolved.pos == other.pos then
            search (depth resolved - 1)

        else
            search (depth resolved)


rangeStart : NodeRange -> Int
rangeStart range =
    beforeNode (range.depth + 1) range.from


rangeEnd : NodeRange -> Int
rangeEnd range =
    afterNode (range.depth + 1) range.to


rangeParent : NodeRange -> Node
rangeParent range =
    node range.depth range.from


rangeStartIndex : NodeRange -> Int
rangeStartIndex range =
    index range.depth range.from


rangeEndIndex : NodeRange -> Int
rangeEndIndex range =
    indexAfter range.depth range.to
