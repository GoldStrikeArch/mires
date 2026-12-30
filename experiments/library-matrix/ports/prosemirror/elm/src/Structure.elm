module Structure exposing
    ( NodeSpecifier
    , canJoin
    , canSplit
    , dropPoint
    , findWrapping
    , insertPoint
    , join
    , joinPoint
    , lift
    , liftTarget
    , setNodeMarkup
    , split
    , wrap
    )

{-| Changes to the structure around content: lifting, wrapping, splitting and joining.
-}

import Array exposing (Array)
import Arrays
import ContentMatch
import Error exposing (Error(..))
import Fitter
import Fragment
import LineBreaks exposing (LineBreaks(..))
import Marks
import Model exposing (Body(..), ContentMatch, Fragment, Node, NodeType, Schema, Slice)
import Node
import NodeType
import ResolvedPos exposing (NodeRange, ResolvedPos)
import Slice
import Step exposing (Step(..))
import Transform exposing (Transform)
import Value exposing (Attrs)


{-| Which node to make. Without attributes it gets the defaults.
-}
type alias NodeSpecifier =
    { type_ : NodeType, attrs : Maybe Attrs }



-- LIFT


{-| The depth that the content of a range can be lifted to.
-}
liftTarget : Schema -> NodeRange -> Maybe Int
liftTarget schema range =
    let
        content =
            Fragment.cutByIndex (ResolvedPos.rangeStartIndex range)
                (ResolvedPos.rangeEndIndex range)
                (Model.content (ResolvedPos.rangeParent range))

        search depth contentBefore contentAfter =
            let
                node =
                    ResolvedPos.node depth range.from

                childCount =
                    Fragment.childCount (Model.content node)

                index =
                    ResolvedPos.index depth range.from + contentBefore

                endIndex =
                    ResolvedPos.indexAfter depth range.to - contentAfter
            in
            if depth < range.depth && Node.canReplace schema index endIndex content node then
                Just depth

            else if depth == 0 || node.type_.spec.isolating || not (canCut schema node index endIndex) then
                Nothing

            else
                search (depth - 1)
                    (if index > 0 then
                        1

                     else
                        contentBefore
                    )
                    (if endIndex < childCount then
                        1

                     else
                        contentAfter
                    )
    in
    search range.depth 0 0


canCut : Schema -> Node -> Int -> Int -> Bool
canCut schema node start end =
    let
        childCount =
            Fragment.childCount (Model.content node)
    in
    (start == 0 || Node.canReplace schema start childCount Fragment.empty node)
        && (end == childCount || Node.canReplace schema 0 end Fragment.empty node)


{-| The copies of the ancestors that a lift splits off on one side of the range, how many of them there are,
and by how many positions the replaced range grows on that side.
-}
type alias Side =
    { content : Fragment, open : Int, extra : Int }


{-| Moves the content of a range out of its parents up to a depth, splitting them where needed.
-}
lift : NodeRange -> Int -> Transform -> Result Error Transform
lift range target =
    let
        ( gapStart, gapEnd ) =
            ( ResolvedPos.rangeStart range, ResolvedPos.rangeEnd range )

        side hasContent pos =
            List.foldr
                (\depth { content, open, extra } ->
                    if open > 0 || hasContent depth then
                        { content = Fragment.singleton (Node.copy content (ResolvedPos.node depth pos))
                        , open = open + 1
                        , extra = extra
                        }

                    else
                        { content = content, open = open, extra = extra + 1 }
                )
                { content = Fragment.empty, open = 0, extra = 0 }
                (List.range (target + 1) range.depth)

        before =
            side (\depth -> ResolvedPos.index depth range.from > 0) range.from

        after =
            side (\depth -> ResolvedPos.afterNode (depth + 1) range.to < ResolvedPos.end depth range.to) range.to
    in
    replaceAround
        { from = gapStart - before.extra
        , to = gapEnd + after.extra
        , gapFrom = gapStart
        , gapTo = gapEnd
        , slice =
            { content = Fragment.append before.content after.content
            , openStart = before.open
            , openEnd = after.open
            }
        , insert = before.content.size - before.open
        }


replaceAround :
    { from : Int, to : Int, gapFrom : Int, gapTo : Int, slice : Slice, insert : Int }
    -> Transform
    -> Result Error Transform
replaceAround { from, to, gapFrom, gapTo, slice, insert } =
    Transform.step
        (ReplaceAround
            { from = from
            , to = to
            , gapFrom = gapFrom
            , gapTo = gapTo
            , slice = slice
            , insert = insert
            , structure = True
            }
        )



-- WRAP


{-| The wrappers that let a node of a type be put around a range, including that node, the outermost first.
-}
findWrapping : Schema -> NodeRange -> NodeSpecifier -> Maybe (Array NodeSpecifier)
findWrapping schema range specifier =
    let
        withDefaults =
            Array.map (\type_ -> { type_ = type_, attrs = Nothing })
    in
    findWrappingOutside schema range specifier.type_
        |> Maybe.andThen
            (\around ->
                findWrappingInside schema range specifier.type_
                    |> Maybe.map (\inside -> Array.append (Array.push specifier (withDefaults around)) (withDefaults inside))
            )


findWrappingOutside : Schema -> NodeRange -> NodeType -> Maybe (Array NodeType)
findWrappingOutside schema range type_ =
    let
        parent =
            ResolvedPos.rangeParent range

        ( start, end ) =
            ( ResolvedPos.rangeStartIndex range, ResolvedPos.rangeEndIndex range )

        fits around =
            Node.canReplaceWith schema start end (Maybe.withDefault type_ (Array.get 0 around)) Array.empty parent
    in
    Node.contentMatchAt schema start parent
        |> Maybe.andThen (ContentMatch.findWrapping schema type_)
        |> filterMaybe fits


findWrappingInside : Schema -> NodeRange -> NodeType -> Maybe (Array NodeType)
findWrappingInside schema range type_ =
    let
        content =
            Model.content (ResolvedPos.rangeParent range)

        ( start, end ) =
            ( ResolvedPos.rangeStartIndex range, ResolvedPos.rangeEndIndex range )

        fits inside =
            Maybe.withDefault type_ (Arrays.last inside)
                |> .contentMatch
                |> ContentMatch.matchFragment schema start end content
                |> endsValidly
    in
    Fragment.child start content
        |> Maybe.andThen (\first -> ContentMatch.findWrapping schema first.type_ type_.contentMatch)
        |> filterMaybe fits


endsValidly : Maybe ContentMatch -> Bool
endsValidly match =
    Maybe.withDefault False (Maybe.map .validEnd match)


filterMaybe : (a -> Bool) -> Maybe a -> Maybe a
filterMaybe accept =
    Maybe.andThen
        (\value ->
            if accept value then
                Just value

            else
                Nothing
        )


{-| Puts nodes around a range, the outermost first.
-}
wrap : NodeRange -> Array NodeSpecifier -> Transform -> Result Error Transform
wrap range wrappers tr =
    let
        addWrapper { type_, attrs } content =
            if content.size > 0 && not (holds type_ content) then
                Err (RangeError "Wrapper type given to Transform.wrap does not form valid content of its parent wrapper")

            else
                Result.map Fragment.singleton (NodeType.create attrs content Array.empty type_)

        holds type_ content =
            endsValidly (ContentMatch.matchFragment tr.schema 0 (Fragment.childCount content) content type_.contentMatch)

        ( start, end ) =
            ( ResolvedPos.rangeStart range, ResolvedPos.rangeEnd range )
    in
    Array.foldr (\wrapper -> Result.andThen (addWrapper wrapper)) (Ok Fragment.empty) wrappers
        |> Result.andThen
            (\content ->
                replaceAround
                    { from = start
                    , to = end
                    , gapFrom = start
                    , gapTo = end
                    , slice = Slice.closed content
                    , insert = Array.length wrappers
                    }
                    tr
            )


{-| Changes the type and attributes of the node at a position.
-}
setNodeMarkup : Int -> NodeSpecifier -> Transform -> Result Error Transform
setNodeMarkup pos { type_, attrs } tr =
    let
        update node =
            NodeType.create attrs Fragment.empty node.marks type_
                |> Result.andThen
                    (\updated ->
                        if Model.isLeaf node.type_ then
                            Transform.replaceWith pos (pos + Fragment.nodeSize node) updated tr

                        else if NodeType.validContent tr.schema (Model.content node) type_ then
                            LineBreaks.replaceMarkup pos (pos + Fragment.nodeSize node) updated tr

                        else
                            Err (RangeError ("Invalid content for node type " ++ type_.name))
                    )
    in
    Node.nodeAt pos tr.doc
        |> Result.andThen
            (Maybe.map update >> Maybe.withDefault (Err (RangeError "No node at given position")))



-- SPLIT


{-| Whether the node at a position can be split, with the given number of levels. `typesAfter` has the types
that the parts after the split get, the outermost first, or nothing to keep a type.
-}
canSplit : Schema -> Node -> Int -> Int -> Array (Maybe NodeSpecifier) -> Result Error Bool
canSplit schema doc pos levels typesAfter =
    Result.andThen
        (\at ->
            if ResolvedPos.depth at < levels then
                Ok False

            else
                canSplitAt schema levels typesAfter at
        )
        (ResolvedPos.resolve doc pos)


specifierAt : Int -> Array (Maybe NodeSpecifier) -> Maybe NodeSpecifier
specifierAt level typesAfter =
    Maybe.andThen identity (Array.get level typesAfter)


typeAt : Int -> Array (Maybe NodeSpecifier) -> NodeType -> NodeType
typeAt level typesAfter default =
    Maybe.withDefault default (Maybe.map .type_ (specifierAt level typesAfter))


canSplitAt : Schema -> Int -> Array (Maybe NodeSpecifier) -> ResolvedPos -> Result Error Bool
canSplitAt schema levels typesAfter at =
    let
        depth =
            ResolvedPos.depth at

        base =
            depth - levels

        parent =
            ResolvedPos.parent at

        index =
            ResolvedPos.index depth at

        innerType =
            typeAt (Array.length typesAfter - 1) typesAfter parent.type_

        splitsParent =
            not parent.type_.spec.isolating
                && Node.canReplace schema index (childCountOf parent) Fragment.empty parent
                && NodeType.validContent schema (contentFrom index parent) innerType

        baseIndex =
            ResolvedPos.indexAfter base at

        baseType =
            typeAt 0 typesAfter (ResolvedPos.node (base + 1) at).type_

        fitsBase =
            Node.canReplaceWith schema baseIndex baseIndex baseType Array.empty (ResolvedPos.node base at)
    in
    if splitsParent then
        canSplitAncestors schema typesAfter at (depth - 1) (levels - 2)
            |> Result.map (\splitsAncestors -> splitsAncestors && fitsBase)

    else
        Ok False


childCountOf : Node -> Int
childCountOf node =
    Fragment.childCount (Model.content node)


contentFrom : Int -> Node -> Fragment
contentFrom index node =
    Fragment.cutByIndex index (childCountOf node) (Model.content node)


canSplitAncestors : Schema -> Array (Maybe NodeSpecifier) -> ResolvedPos -> Int -> Int -> Result Error Bool
canSplitAncestors schema typesAfter at depth level =
    if level < 0 then
        Ok True

    else
        let
            node =
                ResolvedPos.node depth at

            index =
                ResolvedPos.index depth at

            rest =
                case specifierAt (level + 1) typesAfter of
                    Just { type_, attrs } ->
                        NodeType.create attrs Fragment.empty Array.empty type_
                            |> Result.map (\first -> Fragment.replaceChild 0 first (contentFrom index node))

                    Nothing ->
                        Ok (contentFrom index node)

            splits content =
                Node.canReplace schema (index + 1) (childCountOf node) Fragment.empty node
                    && NodeType.validContent schema content (typeAt level typesAfter node.type_)
        in
        if node.type_.spec.isolating then
            Ok False

        else
            Result.andThen
                (\content ->
                    if splits content then
                        canSplitAncestors schema typesAfter at (depth - 1) (level - 1)

                    else
                        Ok False
                )
                rest


{-| Splits the node at a position and those around it, up to the given number of levels.
-}
split : Int -> Int -> Array (Maybe NodeSpecifier) -> Transform -> Result Error Transform
split pos levels typesAfter tr =
    let
        splitLevel at level ( before, after ) =
            let
                node =
                    ResolvedPos.node (ResolvedPos.depth at - (levels - 1 - level)) at

                second =
                    case specifierAt level typesAfter of
                        Just { type_, attrs } ->
                            NodeType.create attrs after Array.empty type_

                        Nothing ->
                            Ok (Node.copy after node)
            in
            Result.map (\copy -> ( Fragment.singleton (Node.copy before node), Fragment.singleton copy )) second
    in
    ResolvedPos.resolve tr.doc pos
        |> Result.andThen
            (\at ->
                List.foldr (\level -> Result.andThen (splitLevel at level))
                    (Ok ( Fragment.empty, Fragment.empty ))
                    (List.range 0 (levels - 1))
            )
        |> Result.andThen
            (\( before, after ) ->
                Transform.step
                    (Replace
                        { from = pos
                        , to = pos
                        , slice = { content = Fragment.append before after, openStart = levels, openEnd = levels }
                        , structure = True
                        }
                    )
                    tr
            )



-- JOIN


{-| Whether the blocks before and after a position can be joined.
-}
canJoin : Schema -> Node -> Int -> Result Error Bool
canJoin schema doc pos =
    ResolvedPos.resolve doc pos
        |> Result.map
            (\at ->
                let
                    index =
                        ResolvedPos.index (ResolvedPos.depth at) at
                in
                joinable schema (ResolvedPos.nodeBefore at) (ResolvedPos.nodeAfter at)
                    && Node.canReplace schema index (index + 1) Fragment.empty (ResolvedPos.parent at)
            )


joinable : Schema -> Maybe Node -> Maybe Node -> Bool
joinable schema before after =
    case ( before, after ) of
        ( Just a, Just b ) ->
            not (Model.isLeaf a.type_) && canAppendWithLineBreaks schema a b

        _ ->
            False


{-| Matches line break nodes as the text that they would become.
-}
canAppendWithLineBreaks : Schema -> Node -> Node -> Bool
canAppendWithLineBreaks schema a b =
    let
        typeOf child =
            if Just child.type_.id == Maybe.map .id schema.linebreakReplacement then
                schema.textType

            else
                child.type_

        matchChildren children match =
            case children of
                child :: rest ->
                    case ContentMatch.matchType schema (typeOf child) match of
                        Just next ->
                            NodeType.allowsMarks child.marks a.type_ && matchChildren rest next

                        Nothing ->
                            False

                [] ->
                    match.validEnd
    in
    Node.contentMatchAt schema (childCountOf a) a
        |> Maybe.map (matchChildren (Fragment.children (Model.content b)))
        |> Maybe.withDefault False


{-| The nearest position at or above the given one where two blocks that are not textblocks can be joined:
before the ancestors, or with `after` after them.
-}
joinPoint : Schema -> { after : Bool } -> Node -> Int -> Result Error (Maybe Int)
joinPoint schema { after } doc from =
    let
        search at depth pos =
            let
                node =
                    ResolvedPos.node depth at

                index =
                    ResolvedPos.index depth at

                childAt childIndex =
                    Fragment.child childIndex (Model.content node)

                ( before, next, joinIndex ) =
                    if depth == ResolvedPos.depth at then
                        ( ResolvedPos.nodeBefore at, ResolvedPos.nodeAfter at, index )

                    else if after then
                        ( Just (ResolvedPos.node (depth + 1) at), childAt (index + 1), index + 1 )

                    else
                        ( childAt (index - 1), Just (ResolvedPos.node (depth + 1) at), index )

                isTextblock =
                    Maybe.withDefault True (Maybe.map (.type_ >> Model.isTextblock) before)
            in
            if
                not isTextblock
                    && joinable schema before next
                    && Node.canReplace schema joinIndex (joinIndex + 1) Fragment.empty node
            then
                Just pos

            else if depth == 0 then
                Nothing

            else if after then
                search at (depth - 1) (ResolvedPos.afterNode depth at)

            else
                search at (depth - 1) (ResolvedPos.beforeNode depth at)
    in
    Result.map (\at -> search at (ResolvedPos.depth at) from) (ResolvedPos.resolve doc from)


{-| Joins the blocks around a position.
-}
join : Int -> Transform -> Result Error Transform
join pos tr =
    ResolvedPos.resolve tr.doc (pos - 1)
        |> Result.andThen
            (\before ->
                let
                    parent =
                        ResolvedPos.parent before

                    lineBreaks =
                        if parent.type_.inlineContent then
                            LineBreaks.into tr.schema parent.type_

                        else
                            Keep

                    match =
                        Node.contentMatchAt tr.schema (ResolvedPos.index (ResolvedPos.depth before) before) parent
                            |> Maybe.withDefault parent.type_.contentMatch

                    clear =
                        if parent.type_.inlineContent then
                            Marks.clearIncompatible { newlines = lineBreaks == Keep } pos parent.type_ match

                        else
                            Ok
                in
                convertAfter lineBreaks pos tr
                    |> Result.andThen clear
                    |> Result.andThen (joinCleared lineBreaks (Transform.stepCount tr) pos)
            )


convertAfter : LineBreaks -> Int -> Transform -> Result Error Transform
convertAfter lineBreaks pos tr =
    if lineBreaks == NodesToNewlines then
        ResolvedPos.resolve tr.doc (pos + 1)
            |> Result.andThen
                (\after ->
                    LineBreaks.nodesToNewlines (Transform.stepCount tr)
                        (ResolvedPos.beforeNode (ResolvedPos.depth after) after)
                        (ResolvedPos.parent after)
                        tr
                )

    else
        Ok tr


joinCleared : LineBreaks -> Int -> Int -> Transform -> Result Error Transform
joinCleared lineBreaks mapFrom pos tr =
    let
        start =
            Transform.mapAfter mapFrom (pos - 1) tr

        end =
            Transform.mapBefore mapFrom (pos + 1) tr

        convert joined =
            if lineBreaks == NewlinesToNodes then
                ResolvedPos.resolve joined.doc start
                    |> Result.andThen
                        (\full ->
                            LineBreaks.newlinesToNodes (Transform.stepCount joined)
                                (ResolvedPos.beforeNode (ResolvedPos.depth full) full)
                                (ResolvedPos.parent full)
                                joined
                        )

            else
                Ok joined
    in
    Transform.step (Replace { from = start, to = end, slice = Slice.empty, structure = True }) tr
        |> Result.andThen convert



-- FIND A POSITION


{-| A position near the given one where a node of a type can be inserted, searching upwards at the edge of
parents.
-}
insertPoint : Schema -> Node -> Int -> NodeType -> Result Error (Maybe Int)
insertPoint schema doc pos type_ =
    let
        fitsAt index depth at =
            Node.canReplaceWith schema index index type_ Array.empty (ResolvedPos.node depth at)

        searchBefore depth at =
            if depth < 0 then
                Nothing

            else if fitsAt (ResolvedPos.index depth at) depth at then
                Just (Just (ResolvedPos.beforeNode (depth + 1) at))

            else if ResolvedPos.index depth at > 0 then
                Just Nothing

            else
                searchBefore (depth - 1) at

        searchAfter depth at =
            if depth < 0 then
                Nothing

            else if fitsAt (ResolvedPos.indexAfter depth at) depth at then
                Just (ResolvedPos.afterNode (depth + 1) at)

            else if ResolvedPos.indexAfter depth at < childCountOf (ResolvedPos.node depth at) then
                Nothing

            else
                searchAfter (depth - 1) at

        search at =
            let
                depth =
                    ResolvedPos.depth at

                atEnd =
                    if at.parentOffset == (Model.content (ResolvedPos.parent at)).size then
                        searchAfter (depth - 1) at

                    else
                        Nothing
            in
            if fitsAt (ResolvedPos.index depth at) depth at then
                Just pos

            else if at.parentOffset == 0 then
                -- The outer Nothing says that the start of the document was reached.
                Maybe.withDefault atEnd (searchBefore (depth - 1) at)

            else
                atEnd
    in
    Result.map search (ResolvedPos.resolve doc pos)


{-| Where a dropped slice goes: the closest position around the given one that accepts it, if necessary
wrapped.
-}
dropPoint : Schema -> Node -> Int -> Slice -> Result Error (Maybe Int)
dropPoint schema doc pos slice =
    let
        content =
            Fitter.contentAt slice.openStart slice.content

        fitsDirectly node index =
            Node.canReplace schema index index content node

        fitsWrapped node index =
            Maybe.map2 (\first match -> ContentMatch.findWrapping schema first.type_ match)
                (Fragment.firstChild content)
                (Node.contentMatchAt schema index node)
                |> Maybe.andThen identity
                |> Maybe.andThen (Array.get 0)
                |> Maybe.map (\outer -> Node.canReplaceWith schema index index outer Array.empty node)
                |> Maybe.withDefault False

        search at =
            case searchDrop fitsDirectly (ResolvedPos.depth at) at of
                Nothing ->
                    if slice.openStart == 0 && Slice.size slice > 0 then
                        searchDrop fitsWrapped (ResolvedPos.depth at) at

                    else
                        Nothing

                found ->
                    found
    in
    if slice.content.size == 0 then
        Result.map (\_ -> Just pos) (ResolvedPos.resolve doc pos)

    else
        Result.map search (ResolvedPos.resolve doc pos)


{-| Tries the closest side of each ancestor first, and then the other one.
-}
searchDrop : (Node -> Int -> Bool) -> Int -> ResolvedPos -> Maybe Int
searchDrop fits depth at =
    if depth < 0 then
        Nothing

    else
        let
            node =
                ResolvedPos.node depth at

            index =
                ResolvedPos.index depth at

            before =
                ( index, ResolvedPos.beforeNode (depth + 1) at )

            after =
                ( index + 1, ResolvedPos.afterNode (depth + 1) at )

            sides =
                if depth == ResolvedPos.depth at then
                    [ ( index, at.pos ) ]

                else if at.pos * 2 <= ResolvedPos.start (depth + 1) at + ResolvedPos.end (depth + 1) at then
                    [ before, after ]

                else
                    [ after, before ]

            firstFitting remaining =
                case remaining of
                    ( sideIndex, pos ) :: rest ->
                        if fits node sideIndex then
                            Just pos

                        else
                            firstFitting rest

                    [] ->
                        searchDrop fits (depth - 1) at
        in
        firstFitting sides
