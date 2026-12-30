module Fitter exposing (contentAt, fitsTrivially, replaceStep)

{-| Places the content of a slice into the gap between two positions.

The content of each node that is open on the left can be placed on its own: `frontier` holds the open nodes
at the end of what has been placed, starting with the ancestors of `from`, and is at last joined to `to`.
What does not fit yet stays in `unplaced`; there, more nodes are opened, or dropped if that does not help.

-}

import Array exposing (Array)
import Arrays
import ContentMatch
import Error exposing (Error)
import Fragment
import Model exposing (Body(..), ContentMatch, Fragment, Node, NodeType, Schema, Slice)
import Node
import NodeType
import ResolvedPos exposing (ResolvedPos)
import Slice
import Step exposing (Step(..))
import Value exposing (Attrs)


{-| The step that replaces a range by the parts of a slice that fit there, if that changes anything.
-}
replaceStep : Schema -> Node -> Int -> Int -> Slice -> Result Error (Maybe Step)
replaceStep schema doc from to slice =
    if from == to && Slice.size slice == 0 then
        Ok Nothing

    else
        Result.map2 Tuple.pair (ResolvedPos.resolve doc from) (ResolvedPos.resolve doc to)
            |> Result.andThen
                (\( start, end ) ->
                    if fitsTrivially schema start end slice then
                        Ok (Just (Step.replaceStep from to slice))

                    else
                        fit (init schema start end slice)
                )


fitsTrivially : Schema -> ResolvedPos -> ResolvedPos -> Slice -> Bool
fitsTrivially schema from to slice =
    (slice.openStart == 0 && slice.openEnd == 0)
        && (ResolvedPos.start (ResolvedPos.depth from) from == ResolvedPos.start (ResolvedPos.depth to) to)
        && Node.canReplace schema
            (ResolvedPos.index (ResolvedPos.depth from) from)
            (ResolvedPos.index (ResolvedPos.depth to) to)
            slice.content
            (ResolvedPos.parent from)


{-| An open node on the edge that content is placed at, and what it accepts next. There is no match when
closing the frontier has added nodes that were not counted; nothing reads it then.
-}
type alias Open =
    { type_ : NodeType, match : Maybe ContentMatch }


type alias Fitter =
    { schema : Schema
    , from : ResolvedPos
    , to : ResolvedPos
    , frontier : Frontier
    , placed : Fragment
    , unplaced : Slice
    }


{-| The innermost open node, and those around it by depth.
-}
type alias Frontier =
    { top : Open, outer : Array Open }


init : Schema -> ResolvedPos -> ResolvedPos -> Slice -> Fitter
init schema from to slice =
    let
        open depth =
            let
                node =
                    ResolvedPos.node depth from
            in
            { type_ = node.type_
            , match = Node.contentMatchAt schema (ResolvedPos.indexAfter depth from) node
            }

        fromDepth =
            ResolvedPos.depth from
    in
    { schema = schema
    , from = from
    , to = to
    , frontier =
        { top = open fromDepth, outer = Array.initialize fromDepth open }
    , placed =
        List.foldr (\depth placed -> Fragment.singleton (Node.copy placed (ResolvedPos.node depth from)))
            Fragment.empty
            (List.range 1 fromDepth)
    , unplaced = slice
    }


fit : Fitter -> Result Error (Maybe Step)
fit fitter =
    if Slice.size fitter.unplaced == 0 then
        complete fitter

    else
        case findFittable fitter of
            Just fittable ->
                case placeNodes fittable fitter of
                    Ok placed ->
                        fit placed

                    Err error ->
                        Err error

            Nothing ->
                fit { fitter | unplaced = openMore fitter.unplaced }


{-| Joins the frontier to the end of the range.

Inline content after both the frontier and `to` has to move into the frontier's textblock. The step is then a
`ReplaceAround`, and the frontier is joined to the end of the textblock around `to`.

-}
complete : Fitter -> Result Error (Maybe Step)
complete fitter =
    let
        placedSize =
            fitter.placed.size - depthOf fitter.frontier - ResolvedPos.depth fitter.from

        toStep moveInline ( end, placed ) =
            let
                slice =
                    dropOuter { content = placed, openStart = ResolvedPos.depth fitter.from, openEnd = ResolvedPos.depth end }
            in
            case moveInline of
                Just after ->
                    Just
                        (ReplaceAround
                            { from = fitter.from.pos
                            , to = after
                            , gapFrom = fitter.to.pos
                            , gapTo = ResolvedPos.end (ResolvedPos.depth fitter.to) fitter.to
                            , slice = slice
                            , insert = placedSize
                            , structure = False
                            }
                        )

                Nothing ->
                    if Slice.size slice > 0 || fitter.from.pos /= fitter.to.pos then
                        Just (Step.replaceStep fitter.from.pos end.pos slice)

                    else
                        Nothing

        closeAt moveInline =
            Maybe.map (ResolvedPos.resolve (ResolvedPos.doc fitter.from)) moveInline
                |> Maybe.withDefault (Ok fitter.to)
                |> Result.andThen (\target -> close target fitter)
                |> Result.map (Maybe.andThen (toStep moveInline))
    in
    Result.andThen closeAt (mustMoveInline fitter)


{-| Drops the nodes around the content that are open on both sides.
-}
dropOuter : Slice -> Slice
dropOuter slice =
    case Fragment.children slice.content of
        [ only ] ->
            if slice.openStart > 0 && slice.openEnd > 0 then
                dropOuter
                    { content = Model.content only
                    , openStart = slice.openStart - 1
                    , openEnd = slice.openEnd - 1
                    }

            else
                slice

        _ ->
            slice



-- FIND A PLACE


{-| A place in the frontier for the content at a depth of the slice.
-}
type alias Fittable =
    { sliceDepth : Int, parent : Maybe Node, depth : Int, open : Open, fit : Fit }


{-| What has to be added to the frontier for that.
-}
type Fit
    = Direct
    | Inject Fragment -- Nodes before the content.
    | Wrap (Array NodeType) -- Nodes around the content, the outermost first.


{-| Tries to wrap content only when there is no place without it.
-}
findFittable : Fitter -> Maybe Fittable
findFittable fitter =
    case findPlace fitDirectly fitter (unisolatedDepth fitter.unplaced) of
        Nothing ->
            findPlace fitWrapped fitter fitter.unplaced.openStart

        found ->
            found


{-| How deep a slice can be entered without breaking an isolating node.
-}
unisolatedDepth : Slice -> Int
unisolatedDepth slice =
    let
        search depth openEnd content =
            case Fragment.firstChild content of
                Just node ->
                    let
                        openEndHere =
                            if Fragment.childCount content > 1 then
                                0

                            else
                                openEnd
                    in
                    if depth == slice.openStart || (node.type_.spec.isolating && openEndHere <= depth) then
                        depth

                    else
                        search (depth + 1) openEndHere (Model.content node)

                Nothing ->
                    slice.openStart
    in
    search 0 slice.openEnd slice.content


type alias FitTest =
    Schema -> Maybe Node -> Maybe Node -> Open -> Maybe Fit


findPlace : FitTest -> Fitter -> Int -> Maybe Fittable
findPlace test fitter sliceDepth =
    if sliceDepth < 0 then
        Nothing

    else
        let
            parent =
                if sliceDepth == 0 then
                    Nothing

                else
                    Fragment.firstChild (contentAt (sliceDepth - 1) fitter.unplaced.content)

            content =
                Maybe.withDefault fitter.unplaced.content (Maybe.map Model.content parent)

            first =
                Fragment.firstChild content

            search depth =
                case openAt depth fitter.frontier of
                    Just open ->
                        case test fitter.schema parent first open of
                            Just found ->
                                Just { sliceDepth = sliceDepth, parent = parent, depth = depth, open = open, fit = found }

                            Nothing ->
                                -- When the parent itself would fit here, its content does not belong further up.
                                if Maybe.withDefault False (Maybe.map (accepts fitter.schema open) parent) then
                                    Nothing

                                else
                                    search (depth - 1)

                    Nothing ->
                        Nothing
        in
        case search (depthOf fitter.frontier) of
            Nothing ->
                findPlace test fitter (sliceDepth - 1)

            found ->
                found


accepts : Schema -> Open -> Node -> Bool
accepts schema open node =
    Maybe.andThen (ContentMatch.matchType schema node.type_) open.match /= Nothing


fitDirectly : FitTest
fitDirectly schema parent first open =
    case first of
        Just node ->
            if accepts schema open node then
                Just Direct

            else
                open.match
                    |> Maybe.andThen
                        (ContentMatch.fillBefore schema { toEnd = False, start = 0 } (Fragment.singleton node))
                    |> Maybe.map Inject

        Nothing ->
            if Maybe.withDefault False (Maybe.map (\{ type_ } -> NodeType.compatibleContent open.type_ type_) parent) then
                Just Direct

            else
                Nothing


fitWrapped : FitTest
fitWrapped schema _ first open =
    Maybe.map2 (\node match -> ContentMatch.findWrapping schema node.type_ match) first open.match
        |> Maybe.andThen identity
        |> Maybe.map Wrap



-- CHANGE THE SLICE


{-| Opens one more node of the slice, or drops one when that is impossible.
-}
openMore : Slice -> Slice
openMore slice =
    if openDepth Fragment.firstChild slice.content <= slice.openStart then
        dropNode slice

    else if Slice.size slice > 1 && openDepth Fragment.lastChild slice.content > slice.openEnd then
        { slice | openStart = slice.openStart + 1, openEnd = slice.openEnd + 1 }

    else
        { slice | openStart = slice.openStart + 1 }


{-| How many nodes can be opened along one side of a fragment.
-}
openDepth : (Fragment -> Maybe Node) -> Fragment -> Int
openDepth side fragment =
    case side fragment of
        Just node ->
            if Model.isAtom node.type_ || Model.isText node then
                0

            else
                1 + openDepth side (Model.content node)

        Nothing ->
            0


dropNode : Slice -> Slice
dropNode ({ content, openStart, openEnd } as slice) =
    let
        inner =
            contentAt openStart content
    in
    if Fragment.childCount inner <= 1 && openStart > 0 then
        { content = dropFromFragment (openStart - 1) 1 content
        , openStart = openStart - 1
        , openEnd =
            if content.size - openStart <= openStart + inner.size then
                openStart - 1

            else
                openEnd
        }

    else
        { slice | content = dropFromFragment openStart 1 content }


contentAt : Int -> Fragment -> Fragment
contentAt depth fragment =
    if depth <= 0 then
        fragment

    else
        contentAt (depth - 1)
            (Maybe.withDefault Fragment.empty (Maybe.map Model.content (Fragment.firstChild fragment)))


dropFromFragment : Int -> Int -> Fragment -> Fragment
dropFromFragment depth count fragment =
    if depth == 0 then
        Fragment.cutByIndex count (Fragment.childCount fragment) fragment

    else
        changeContent Fragment.firstChild 0 (dropFromFragment (depth - 1) count) fragment


addToFragment : Int -> Fragment -> Fragment -> Fragment
addToFragment depth added fragment =
    if depth == 0 then
        Fragment.append fragment added

    else
        changeContent Fragment.lastChild
            (Fragment.childCount fragment - 1)
            (addToFragment (depth - 1) added)
            fragment


changeContent : (Fragment -> Maybe Node) -> Int -> (Fragment -> Fragment) -> Fragment -> Fragment
changeContent side index change fragment =
    case side fragment of
        Just node ->
            Fragment.replaceChild index (Node.copy (change (Model.content node)) node) fragment

        Nothing ->
            fragment



-- PLACE NODES


{-| Moves content from the slice to the frontier, and closes the frontier node when that is complete.
-}
placeNodes : Fittable -> Fitter -> Result Error Fitter
placeNodes fittable fitter =
    let
        wrappers =
            case fittable.fit of
                Wrap types ->
                    types

                _ ->
                    Array.empty
    in
    Arrays.foldResult (\type_ -> openFrontierNode type_ Nothing Fragment.empty)
        (closeFrontierTo fittable.depth fitter)
        wrappers
        |> Result.map (placeContent fittable)


placeContent : Fittable -> Fitter -> Fitter
placeContent ({ sliceDepth, parent, depth, open } as fittable) fitter =
    let
        schema =
            fitter.schema

        slice =
            fitter.unplaced

        content =
            Maybe.withDefault slice.content (Maybe.map Model.content parent)

        openStart =
            slice.openStart - sliceDepth

        ( injected, match ) =
            case fittable.fit of
                Inject fragment ->
                    ( fragment.nodes
                    , Maybe.andThen
                        (ContentMatch.matchFragment schema 0 (Fragment.childCount fragment) fragment)
                        (matchAt depth fitter.frontier)
                    )

                _ ->
                    ( Array.empty, matchAt depth fitter.frontier )

        -- How many nodes stay open at the end of the content: zero for the parent only, less for nothing.
        openEndCount =
            content.size + sliceDepth - (slice.content.size - slice.openEnd)

        taken =
            takeNodes
                { schema = schema
                , type_ = open.type_
                , content = content
                , openStart = openStart
                , openEnd = openEndCount
                }
                { match = match, count = 0, nodes = injected }

        isWhole =
            taken.count == Fragment.childCount content

        openAtEnd =
            if isWhole then
                openEndCount

            else
                -1

        placed =
            { fitter
                | placed = addToFragment depth (Fragment.fromArray taken.nodes) fitter.placed
                , frontier = setMatchAt depth taken.match fitter.frontier
            }

        -- A node that was moved as a whole and is not open closes its frontier node.
        closesParent =
            (openAtEnd < 0 && isWhole)
                && (Maybe.map (.type_ >> .id) parent == Just placed.frontier.top.type_.id)
                && (depthOf placed.frontier > 0)

        closed =
            if closesParent then
                closeFrontierNode placed

            else
                placed
    in
    { closed
        | frontier = openLast schema openAtEnd (Arrays.last taken.nodes) closed.frontier
        , unplaced =
            if not isWhole then
                { content = dropFromFragment sliceDepth taken.count slice.content
                , openStart = sliceDepth
                , openEnd = slice.openEnd
                }

            else if sliceDepth == 0 then
                Slice.empty

            else
                { content = dropFromFragment (sliceDepth - 1) 1 slice.content
                , openStart = sliceDepth - 1
                , openEnd =
                    if openAtEnd < 0 then
                        slice.openEnd

                    else
                        sliceDepth - 1
                }
    }


type alias Source =
    { schema : Schema, type_ : NodeType, content : Fragment, openStart : Int, openEnd : Int }


{-| Takes nodes from the content as long as they match.
-}
takeNodes :
    Source
    -> { match : Maybe ContentMatch, count : Int, nodes : Array Node }
    -> { match : Maybe ContentMatch, count : Int, nodes : Array Node }
takeNodes source taken =
    let
        next =
            Fragment.child taken.count source.content

        matched =
            Maybe.map2 (\node match -> ContentMatch.matchType source.schema node.type_ match) next taken.match
                |> Maybe.andThen identity
    in
    case Maybe.map2 Tuple.pair next matched of
        Just ( node, match ) ->
            let
                count =
                    taken.count + 1

                isEmptyAndOpen =
                    count == 1 && source.openStart /= 0 && (Model.content node).size == 0

                closed =
                    closeNodeStart source.schema
                        (if count == 1 then
                            source.openStart

                         else
                            0
                        )
                        (if count == Fragment.childCount source.content then
                            source.openEnd

                         else
                            -1
                        )
                        (Fragment.withMarks (NodeType.allowedMarks node.marks source.type_) node)
            in
            if isEmptyAndOpen then
                takeNodes source { taken | count = count }

            else
                takeNodes source { match = Just match, count = count, nodes = Array.push closed taken.nodes }

        Nothing ->
            taken


{-| Adds the nodes that stay open at the end of what was placed.
-}
openLast : Schema -> Int -> Maybe Node -> Frontier -> Frontier
openLast schema count last frontier =
    case last of
        Just node ->
            if count <= 0 then
                frontier

            else
                pushOpen node.type_ (Node.contentMatchAt schema (Fragment.childCount (Model.content node)) node) frontier
                    |> openLast schema (count - 1) (Fragment.lastChild (Model.content node))

        Nothing ->
            frontier



-- THE FRONTIER


depthOf : Frontier -> Int
depthOf frontier =
    Array.length frontier.outer


openAt : Int -> Frontier -> Maybe Open
openAt depth frontier =
    if depth == depthOf frontier then
        Just frontier.top

    else
        Array.get depth frontier.outer


pushOpen : NodeType -> Maybe ContentMatch -> Frontier -> Frontier
pushOpen type_ match { top, outer } =
    { top = { type_ = type_, match = match }, outer = Array.push top outer }


matchAt : Int -> Frontier -> Maybe ContentMatch
matchAt depth frontier =
    Maybe.andThen .match (openAt depth frontier)


setMatchAt : Int -> Maybe ContentMatch -> Frontier -> Frontier
setMatchAt depth match ({ top, outer } as frontier) =
    if depth == depthOf frontier then
        { frontier | top = { top | match = match } }

    else
        case Array.get depth outer of
            Just open ->
                { frontier | outer = Array.set depth { open | match = match } outer }

            Nothing ->
                frontier


openFrontierNode : NodeType -> Maybe Attrs -> Fragment -> Fitter -> Result Error Fitter
openFrontierNode type_ attrs content fitter =
    let
        ({ top } as frontier) =
            fitter.frontier

        match =
            Maybe.andThen (ContentMatch.matchType fitter.schema type_) top.match
    in
    NodeType.create attrs content Array.empty type_
        |> Result.map
            (\node ->
                { fitter
                    | placed = addToFragment (depthOf frontier) (Fragment.singleton node) fitter.placed
                    , frontier = pushOpen type_ (Just type_.contentMatch) { frontier | top = { top | match = match } }
                }
            )


{-| Closes the innermost open node, with the content that it still needs.
-}
closeFrontierNode : Fitter -> Fitter
closeFrontierNode fitter =
    case Arrays.last fitter.frontier.outer of
        Just next ->
            let
                needed =
                    fitter.frontier.top.match
                        |> Maybe.andThen
                            (ContentMatch.fillBefore fitter.schema { toEnd = True, start = 0 } Fragment.empty)
                        |> Maybe.withDefault Fragment.empty
            in
            { fitter
                | frontier = { top = next, outer = Array.slice 0 -1 fitter.frontier.outer }
                , placed = addToFragment (depthOf fitter.frontier) needed fitter.placed
            }

        Nothing ->
            fitter
closeFrontierTo : Int -> Fitter -> Fitter
closeFrontierTo depth fitter =
    if depthOf fitter.frontier > depth then
        closeFrontierTo depth (closeFrontierNode fitter)

    else
        fitter


{-| Fills in what is missing before the content of the nodes that are open at the start.
-}
closeNodeStart : Schema -> Int -> Int -> Node -> Node
closeNodeStart schema openStart openEnd node =
    if openStart <= 0 then
        node

    else
        let
            content =
                Model.content node

            innerEnd =
                if Fragment.childCount content == 1 then
                    openEnd - 1

                else
                    0

            inner =
                case Fragment.firstChild content of
                    Just first ->
                        if openStart > 1 then
                            Fragment.replaceChild 0 (closeNodeStart schema (openStart - 1) innerEnd first) content

                        else
                            content

                    Nothing ->
                        content

            match =
                node.type_.contentMatch

            withStart =
                Fragment.append
                    (Maybe.withDefault Fragment.empty
                        (ContentMatch.fillBefore schema { toEnd = False, start = 0 } inner match)
                    )
                    inner

            end =
                ContentMatch.matchFragment schema 0 (Fragment.childCount withStart) withStart match
                    |> Maybe.andThen (ContentMatch.fillBefore schema { toEnd = True, start = 0 } Fragment.empty)
                    |> Maybe.withDefault Fragment.empty
        in
        if openEnd <= 0 then
            Node.copy (Fragment.append withStart end) node

        else
            Node.copy withStart node



-- JOIN THE FRONTIER TO THE END


{-| Where the inline content after `to` ends, if it has to move into the frontier's textblock.
-}
mustMoveInline : Fitter -> Result Error (Maybe Int)
mustMoveInline ({ to } as fitter) =
    let
        top =
            fitter.frontier.top

        toDepth =
            ResolvedPos.depth to

        fitsHere =
            Model.isTextblock (ResolvedPos.parent to).type_
                && Model.isTextblock top.type_
                && (contentAfterFits fitter.schema to toDepth False top /= Nothing)

        leave depth after =
            if depth > 1 && after == ResolvedPos.end (depth - 1) to then
                leave (depth - 1) (after + 1)

            else
                after

        moved =
            Just (leave toDepth (ResolvedPos.afterNode toDepth to))
    in
    if not fitsHere then
        Ok Nothing

    else if toDepth /= depthOf fitter.frontier then
        Ok moved

    else
        findCloseLevel to fitter
            |> Result.map
                (\level ->
                    if Maybe.map .depth level == Just (depthOf fitter.frontier) then
                        Nothing

                    else
                        moved
                )


{-| A depth at which the frontier can be joined to a position, what to add there, and the position to go on
from.
-}
type alias CloseLevel =
    { depth : Int, fit : Fragment, move : ResolvedPos }


findCloseLevel : ResolvedPos -> Fitter -> Result Error (Maybe CloseLevel)
findCloseLevel to fitter =
    findCloseLevelAt (min (depthOf fitter.frontier) (ResolvedPos.depth to)) to fitter


findCloseLevelAt : Int -> ResolvedPos -> Fitter -> Result Error (Maybe CloseLevel)
findCloseLevelAt depth to fitter =
    let
        dropInner =
            (depth < ResolvedPos.depth to)
                && (ResolvedPos.end (depth + 1) to == to.pos + (ResolvedPos.depth to - (depth + 1)))

        fitAt level after =
            openAt level fitter.frontier |> Maybe.andThen (contentAfterFits fitter.schema to level after)

        addsNothingFrom level =
            (level < 0)
                || (Maybe.map Fragment.childCount (fitAt level True) == Just 0 && addsNothingFrom (level - 1))

        moveTo () =
            if dropInner then
                ResolvedPos.resolve (ResolvedPos.doc to) (ResolvedPos.afterNode (depth + 1) to)

            else
                Ok to
    in
    if depth < 0 then
        Ok Nothing

    else
        case fitAt depth dropInner of
            Just fitted ->
                if addsNothingFrom (depth - 1) then
                    Result.map (\move -> Just { depth = depth, fit = fitted, move = move }) (moveTo ())

                else
                    findCloseLevelAt (depth - 1) to fitter

            Nothing ->
                findCloseLevelAt (depth - 1) to fitter


{-| Joins the frontier to a position. Returns the position that the step goes up to, and what was placed.
-}
close : ResolvedPos -> Fitter -> Result Error (Maybe ( ResolvedPos, Fragment ))
close target fitter =
    let
        closeAt level =
            let
                closed =
                    closeFrontierTo level.depth fitter

                open depth =
                    let
                        node =
                            ResolvedPos.node depth level.move

                        added =
                            node.type_.contentMatch
                                |> ContentMatch.fillBefore fitter.schema
                                    { toEnd = True, start = ResolvedPos.index depth level.move }
                                    (Model.content node)
                                |> Maybe.withDefault Fragment.empty
                    in
                    openFrontierNode node.type_ (Just node.attrs) added
            in
            List.range (level.depth + 1) (ResolvedPos.depth level.move)
                |> List.foldl (\depth -> Result.andThen (open depth))
                    (Ok { closed | placed = addToFragment level.depth level.fit closed.placed })
                |> Result.map (\joined -> Just ( level.move, joined.placed ))
    in
    findCloseLevel target fitter
        |> Result.andThen (Maybe.map closeAt >> Maybe.withDefault (Ok Nothing))


{-| What to add to an open node so that the content around `to` at a depth can follow. With `after` it is only
what comes after the child that `to` is in.
-}
contentAfterFits : Schema -> ResolvedPos -> Int -> Bool -> Open -> Maybe Fragment
contentAfterFits schema to depth after open =
    let
        node =
            ResolvedPos.node depth to

        content =
            Model.content node

        index =
            if after then
                ResolvedPos.indexAfter depth to

            else
                ResolvedPos.index depth to

        allowsMarks =
            List.all (\child -> NodeType.allowsMarks child.marks open.type_)
                (List.drop index (Fragment.children content))
    in
    if index == Fragment.childCount content && not (NodeType.compatibleContent open.type_ node.type_) then
        Nothing

    else
        case Maybe.andThen (ContentMatch.fillBefore schema { toEnd = True, start = index } content) open.match of
            Just fitted ->
                if allowsMarks then
                    Just fitted

                else
                    Nothing

            Nothing ->
                Nothing
