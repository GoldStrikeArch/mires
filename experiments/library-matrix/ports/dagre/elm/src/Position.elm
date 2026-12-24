module Position exposing (run)

{-| position/: the y coordinates (index.ts) and the x coordinates after Brandes and Köpf (bk.ts).

The maps from node ids here are `Dict`s: the original only looks things up in them, or folds them with
`min` and `max`, so their order cannot be seen.

-}

import Array exposing (Array)
import Dict exposing (Dict)
import Graph exposing (EdgeObj, Graph)
import Label exposing (Dummy(..), GraphLabel, Layout, Node, RankAlign(..), Side(..), isDummy, nodeOf)
import Set exposing (Set)
import Util


{-| `g` is the flat graph; it shares the node labels, whose ranks, orders and sizes do not change here.
-}
type alias Drawing =
    { g : Graph Int Int, nodes : Array Node, edges : Array Label.Edge, label : GraphLabel }


type alias Layering =
    List (List String)


type alias Coordinates =
    Dict String Float


node : Drawing -> String -> Node
node d v =
    nodeOf d.nodes d.g v


larger : Float -> Float -> Float
larger a b =
    if a - b > 0 then
        a

    else
        b


smaller : Float -> Float -> Float
smaller a b =
    if a - b < 0 then
        a

    else
        b


infinity : Float
infinity =
    1 / 0



-- CONFLICTS


type alias Conflicts =
    Dict String (Set String)


addConflict : String -> String -> Conflicts -> Conflicts
addConflict v w conflicts =
    if v > w then
        addOrdered w v conflicts

    else
        addOrdered v w conflicts


addOrdered : String -> String -> Conflicts -> Conflicts
addOrdered v w conflicts =
    Dict.insert v (Set.insert w (Maybe.withDefault Set.empty (Dict.get v conflicts))) conflicts


hasConflict : String -> String -> Conflicts -> Bool
hasConflict v w conflicts =
    if v > w then
        hasOrdered w v conflicts

    else
        hasOrdered v w conflicts


hasOrdered : String -> String -> Conflicts -> Bool
hasOrdered v w conflicts =
    case Dict.get v conflicts of
        Just others ->
            Set.member w others

        Nothing ->
            False


findOtherInnerSegmentNode : Drawing -> String -> Maybe String
findOtherInnerSegmentNode d v =
    if isDummy (node d v) then
        Graph.find (\u -> isDummy (node d u)) (Graph.predecessors v d.g)

    else
        Nothing


{-| `pending` are the nodes of the layer that are not scanned yet, last first.
-}
type alias Scan =
    { k0 : Int, pending : List String, conflicts : Conflicts }


{-| Non-inner segments that cross an inner segment, which joins two dummies.
-}
findType1Conflicts : Drawing -> Layering -> Conflicts
findType1Conflicts d layering =
    let
        scanNode k0 k1 v conflicts =
            List.foldl
                (\u found ->
                    let
                        uLabel =
                            node d u
                    in
                    if
                        (uLabel.order - k0 < 0 || k1 - uLabel.order < 0)
                            && not (isDummy uLabel && isDummy (node d v))
                    then
                        addConflict u v found

                    else
                        found
                )
                conflicts
                (Graph.predecessors v d.g)

        visitLayer previous layer conflicts =
            let
                previousLength =
                    List.length previous

                visit remaining state =
                    case remaining of
                        [] ->
                            state.conflicts

                        v :: rest ->
                            let
                                inner =
                                    findOtherInnerSegmentNode d v

                                pending =
                                    v :: state.pending
                            in
                            case ( inner, rest ) of
                                ( Nothing, _ :: _ ) ->
                                    visit rest { k0 = state.k0, pending = pending, conflicts = state.conflicts }

                                _ ->
                                    let
                                        k1 =
                                            case inner of
                                                Just w ->
                                                    (node d w).order

                                                Nothing ->
                                                    previousLength
                                    in
                                    visit rest
                                        { k0 = k1
                                        , pending = []
                                        , conflicts = List.foldl (scanNode state.k0 k1) state.conflicts (List.reverse pending)
                                        }
            in
            visit layer { k0 = 0, pending = [], conflicts = conflicts }

        layers previous rest conflicts =
            case rest of
                layer :: below ->
                    layers layer below (visitLayer previous layer conflicts)

                [] ->
                    conflicts
    in
    case layering of
        first :: rest ->
            layers first rest Dict.empty

        [] ->
            Dict.empty


{-| Crossings of inner segments at the borders of clusters.
-}
findType2Conflicts : Drawing -> Result String Conflicts
findType2Conflicts d =
    if List.any (\v -> (node d v).dummy == BorderDummy) (Graph.nodes d.g) then
        Err "clusters are not part of this port"

    else
        Ok Dict.empty



-- ALIGNMENT


indexOf : String -> List String -> Int
indexOf v list =
    let
        go i rest =
            case rest of
                first :: after ->
                    if first == v then
                        i

                    else
                        go (i + 1) after

                [] ->
                    -1
    in
    go 0 list


isInCorePath : Drawing -> Maybe (List String) -> String -> Bool
isInCorePath d corePath v =
    case corePath of
        Nothing ->
            False

        Just path ->
            let
                n =
                    node d v
            in
            case ( n.edgeObj, Array.get n.edgeLabel d.edges ) of
                ( Just e, Just label ) ->
                    let
                        source =
                            indexOf e.v path

                        target =
                            indexOf e.w path

                        length =
                            List.length path
                    in
                    not label.reversed
                        && ((source /= -1 && target /= -1 && source == remainderBy length (target + 1))
                                || (source == remainderBy length (target - 1))
                           )

                _ ->
                    False


corePathIncludes : Maybe (List String) -> String -> Bool
corePathIncludes corePath v =
    case corePath of
        Just path ->
            indexOf v path >= 0

        Nothing ->
            False


type alias Alignment =
    { root : Dict String String, align : Dict String String }


type alias Aligning =
    { root : Dict String String
    , align : Dict String String
    , previousIndex : Int
    , alreadyAlignedIndex : Int
    , hasShifted : Bool
    }


lookup : String -> Dict String String -> String
lookup v dict =
    case Dict.get v dict of
        Just w ->
            w

        Nothing ->
            ""


verticalAlignment : Drawing -> Layering -> Conflicts -> (String -> Graph Int Int -> List String) -> Maybe (List String) -> Alignment
verticalAlignment d layering conflicts neighborsOf corePath =
    let
        self =
            List.foldl (\layer dict -> List.foldl (\v -> Dict.insert v v) dict layer) Dict.empty layering

        pos =
            List.foldl
                (\layer dict ->
                    Tuple.second (List.foldl (\v ( i, found ) -> ( i + 1, Dict.insert v i found )) ( 0, dict ) layer)
                )
                Dict.empty
                layering

        posOf v =
            case Dict.get v pos of
                Just i ->
                    i

                Nothing ->
                    0

        isCore v =
            corePathIncludes corePath v || isInCorePath d corePath v

        alignLayer layer state =
            let
                ( shifted, hasShifted ) =
                    case Graph.find isCore layer of
                        Just core ->
                            if List.head layer == Just core then
                                ( layer, False )

                            else
                                ( core :: List.filter (\v -> v /= core) layer, True )

                        Nothing ->
                            ( layer, False )
            in
            List.foldl alignNode
                { root = state.root, align = state.align, previousIndex = -1, alreadyAlignedIndex = -1, hasShifted = hasShifted }
                shifted

        alignNode v state =
            case neighborsOf v d.g of
                [] ->
                    state

                all ->
                    let
                        ws =
                            List.sortBy posOf
                                (if corePathIncludes corePath v then
                                    List.filter (isInCorePath d corePath) all

                                 else
                                    all
                                )

                        count =
                            List.length ws

                        first =
                            (count - 1) // 2
                    in
                    -- The one or two medians.
                    List.foldl (alignWith v) state (List.take (count // 2 - first + 1) (List.drop first ws))

        alignWith v w state =
            let
                posW =
                    posOf w
            in
            if
                (lookup v state.align == v)
                    && (state.previousIndex - posW < 0)
                    && (posW - state.alreadyAlignedIndex /= 0)
                    && not (hasConflict v w conflicts)
            then
                let
                    rootW =
                        lookup w state.root
                in
                { root = Dict.insert v rootW state.root
                , align = Dict.insert v rootW (Dict.insert w v state.align)
                , previousIndex =
                    if state.hasShifted then
                        -1

                    else
                        posW
                , alreadyAlignedIndex =
                    if state.hasShifted then
                        posW

                    else
                        state.alreadyAlignedIndex
                , hasShifted = False
                }

            else
                state

        aligned =
            List.foldl alignLayer
                { root = self, align = self, previousIndex = -1, alreadyAlignedIndex = -1, hasShifted = False }
                layering
    in
    { root = aligned.root, align = aligned.align }



-- COMPACTION


{-| The least distance between the centres of `v` and its left neighbour `w`.
-}
separation : Drawing -> Bool -> String -> String -> Float
separation d reverseSep v w =
    let
        vLabel =
            node d v

        wLabel =
            node d w

        gap n =
            if isDummy n then
                d.label.edgesep / 2

            else
                d.label.nodesep / 2

        shift delta sum =
            if delta == 0 then
                sum

            else if reverseSep then
                sum + delta

            else
                sum - delta

        half =
            vLabel.width / 2

        start =
            case vLabel.labelpos of
                Just Left ->
                    shift (-vLabel.width / 2) half

                Just Right ->
                    shift (vLabel.width / 2) half

                _ ->
                    half

        sum3 =
            start + gap vLabel + gap wLabel + wLabel.width / 2
    in
    case wLabel.labelpos of
        Just Left ->
            shift (wLabel.width / 2) sum3

        Just Right ->
            shift (-wLabel.width / 2) sum3

        _ ->
            sum3


type alias BlockGraph =
    Graph () Float


buildBlockGraph : Drawing -> Layering -> Dict String String -> Bool -> BlockGraph
buildBlockGraph d layering root reverseSep =
    let
        add v ( previous, blocks ) =
            let
                vRoot =
                    lookup v root

                withRoot =
                    Graph.ensureNode vRoot blocks
            in
            ( Just v
            , case previous of
                Just u ->
                    let
                        uRoot =
                            lookup u root

                        previousMax =
                            Maybe.withDefault 0 (Graph.edge uRoot vRoot withRoot)
                    in
                    Graph.setEdge uRoot vRoot Nothing (larger (separation d reverseSep v u) previousMax) withRoot

                Nothing ->
                    withRoot
            )
    in
    List.foldl (\layer blocks -> Tuple.second (List.foldl add ( Nothing, blocks ) layer))
        (Graph.empty { directed = True, multigraph = False, compound = False } (\_ -> ()))
        layering


xOf : String -> Coordinates -> Float
xOf v xs =
    case Dict.get v xs of
        Just x ->
            x

        Nothing ->
            0


gapOf : EdgeObj -> BlockGraph -> Float
gapOf e blocks =
    case Graph.label e blocks of
        Just gap ->
            gap

        Nothing ->
            0


{-| Calls `setX` for each block after the blocks that `nextNodes` leads to.
-}
iterate : BlockGraph -> (String -> Coordinates -> Coordinates) -> (String -> BlockGraph -> List String) -> Coordinates -> Coordinates
iterate blocks setX nextNodes start =
    let
        go stack visited xs =
            case stack of
                v :: rest ->
                    if Set.member v visited then
                        go rest visited (setX v xs)

                    else
                        go (List.foldl (::) stack (nextNodes v blocks)) (Set.insert v visited) xs

                [] ->
                    xs
    in
    go (List.reverse (Graph.nodes blocks)) Set.empty start


horizontalCompaction : Drawing -> Layering -> Alignment -> Bool -> Coordinates
horizontalCompaction d layering { root, align } reverseSep =
    let
        blocks =
            buildBlockGraph d layering root reverseSep

        borderType =
            if reverseSep then
                Left

            else
                Right

        -- The least coordinates, from left to right.
        pass1 v xs =
            Dict.insert v
                (List.foldl (\e x -> larger x (xOf e.v xs + gapOf e blocks)) 0 (Graph.inEdges v blocks))
                xs

        -- Then blocks move right as far as their neighbours let them.
        pass2 v xs =
            let
                least =
                    List.foldl (\e x -> smaller x (xOf e.w xs - gapOf e blocks)) infinity (Graph.outEdges v blocks)

                atBorder =
                    case (node d v).borderType of
                        Just side ->
                            side == borderType

                        Nothing ->
                            False
            in
            if not (isInfinite least) && not atBorder then
                Dict.insert v (larger (xOf v xs) least) xs

            else
                xs

        placed =
            Dict.empty
                |> iterate blocks pass1 Graph.predecessors
                |> iterate blocks pass2 Graph.successors
    in
    Dict.foldl (\v _ xs -> Dict.insert v (xOf (lookup v root) xs) xs) placed align



-- COMBINING THE FOUR ALIGNMENTS


type alias Alignments =
    { ul : Coordinates, ur : Coordinates, dl : Coordinates, dr : Coordinates }


type Corner
    = UL
    | UR
    | DL
    | DR


type alias Extent =
    { least : Float, greatest : Float }


findSmallestWidthAlignment : Drawing -> Alignments -> ( Corner, Coordinates )
findSmallestWidthAlignment d xss =
    let
        width xs =
            let
                extend v x extent =
                    let
                        halfWidth =
                            (node d v).width / 2
                    in
                    { least = smaller (x - halfWidth) extent.least, greatest = larger (x + halfWidth) extent.greatest }

                { least, greatest } =
                    Dict.foldl extend { least = infinity, greatest = -infinity } xs
            in
            greatest - least

        step corner xs ( smallest, found ) =
            let
                current =
                    width xs
            in
            if current - smallest < 0 then
                ( current, ( corner, xs ) )

            else
                ( smallest, found )
    in
    ( infinity, ( UL, xss.ul ) )
        |> step UL xss.ul
        |> step UR xss.ur
        |> step DL xss.dl
        |> step DR xss.dr
        |> Tuple.second


leastOf : Coordinates -> Float
leastOf xs =
    Dict.foldl (\_ x least -> smaller least x) infinity xs


greatestOf : Coordinates -> Float
greatestOf xs =
    Dict.foldl (\_ x greatest -> larger greatest x) -infinity xs


alignCoordinates : ( Corner, Coordinates ) -> Alignments -> Alignments
alignCoordinates ( chosen, alignTo ) xss =
    let
        alignToMin =
            leastOf alignTo

        alignToMax =
            greatestOf alignTo

        move corner delta xs =
            if corner == chosen || delta == 0 then
                xs

            else
                Dict.map (\_ x -> x + delta) xs

        left corner xs =
            move corner (alignToMin - leastOf xs) xs

        right corner xs =
            move corner (alignToMax - greatestOf xs) xs
    in
    { ul = left UL xss.ul, ur = right UR xss.ur, dl = left DL xss.dl, dr = right DR xss.dr }


balance : Maybe String -> Alignments -> Coordinates
balance align xss =
    let
        median v _ =
            case List.sort [ xOf v xss.ul, xOf v xss.ur, xOf v xss.dl, xOf v xss.dr ] of
                [ _, a, b, _ ] ->
                    (a + b) / 2

                _ ->
                    0
    in
    case Maybe.map String.toLower align of
        Just "ul" ->
            xss.ul

        Just "ur" ->
            xss.ur

        Just "dl" ->
            xss.dl

        Just "dr" ->
            xss.dr

        _ ->
            Dict.map median xss.ul


positionX : Layering -> Maybe (List String) -> Drawing -> Result String Coordinates
positionX layering corePath d =
    let
        combine type2 =
            let
                conflicts =
                    Dict.union type2 (findType1Conflicts d layering)

                compact layers neighborsOf reverseSep =
                    horizontalCompaction d
                        layers
                        (verticalAlignment d layers conflicts neighborsOf corePath)
                        reverseSep

                mirrored layers neighborsOf =
                    Dict.map (\_ x -> -x) (compact (List.map List.reverse layers) neighborsOf True)

                up =
                    List.reverse layering

                xss =
                    { ul = compact layering Graph.predecessors False
                    , ur = mirrored layering Graph.predecessors
                    , dl = compact up Graph.successors False
                    , dr = mirrored up Graph.successors
                    }
            in
            balance d.label.align (alignCoordinates (findSmallestWidthAlignment d xss) xss)
    in
    Result.map combine (findType2Conflicts d)


changeNode : Graph Int Int -> String -> (Node -> Node) -> Array Node -> Array Node
changeNode g v change nodes =
    case Graph.node v g of
        Just index ->
            case Array.get index nodes of
                Just n ->
                    Array.set index (change n) nodes

                Nothing ->
                    nodes

        Nothing ->
            nodes


positionY : Layering -> Drawing -> Drawing
positionY layering d =
    let
        { ranksep, rankalign } =
            d.label

        placeLayer layer ( previousY, nodes ) =
            let
                maxHeight =
                    List.foldl (\v height -> larger height (nodeOf nodes d.g v).height) 0 layer

                place n =
                    { n
                        | y =
                            case rankalign of
                                Top ->
                                    previousY + n.height / 2

                                Bottom ->
                                    previousY + maxHeight - n.height / 2

                                Middle ->
                                    previousY + maxHeight / 2
                    }
            in
            ( previousY + (maxHeight + ranksep)
            , List.foldl (\v -> changeNode d.g v place) nodes layer
            )
    in
    { g = d.g, nodes = Tuple.second (List.foldl placeLayer ( 0, d.nodes ) layering), edges = d.edges, label = d.label }


run : Maybe (List String) -> Layout -> Result String Layout
run corePath l =
    let
        flat =
            Util.asNonCompoundGraph l

        flatLayout =
            { l | g = flat }

        placedY =
            positionY (Util.buildLayerMatrix flatLayout)
                { g = flat, nodes = l.nodes, edges = l.edges, label = l.label }

        write xs =
            { l | nodes = Dict.foldl (\v x -> changeNode flat v (\n -> { n | x = x })) placedY.nodes xs }
    in
    -- As in the original, both coordinates build the layer matrix for themselves.
    Result.map write (positionX (Util.buildLayerMatrix { flatLayout | nodes = placedY.nodes }) corePath placedY)
