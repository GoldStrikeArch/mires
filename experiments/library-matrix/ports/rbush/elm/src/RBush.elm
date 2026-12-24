module RBush exposing (Box, Children(..), Item, Node, Tree, all, childCount, collides, empty, insert, load, remove, search)

{-| rbush 4.0.1 on immutable nodes. An insertion or removal rebuilds the nodes on its path, the ones
the original mutates.

A node's children are a list in the original's array order. A path is a list of frames, innermost
first: each holds a node of the path and that node's children on either side of the next one, which is
what the original's `path` and `indexes` say.

Records are written out in full, because a record update copies the fields in a generic loop.

-}

import Array exposing (Array)
import Quickselect exposing (multiSelect)


type alias Box a =
    { a | minX : Float, minY : Float, maxX : Float, maxY : Float }


type alias Bounds =
    Box {}


type alias Item =
    { minX : Float, minY : Float, maxX : Float, maxY : Float, id : Int }


type alias Node =
    { minX : Float, minY : Float, maxX : Float, maxY : Float, height : Int, children : Children }


{-| The children of a leaf are items, those of an inner node are nodes.
-}
type Children
    = Items (List Item)
    | Nodes (List Node)


type alias Tree =
    { maxEntries : Int, minEntries : Int, root : Node }


{-| `before` is reversed.
-}
type alias Frame =
    { node : Node, before : List Node, after : List Node }


infinity : Float
infinity =
    1 / 0


empty : Int -> Tree
empty requested =
    -- max entries in a node is 9 by default; min node fill is 40% for best performance
    let
        maxEntries =
            max 4 requested
    in
    { maxEntries = maxEntries
    , minEntries = max 2 (ceiling (toFloat maxEntries * 0.4))
    , root = emptyLeaf
    }


emptyLeaf : Node
emptyLeaf =
    createNode 1 (Items [])


withRoot : Tree -> Node -> Tree
withRoot tree root =
    { maxEntries = tree.maxEntries, minEntries = tree.minEntries, root = root }



-- BOXES


{-| `extend` for each of the first `count` boxes, starting from the given bounds.
-}
extendAll : Int -> List (Box a) -> Float -> Float -> Float -> Float -> Bounds
extendAll count boxes minX minY maxX maxY =
    case boxes of
        box :: rest ->
            if count == 0 then
                { minX = minX, minY = minY, maxX = maxX, maxY = maxY }

            else
                extendAll (count - 1)
                    rest
                    (if minX - box.minX < 0 then
                        minX

                     else
                        box.minX
                    )
                    (if minY - box.minY < 0 then
                        minY

                     else
                        box.minY
                    )
                    (if maxX - box.maxX > 0 then
                        maxX

                     else
                        box.maxX
                    )
                    (if maxY - box.maxY > 0 then
                        maxY

                     else
                        box.maxY
                    )

        [] ->
            { minX = minX, minY = minY, maxX = maxX, maxY = maxY }


{-| Min bounding rectangle of the first `count` boxes.
-}
distBBox : Int -> List (Box a) -> Bounds
distBBox count boxes =
    extendAll count boxes infinity infinity -infinity -infinity


{-| A node with the bounding rectangle of its children.
-}
createNode : Int -> Children -> Node
createNode height children =
    let
        bounds =
            case children of
                Items items ->
                    distBBox -1 items

                Nodes nodes ->
                    distBBox -1 nodes
    in
    { minX = bounds.minX, minY = bounds.minY, maxX = bounds.maxX, maxY = bounds.maxY, height = height, children = children }


{-| A node with other children, its bounding rectangle extended by a box.
-}
extendNode : Node -> Children -> Box a -> Node
extendNode node children box =
    { minX =
        if node.minX - box.minX < 0 then
            node.minX

        else
            box.minX
    , minY =
        if node.minY - box.minY < 0 then
            node.minY

        else
            box.minY
    , maxX =
        if node.maxX - box.maxX > 0 then
            node.maxX

        else
            box.maxX
    , maxY =
        if node.maxY - box.maxY > 0 then
            node.maxY

        else
            box.maxY
    , height = node.height
    , children = children
    }


bboxArea : Box a -> Float
bboxArea a =
    (a.maxX - a.minX) * (a.maxY - a.minY)


bboxMargin : Box a -> Float
bboxMargin a =
    (a.maxX - a.minX) + (a.maxY - a.minY)


enlargedArea : Box a -> Box b -> Float
enlargedArea a b =
    ((if b.maxX - a.maxX > 0 then
        b.maxX

      else
        a.maxX
     )
        - (if b.minX - a.minX < 0 then
            b.minX

           else
            a.minX
          )
    )
        * ((if b.maxY - a.maxY > 0 then
                b.maxY

            else
                a.maxY
           )
            - (if b.minY - a.minY < 0 then
                b.minY

               else
                a.minY
              )
          )


intersectionArea : Bounds -> Bounds -> Float
intersectionArea a b =
    let
        minX =
            if a.minX - b.minX > 0 then
                a.minX

            else
                b.minX

        minY =
            if a.minY - b.minY > 0 then
                a.minY

            else
                b.minY

        maxX =
            if a.maxX - b.maxX < 0 then
                a.maxX

            else
                b.maxX

        maxY =
            if a.maxY - b.maxY < 0 then
                a.maxY

            else
                b.maxY

        width =
            maxX - minX

        height =
            maxY - minY
    in
    (if width > 0 then
        width

     else
        0
    )
        * (if height > 0 then
            height

           else
            0
          )


contains : Box a -> Box b -> Bool
contains a b =
    (a.minX - b.minX <= 0) && (a.minY - b.minY <= 0) && (b.maxX - a.maxX <= 0) && (b.maxY - a.maxY <= 0)


intersects : Box a -> Box b -> Bool
intersects a b =
    (b.minX - a.maxX <= 0) && (b.minY - a.maxY <= 0) && (b.maxX - a.minX >= 0) && (b.maxY - a.minY >= 0)



-- LISTS


childCount : Children -> Int
childCount children =
    case children of
        Items items ->
            List.length items

        Nodes nodes ->
            List.length nodes


{-| Pushes the elements in order, so the last one ends up first.
-}
pushAll : List a -> List a -> List a
pushAll elements stack =
    case elements of
        x :: rest ->
            pushAll rest (x :: stack)

        [] ->
            stack



-- QUERIES
-- Stacks have their top first. Results are collected in reverse.


all : Tree -> List Item
all tree =
    List.reverse (collect [ tree.root ] [])


collect : List Node -> List Item -> List Item
collect nodesToSearch result =
    case nodesToSearch of
        [] ->
            result

        node :: rest ->
            case node.children of
                Items items ->
                    collect rest (pushAll items result)

                Nodes nodes ->
                    collect (pushAll nodes rest) result


search : Box a -> Tree -> List Item
search bbox tree =
    if intersects bbox tree.root then
        List.reverse (searchNodes bbox [] [ tree.root ] [])

    else
        []


{-| Searches the children of one node, then the nodes left on the stack.
-}
searchNodes : Box a -> List Node -> List Node -> List Item -> List Item
searchNodes bbox children nodesToSearch result =
    case children of
        child :: others ->
            if intersects bbox child then
                if contains bbox child then
                    searchNodes bbox others nodesToSearch (collect [ child ] result)

                else
                    searchNodes bbox others (child :: nodesToSearch) result

            else
                searchNodes bbox others nodesToSearch result

        [] ->
            case nodesToSearch of
                [] ->
                    result

                node :: rest ->
                    case node.children of
                        Items items ->
                            searchNodes bbox [] rest (searchItems bbox items result)

                        Nodes nodes ->
                            searchNodes bbox nodes rest result


searchItems : Box a -> List Item -> List Item -> List Item
searchItems bbox items result =
    case items of
        item :: rest ->
            searchItems bbox
                rest
                (if intersects bbox item then
                    item :: result

                 else
                    result
                )

        [] ->
            result


collides : Box a -> Tree -> Bool
collides bbox tree =
    intersects bbox tree.root && collidesNodes bbox [] [ tree.root ]


collidesNodes : Box a -> List Node -> List Node -> Bool
collidesNodes bbox children nodesToSearch =
    case children of
        child :: others ->
            if intersects bbox child then
                if contains bbox child then
                    True

                else
                    collidesNodes bbox others (child :: nodesToSearch)

            else
                collidesNodes bbox others nodesToSearch

        [] ->
            case nodesToSearch of
                [] ->
                    False

                node :: rest ->
                    case node.children of
                        Items items ->
                            if collidesItems bbox items then
                                True

                            else
                                collidesNodes bbox [] rest

                        Nodes nodes ->
                            collidesNodes bbox nodes rest


collidesItems : Box a -> List Item -> Bool
collidesItems bbox items =
    case items of
        item :: rest ->
            if intersects bbox item then
                True

            else
                collidesItems bbox rest

        [] ->
            False



-- BULK LOADING


load : Array Item -> Tree -> Tree
load data tree =
    if Array.length data == 0 then
        tree

    else if Array.length data < tree.minEntries then
        Array.foldl insert tree data

    else
        let
            -- recursively build the tree with the given data from scratch using OMT algorithm
            node =
                build tree.maxEntries data 0 (Array.length data - 1) 0

            root =
                tree.root
        in
        if childCount root.children == 0 then
            -- save as is if tree is empty
            withRoot tree node

        else if root.height == node.height then
            -- split root if trees have the same height
            withRoot tree (splitRoot root node)

        else if root.height < node.height then
            -- swap trees if inserted one is bigger
            insertNode root (node.height - root.height - 1) (withRoot tree node)

        else
            -- insert the small tree into the large tree at appropriate level
            insertNode node (root.height - node.height - 1) tree


{-| Builds a subtree of items left to right. The original permutes one array in place; every call only
reads and permutes its own range, so passing the array down gives the same tree.
-}
build : Int -> Array Item -> Int -> Int -> Int -> Node
build maxEntries items left right targetHeight =
    let
        n =
            right - left + 1
    in
    if n - maxEntries <= 0 then
        -- reached leaf level; return leaf
        createNode 1 (Items (slice items left right []))

    else
        let
            count =
                toFloat n

            height =
                if targetHeight == 0 then
                    -- target height of the bulk-loaded tree
                    ceiling (logBase (toFloat maxEntries) count)

                else
                    targetHeight

            m =
                if targetHeight == 0 then
                    -- target number of root entries to maximize storage utilization
                    toFloat (ceiling (count / toFloat maxEntries ^ toFloat (height - 1)))

                else
                    toFloat maxEntries

            -- split the items into M mostly square tiles
            n2 =
                ceiling (count / m)

            n1 =
                n2 * ceiling (sqrt m)
        in
        createNode height
            (Nodes
                (List.reverse
                    (buildColumns maxEntries (multiSelect .minX left right n1 items) left right n1 n2 (height - 1) [])
                )
            )


{-| The outer loop of `build`; the nodes are collected in reverse.
-}
buildColumns : Int -> Array Item -> Int -> Int -> Int -> Int -> Int -> List Node -> List Node
buildColumns maxEntries items i right n1 n2 height nodes =
    if i - right <= 0 then
        let
            right2 =
                min (i + n1 - 1) right
        in
        buildColumns maxEntries
            items
            (i + n1)
            right
            n1
            n2
            height
            (buildTiles maxEntries (multiSelect .minY i right2 n2 items) i right2 n2 height nodes)

    else
        nodes


buildTiles : Int -> Array Item -> Int -> Int -> Int -> Int -> List Node -> List Node
buildTiles maxEntries items j right2 n2 height nodes =
    if j - right2 <= 0 then
        -- pack each entry recursively
        buildTiles maxEntries
            items
            (j + n2)
            right2
            n2
            height
            (build maxEntries items j (min (j + n2 - 1) right2) height :: nodes)

    else
        nodes


slice : Array Item -> Int -> Int -> List Item -> List Item
slice items left right result =
    if right - left < 0 then
        result

    else
        case Array.get right items of
            Just item ->
                slice items left (right - 1) (item :: result)

            Nothing ->
                result



-- INSERTION


insert : Item -> Tree -> Tree
insert item tree =
    let
        -- find the best node for accommodating the item, saving all nodes along the path too
        found =
            chooseSubtree item (tree.root.height - 1) tree.root []

        children =
            case found.node.children of
                Items items ->
                    Items (items ++ [ item ])

                -- does not occur: the path of an item ends at a leaf
                nodes ->
                    nodes
    in
    withRoot tree (settle tree item found.node children found.path)


insertNode : Node -> Int -> Tree -> Tree
insertNode node level tree =
    let
        found =
            chooseSubtree node level tree.root []

        children =
            case found.node.children of
                Nodes nodes ->
                    Nodes (nodes ++ [ node ])

                -- does not occur: `level` is above the leaves
                items ->
                    items
    in
    withRoot tree (settle tree node found.node children found.path)


{-| Descends the given number of levels, or to a leaf.
-}
chooseSubtree : Box a -> Int -> Node -> List Frame -> { node : Node, path : List Frame }
chooseSubtree bbox levels node path =
    if levels == 0 then
        { node = node, path = path }

    else
        case node.children of
            Nodes ((first :: rest) as nodes) ->
                let
                    choice =
                        chooseChild bbox nodes [] infinity infinity first [] rest
                in
                chooseSubtree bbox
                    (levels - 1)
                    choice.node
                    ({ node = node, before = choice.before, after = choice.after } :: path)

            _ ->
                { node = node, path = path }


{-| The child to insert into, with its siblings on either side.
-}
chooseChild : Box a -> List Node -> List Node -> Float -> Float -> Node -> List Node -> List Node -> Frame
chooseChild bbox nodes passed minArea minEnlargement target before after =
    case nodes of
        child :: rest ->
            let
                area =
                    bboxArea child

                enlargement =
                    enlargedArea bbox child - area
            in
            if enlargement - minEnlargement < 0 then
                -- choose entry with the least area enlargement
                chooseChild bbox
                    rest
                    (child :: passed)
                    (if area - minArea < 0 then
                        area

                     else
                        minArea
                    )
                    enlargement
                    child
                    passed
                    rest

            else if (enlargement - minEnlargement == 0) && (area - minArea < 0) then
                -- otherwise choose one with the smallest area
                chooseChild bbox rest (child :: passed) area minEnlargement child passed rest

            else
                chooseChild bbox rest (child :: passed) minArea minEnlargement target before after

        [] ->
            { node = target, before = before, after = after }


{-| Puts new children into the last node of an insertion path: splits on node overflow, propagating
upwards if necessary, then adjusts the bboxes along the rest of the path. Answers the root.
-}
settle : Tree -> Box a -> Node -> Children -> List Frame -> Node
settle tree bbox node children path =
    if childCount children - tree.maxEntries > 0 then
        let
            ( first, second ) =
                split tree.minEntries node.height children
        in
        case path of
            [] ->
                splitRoot first second

            frame :: rest ->
                settle tree bbox frame.node (Nodes (pushAll frame.before (first :: frame.after) ++ [ second ])) rest

    else
        adjustParentBBoxes bbox (extendNode node children bbox) path


adjustParentBBoxes : Box a -> Node -> List Frame -> Node
adjustParentBBoxes bbox node path =
    case path of
        [] ->
            node

        frame :: rest ->
            adjustParentBBoxes bbox
                (extendNode frame.node (Nodes (pushAll frame.before (node :: frame.after))) bbox)
                rest


splitRoot : Node -> Node -> Node
splitRoot node newNode =
    createNode (node.height + 1) (Nodes [ node, newNode ])


{-| Splits the children of an overflowed node into two nodes.
-}
split : Int -> Int -> Children -> ( Node, Node )
split m height children =
    case children of
        Items items ->
            let
                ( first, second ) =
                    splitBoxes m items
            in
            ( createNode height (Items first), createNode height (Items second) )

        Nodes nodes ->
            let
                ( first, second ) =
                    splitBoxes m nodes
            in
            ( createNode height (Nodes first), createNode height (Nodes second) )


splitBoxes : Int -> List (Box a) -> ( List (Box a), List (Box a) )
splitBoxes m boxes =
    let
        count =
            List.length boxes

        sorted =
            chooseSplitAxis m count boxes

        index =
            chooseSplitIndex sorted count m (count - m) (List.drop m sorted) 0 infinity infinity
    in
    ( List.take index sorted, List.drop index sorted )


{-| Sorts boxes by the best axis for split. `List.sortBy` is stable. As the original sorts one array in
place, each sort starts from the order of the one before.
-}
chooseSplitAxis : Int -> Int -> List (Box a) -> List (Box a)
chooseSplitAxis m count boxes =
    let
        byMinX =
            List.sortBy .minX boxes

        byMinY =
            List.sortBy .minY byMinX
    in
    -- if total distributions margin value is minimal for x, sort by minX,
    -- otherwise it's already sorted by minY
    if allDistMargin m count byMinX - allDistMargin m count byMinY < 0 then
        List.sortBy .minX byMinY

    else
        byMinY


{-| Total margin of all possible split distributions where each node is at least m full.
-}
allDistMargin : Int -> Int -> List (Box a) -> Float
allDistMargin m count sorted =
    let
        left =
            distBBox m sorted

        right =
            distBBox m (List.drop (count - m) sorted)

        inner =
            count - 2 * m
    in
    (bboxMargin left + bboxMargin right)
        |> addMargins inner (List.drop m sorted) left.minX left.minY left.maxX left.maxY
        |> addMargins inner (List.drop m (List.reverse sorted)) right.minX right.minY right.maxX right.maxY


{-| Extends the bounds by one box at a time and adds up their margins.
-}
addMargins : Int -> List (Box a) -> Float -> Float -> Float -> Float -> Float -> Float
addMargins count boxes minX0 minY0 maxX0 maxY0 margin =
    case boxes of
        box :: rest ->
            if count <= 0 then
                margin

            else
                let
                    minX =
                        if minX0 - box.minX < 0 then
                            minX0

                        else
                            box.minX

                    minY =
                        if minY0 - box.minY < 0 then
                            minY0

                        else
                            box.minY

                    maxX =
                        if maxX0 - box.maxX > 0 then
                            maxX0

                        else
                            box.maxX

                    maxY =
                        if maxY0 - box.maxY > 0 then
                            maxY0

                        else
                            box.maxY
                in
                addMargins (count - 1) rest minX minY maxX maxY (margin + ((maxX - minX) + (maxY - minY)))

        [] ->
            margin


{-| `rest` is the sorted list from i on.
-}
chooseSplitIndex : List (Box a) -> Int -> Int -> Int -> List (Box a) -> Int -> Float -> Float -> Int
chooseSplitIndex sorted count i last rest index minOverlap minArea =
    if i - last > 0 then
        if index == 0 then
            last

        else
            index

    else
        let
            bbox1 =
                distBBox i sorted

            bbox2 =
                distBBox -1 rest

            overlap =
                intersectionArea bbox1 bbox2

            area =
                bboxArea bbox1 + bboxArea bbox2

            next =
                List.drop 1 rest
        in
        if overlap - minOverlap < 0 then
            -- choose distribution with minimum overlap
            chooseSplitIndex sorted
                count
                (i + 1)
                last
                next
                i
                overlap
                (if area - minArea < 0 then
                    area

                 else
                    minArea
                )

        else if (overlap - minOverlap == 0) && (area - minArea < 0) then
            -- otherwise choose distribution with minimum area
            chooseSplitIndex sorted count (i + 1) last next i minOverlap area

        else
            chooseSplitIndex sorted count (i + 1) last next index minOverlap minArea



-- REMOVAL


{-| Removes an item, found by its id: Elm has no reference equality, and ids are unique.
-}
remove : Item -> Tree -> Tree
remove item tree =
    case findItem item tree.root [] False of
        Just root ->
            withRoot tree root

        Nothing ->
            tree


type Step
    = Found (List Item)
    | Down Node (List Node)
    | Onwards


{-| The original's depth-first iterative tree traversal. The innermost frame says where `node` is among
its siblings. Answers the root without the item, if it was found.
-}
findItem : Item -> Node -> List Frame -> Bool -> Maybe Node
findItem item node path goingUp =
    case checkNode item node goingUp of
        Found items ->
            -- item found, remove the item and condense tree upwards
            Just (condense node.height (Items items) path)

        Down first rest ->
            -- go down
            findItem item first ({ node = node, before = [], after = rest } :: path) False

        Onwards ->
            case path of
                [] ->
                    -- nothing found
                    Nothing

                frame :: above ->
                    case frame.after of
                        next :: after ->
                            -- go right
                            findItem item next ({ node = frame.node, before = node :: frame.before, after = after } :: above) False

                        [] ->
                            -- go up
                            findItem item frame.node above True


checkNode : Item -> Node -> Bool -> Step
checkNode item node goingUp =
    case node.children of
        Items items ->
            if hasItem item.id items then
                Found (withoutItem item.id items)

            else
                Onwards

        Nodes (first :: rest) ->
            if not goingUp && contains node item then
                Down first rest

            else
                Onwards

        Nodes [] ->
            Onwards


hasItem : Int -> List Item -> Bool
hasItem id items =
    case items of
        item :: rest ->
            if item.id - id == 0 then
                True

            else
                hasItem id rest

        [] ->
            False


withoutItem : Int -> List Item -> List Item
withoutItem id items =
    case items of
        item :: rest ->
            if item.id - id == 0 then
                rest

            else
                item :: withoutItem id rest

        [] ->
            []


{-| Goes through the path, removing empty nodes and updating bboxes. Answers the root.
-}
condense : Int -> Children -> List Frame -> Node
condense height children path =
    case path of
        [] ->
            if childCount children == 0 then
                emptyLeaf

            else
                createNode height children

        frame :: above ->
            condense frame.node.height
                (Nodes
                    (pushAll frame.before
                        (if childCount children == 0 then
                            frame.after

                         else
                            createNode height children :: frame.after
                        )
                    )
                )
                above
