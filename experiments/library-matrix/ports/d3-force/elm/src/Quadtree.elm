module Quadtree exposing (Node, Quad(..), Quadtree, Step(..), quadtree, visit, visitAfter)

{-| The parts of d3-quadtree 3.0.1 that d3-force uses: quadtree.js, add.js (`addAll`, `add`),
cover.js, quad.js, visit.js and visitAfter.js.

Elm compiles `a < b` between two values that are not literals to a call of its generic comparison,
and `a == b` to its structural equality. The hot paths compare a difference with 0 instead, which
compiles to JavaScript's operator and is equivalent for finite doubles.

-}

import Array exposing (Array)


{-| A simulation node. A tree holds the nodes as they were when it was built.
-}
type alias Node =
    { index : Int, x : Float, y : Float, vx : Float, vy : Float }


{-| A node of the tree. d3's forces write their annotation on it; here `visitAfter` returns a tree
that has one in every node. A leaf holds the nodes of coincident points in d3's `next` order.
-}
type Quad a
    = Empty
    | Leaf a Node (List Node)
    | Internal a (Quad a) (Quad a) (Quad a) (Quad a)


type alias Quadtree a =
    { x0 : Float, y0 : Float, x1 : Float, y1 : Float, root : Quad a }


{-| quad.js: the stack of a traversal, whose frames hold a tree node and its bounds.
-}
type Stack a
    = Bottom
    | Frame (Quad a) Float Float Float Float (Stack a)


type alias Point =
    { x : Float, y : Float, data : Node }


cover : Float -> Float -> Quadtree () -> Quadtree ()
cover x y tree =
    if isNaN x || isNaN y then
        tree

    else if isNaN tree.x0 then
        -- Integer extents, so that doubling them later is exact.
        let
            x0 =
                toFloat (floor x)

            y0 =
                toFloat (floor y)
        in
        { x0 = x0, y0 = y0, x1 = x0 + 1, y1 = y0 + 1, root = tree.root }

    else
        let
            z =
                tree.x1 - tree.x0
        in
        extend x
            y
            (if z == 0 then
                1

             else
                z
            )
            tree.root
            tree


{-| The loop of `cover`: doubles the bounds towards the point and wraps `node` each time. d3 wraps a
leaf or an empty root too, and then keeps the old root.
-}
extend : Float -> Float -> Float -> Quad () -> Quadtree () -> Quadtree ()
extend x y size node tree =
    let
        { x0, y0, x1, y1 } =
            tree
    in
    if x0 > x || x >= x1 || y0 > y || y >= y1 then
        let
            z =
                size * 2
        in
        if y < y0 then
            if x < x0 then
                extend x y z (Internal () Empty Empty Empty node) { x0 = x1 - z, y0 = y1 - z, x1 = x1, y1 = y1, root = tree.root }

            else
                extend x y z (Internal () Empty Empty node Empty) { x0 = x0, y0 = y1 - z, x1 = x0 + z, y1 = y1, root = tree.root }

        else if x < x0 then
            extend x y z (Internal () Empty node Empty Empty) { x0 = x1 - z, y0 = y0, x1 = x1, y1 = y0 + z, root = tree.root }

        else
            extend x y z (Internal () node Empty Empty Empty) { x0 = x0, y0 = y0, x1 = x0 + z, y1 = y0 + z, root = tree.root }

    else
        case tree.root of
            Internal _ _ _ _ _ ->
                { x0 = x0, y0 = y0, x1 = x1, y1 = y1, root = node }

            _ ->
                tree


{-| The loop of `add`. d3 writes the new leaf into its parent; here the path to it is copied, so the
loop is a recursion as deep as the tree.
-}
add : (Node -> Float) -> (Node -> Float) -> Point -> Float -> Float -> Float -> Float -> Quad () -> Quad ()
add getX getY point x0 y0 x1 y1 node =
    case node of
        -- Find the existing leaf for the new point, or add it.
        Internal _ c0 c1 c2 c3 ->
            let
                xm =
                    (x0 + x1) / 2

                ym =
                    (y0 + y1) / 2
            in
            if point.y - ym >= 0 then
                if point.x - xm >= 0 then
                    Internal () c0 c1 c2 (add getX getY point xm ym x1 y1 c3)

                else
                    Internal () c0 c1 (add getX getY point x0 ym xm y1 c2) c3

            else if point.x - xm >= 0 then
                Internal () c0 (add getX getY point xm y0 x1 ym c1) c2 c3

            else
                Internal () (add getX getY point x0 y0 xm ym c0) c1 c2 c3

        Empty ->
            Leaf () point.data []

        Leaf _ data chain ->
            let
                xp =
                    getX data

                yp =
                    getY data
            in
            if point.x - xp == 0 && point.y - yp == 0 then
                -- Exactly coincident with the existing point: chain the leaves.
                Leaf () point.data (data :: chain)

            else
                -- Otherwise, split the leaf until the old and new point are separated.
                split point (Leaf () point.data []) xp yp node x0 y0 x1 y1


split : Point -> Quad () -> Float -> Float -> Quad () -> Float -> Float -> Float -> Float -> Quad ()
split point leaf xp yp old x0 y0 x1 y1 =
    let
        xm =
            (x0 + x1) / 2

        ym =
            (y0 + y1) / 2

        i =
            quadrant (point.x - xm >= 0) (point.y - ym >= 0)

        j =
            quadrant (xp - xm >= 0) (yp - ym >= 0)
    in
    if i - j == 0 then
        case i of
            0 ->
                Internal () (split point leaf xp yp old x0 y0 xm ym) Empty Empty Empty

            1 ->
                Internal () Empty (split point leaf xp yp old xm y0 x1 ym) Empty Empty

            2 ->
                Internal () Empty Empty (split point leaf xp yp old x0 ym xm y1) Empty

            _ ->
                Internal () Empty Empty Empty (split point leaf xp yp old xm ym x1 y1)

    else
        let
            slot k =
                if k - i == 0 then
                    leaf

                else if k - j == 0 then
                    old

                else
                    Empty
        in
        Internal () (slot 0) (slot 1) (slot 2) (slot 3)


{-| `bottom << 1 | right`
-}
quadrant : Bool -> Bool -> Int
quadrant right bottom =
    if bottom then
        if right then
            3

        else
            2

    else if right then
        1

    else
        0


{-| `quadtree(nodes, x, y)`, with `addAll`.
-}
quadtree : (Node -> Float) -> (Node -> Float) -> Array Node -> Quadtree ()
quadtree getX getY nodes =
    let
        nan =
            0 / 0

        infinity =
            1 / 0

        empty =
            { x0 = nan, y0 = nan, x1 = nan, y1 = nan, root = Empty }

        -- Compute the points and their extent. `foldr` leaves the list in the order of the nodes.
        points =
            Array.foldr
                (\d rest ->
                    let
                        x =
                            getX d

                        y =
                            getY d
                    in
                    if isNaN x || isNaN y then
                        rest

                    else
                        { x = x, y = y, data = d } :: rest
                )
                []
                nodes

        bounds =
            extent infinity infinity -infinity -infinity points
    in
    if bounds.x0 > bounds.x1 || bounds.y0 > bounds.y1 then
        empty

    else
        -- Expand the tree to cover the new points, then add them.
        let
            tree =
                empty |> cover bounds.x0 bounds.y0 |> cover bounds.x1 bounds.y1

            { x0, y0, x1, y1 } =
                tree
        in
        { x0 = x0
        , y0 = y0
        , x1 = x1
        , y1 = y1
        , root = List.foldl (\point root -> add getX getY point x0 y0 x1 y1 root) tree.root points
        }


extent : Float -> Float -> Float -> Float -> List Point -> { x0 : Float, y0 : Float, x1 : Float, y1 : Float }
extent x0 y0 x1 y1 points =
    case points of
        [] ->
            { x0 = x0, y0 = y0, x1 = x1, y1 = y1 }

        { x, y } :: rest ->
            extent
                (if x - x0 < 0 then
                    x

                 else
                    x0
                )
                (if y - y0 < 0 then
                    y

                 else
                    y0
                )
                (if x - x1 > 0 then
                    x

                 else
                    x1
                )
                (if y - y1 > 0 then
                    y

                 else
                    y1
                )
                rest


push : Quad a -> Float -> Float -> Float -> Float -> Stack a -> Stack a
push node x0 y0 x1 y1 below =
    case node of
        Empty ->
            below

        _ ->
            Frame node x0 y0 x1 y1 below


{-| What a visitor of `visit` returns: the new state, and whether to skip the children, which d3's
callback says by returning true.
-}
type Step state
    = Skip state
    | Descend state


{-| Pre-order on an explicit stack, threading a state through the callback.
-}
visit : (Quad a -> Float -> Float -> Float -> Float -> state -> Step state) -> Quadtree a -> state -> state
visit callback tree state =
    visiting callback (push tree.root tree.x0 tree.y0 tree.x1 tree.y1 Bottom) state


visiting : (Quad a -> Float -> Float -> Float -> Float -> state -> Step state) -> Stack a -> state -> state
visiting callback quads state =
    case quads of
        Bottom ->
            state

        Frame node x0 y0 x1 y1 below ->
            case callback node x0 y0 x1 y1 state of
                Skip next ->
                    visiting callback below next

                Descend next ->
                    case node of
                        Internal _ c0 c1 c2 c3 ->
                            let
                                xm =
                                    (x0 + x1) / 2

                                ym =
                                    (y0 + y1) / 2
                            in
                            visiting callback
                                (push c0 x0 y0 xm ym (push c1 xm y0 x1 ym (push c2 x0 ym xm y1 (push c3 xm ym x1 y1 below))))
                                next

                        _ ->
                            visiting callback below next


{-| Post-order: the reverse of the order in which a stack walk meets the nodes. Instead of writing on
the node, the callbacks return its annotation, from a leaf's nodes or an internal node's annotated
children.
-}
visitAfter : (Node -> List Node -> a) -> (Quad a -> Quad a -> Quad a -> Quad a -> a) -> Quadtree () -> Quadtree a
visitAfter ofLeaf ofInternal tree =
    { x0 = tree.x0
    , y0 = tree.y0
    , x1 = tree.x1
    , y1 = tree.y1
    , root =
        annotate ofLeaf
            ofInternal
            (reversed (push tree.root tree.x0 tree.y0 tree.x1 tree.y1 Bottom) Bottom)
            []
    }


{-| The first loop of `visitAfter`: moves every frame from `quads` to `next`.
-}
reversed : Stack () -> Stack () -> Stack ()
reversed quads next =
    case quads of
        Bottom ->
            next

        Frame node x0 y0 x1 y1 below ->
            reversed
                (case node of
                    Internal _ c0 c1 c2 c3 ->
                        let
                            xm =
                                (x0 + x1) / 2

                            ym =
                                (y0 + y1) / 2
                        in
                        push c3 xm ym x1 y1 (push c2 x0 ym xm y1 (push c1 xm y0 x1 ym (push c0 x0 y0 xm ym below)))

                    _ ->
                        below
                )
                (Frame node x0 y0 x1 y1 next)


{-| The second loop: `done` holds the annotated nodes whose parent is still to come, last first.
-}
annotate : (Node -> List Node -> a) -> (Quad a -> Quad a -> Quad a -> Quad a -> a) -> Stack () -> List (Quad a) -> Quad a
annotate ofLeaf ofInternal next done =
    case next of
        Bottom ->
            top done

        Frame node _ _ _ _ below ->
            case node of
                Internal _ c0 c1 c2 c3 ->
                    let
                        done2 =
                            without c3 done

                        done1 =
                            without c2 done2

                        done0 =
                            without c1 done1

                        q0 =
                            child c0 done0

                        q1 =
                            child c1 done1

                        q2 =
                            child c2 done2

                        q3 =
                            child c3 done
                    in
                    annotate ofLeaf ofInternal below (Internal (ofInternal q0 q1 q2 q3) q0 q1 q2 q3 :: without c0 done0)

                Leaf _ data chain ->
                    annotate ofLeaf ofInternal below (Leaf (ofLeaf data chain) data chain :: done)

                Empty ->
                    annotate ofLeaf ofInternal below done


top : List (Quad a) -> Quad a
top done =
    case done of
        quad :: _ ->
            quad

        [] ->
            Empty


{-| The annotated version of a child, which is the last one done unless the child is empty.
-}
child : Quad () -> List (Quad a) -> Quad a
child quad done =
    case quad of
        Empty ->
            Empty

        _ ->
            top done


{-| The annotated nodes left when that child is taken.
-}
without : Quad () -> List (Quad a) -> List (Quad a)
without quad done =
    case quad of
        Empty ->
            done

        _ ->
            List.drop 1 done
