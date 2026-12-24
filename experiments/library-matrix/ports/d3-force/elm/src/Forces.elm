module Forces exposing (Force, World, center, collide, link, manyBody, positionX, positionY)

{-| The forces of d3-force 3.0.1: manyBody.js, link.js, collide.js, x.js, y.js and center.js.

A d3 force has an `initialize` method that computes its arrays from the nodes, and it writes on the
nodes when it is called. Here a force applied to the nodes is initialised, and it returns new nodes.
Comparisons in the hot paths are written as in Quadtree.elm.

-}

import Array exposing (Array)
import Dict
import Quadtree exposing (Node, Quad(..), Step(..), quadtree, visit, visitAfter)
import Random exposing (jiggle, lcg)


{-| What the forces change: the nodes and the state of the simulation's random source.
-}
type alias World =
    { nodes : Array Node, seed : Int }


type alias Force =
    Float -> World -> World


at : Int -> Array Float -> Float
at i values =
    case Array.get i values of
        Just value ->
            value

        Nothing ->
            0


{-| The charge of a tree node and its centre.
-}
type alias Charge =
    { x : Float, y : Float, value : Float }


{-| The velocity of the node being visited and the random source, which a visit changes.
-}
type Motion
    = Motion Float Float Int


manyBody : { strength : Float, theta : Float, distanceMax : Float } -> Array Node -> Force
manyBody options initial =
    let
        strengths =
            Array.map (\_ -> options.strength) initial

        distanceMax2 =
            options.distanceMax * options.distanceMax

        theta2 =
            options.theta * options.theta

        leafCharge data chain =
            { x = data.x
            , y = data.y
            , value = List.foldl (\d sum -> sum + at d.index strengths) (0 + at data.index strengths) chain
            }

        applyTo : Float -> Quadtree.Quadtree Charge -> List Node -> Int -> List Node -> World
        applyTo alpha tree pending seed done =
            case pending of
                [] ->
                    { nodes = Array.fromList (List.reverse done), seed = seed }

                node :: rest ->
                    let
                        (Motion vx vy nextSeed) =
                            visit (attract strengths theta2 distanceMax2 alpha node) tree (Motion node.vx node.vy seed)
                    in
                    applyTo alpha tree rest nextSeed ({ index = node.index, x = node.x, y = node.y, vx = vx, vy = vy } :: done)
    in
    \alpha world ->
        applyTo alpha
            (quadtree .x .y world.nodes |> visitAfter leafCharge internalCharge)
            (Array.toList world.nodes)
            world.seed
            []


type Sum
    = Sum Float Float Float Float


{-| Accumulates the charges of the child quadrants.
-}
internalCharge : Quad Charge -> Quad Charge -> Quad Charge -> Quad Charge -> Charge
internalCharge c0 c1 c2 c3 =
    let
        (Sum strength weight x y) =
            Sum 0 0 0 0 |> gather c0 |> gather c1 |> gather c2 |> gather c3
    in
    { x = x / weight, y = y / weight, value = strength }


gather : Quad Charge -> Sum -> Sum
gather quad sum =
    case quad of
        Empty ->
            sum

        Leaf charge _ _ ->
            gatherCharge charge sum

        Internal charge _ _ _ _ ->
            gatherCharge charge sum


gatherCharge : Charge -> Sum -> Sum
gatherCharge charge ((Sum strength weight x y) as sum) =
    let
        c =
            abs charge.value
    in
    if c == 0 then
        sum

    else
        Sum (strength + charge.value) (weight + c) (x + c * charge.x) (y + c * charge.y)


{-| The visitor of `force`: d3's inner `apply`, with the options before the arguments it is called
with.
-}
attract : Array Float -> Float -> Float -> Float -> Node -> Quad Charge -> Float -> Float -> Float -> Float -> Motion -> Step Motion
attract strengths theta2 distanceMax2 alpha node =
    \quad x1 _ x2 _ motion ->
        case quad of
            Internal charge _ _ _ _ ->
                if charge.value == 0 then
                    Skip motion

                else
                    let
                        x =
                            charge.x - node.x

                        y =
                            charge.y - node.y

                        w =
                            x2 - x1

                        l =
                            x * x + y * y
                    in
                    if w * w / theta2 - l < 0 then
                        Skip (approximate distanceMax2 alpha charge.value x y l motion)

                    else
                        Descend motion

            Leaf charge data chain ->
                if charge.value == 0 then
                    Skip motion

                else
                    let
                        x =
                            charge.x - node.x

                        y =
                            charge.y - node.y

                        w =
                            x2 - x1

                        l =
                            x * x + y * y
                    in
                    if w * w / theta2 - l < 0 then
                        Skip (approximate distanceMax2 alpha charge.value x y l motion)

                    else if l - distanceMax2 >= 0 then
                        Descend motion

                    else if data.index - node.index == 0 && List.isEmpty chain then
                        -- The leaf of the node alone: d3's loop skips it.
                        Descend motion

                    else
                        Descend (process strengths alpha node x y l data chain motion)

            Empty ->
                Skip motion


{-| Applies the Barnes-Hut approximation. Limits forces for very close nodes; randomizes the direction
if coincident.
-}
approximate : Float -> Float -> Float -> Float -> Float -> Float -> Motion -> Motion
approximate distanceMax2 alpha value x y l ((Motion vx vy seed) as motion) =
    if l - distanceMax2 < 0 then
        if x == 0 || y == 0 || l < 1 then
            let
                (Near nx ny nl nextSeed) =
                    limit x y l seed
            in
            Motion (vx + nx * value * alpha / nl) (vy + ny * value * alpha / nl) nextSeed

        else
            Motion (vx + x * value * alpha / l) (vy + y * value * alpha / l) seed

    else
        motion


{-| Processes the points of a leaf directly.
-}
process : Array Float -> Float -> Node -> Float -> Float -> Float -> Node -> List Node -> Motion -> Motion
process strengths alpha node x y l data chain (Motion vx vy seed) =
    if x == 0 || y == 0 || l < 1 then
        let
            (Near nx ny nl nextSeed) =
                limit x y l seed
        in
        processChain strengths alpha node.index nx ny nl data chain vx vy nextSeed

    else
        processChain strengths alpha node.index x y l data chain vx vy seed


processChain : Array Float -> Float -> Int -> Float -> Float -> Float -> Node -> List Node -> Float -> Float -> Int -> Motion
processChain strengths alpha index x y l data chain vx vy seed =
    let
        w =
            if data.index - index == 0 then
                0

            else
                at data.index strengths * alpha / l

        nextVx =
            if data.index - index == 0 then
                vx

            else
                vx + x * w

        nextVy =
            if data.index - index == 0 then
                vy

            else
                vy + y * w
    in
    case chain of
        [] ->
            Motion nextVx nextVy seed

        next :: rest ->
            processChain strengths alpha index x y l next rest nextVx nextVy seed


{-| `x`, `y`, `l` and the random source after d3's three statements for close and coincident points.
-}
type Near
    = Near Float Float Float Int


limit : Float -> Float -> Float -> Int -> Near
limit x y l seed =
    let
        (Near x1 y1 l1 seed1) =
            separate x y l seed
    in
    Near x1
        y1
        (if l1 < 1 then
            sqrt (1 * l1)

         else
            l1
        )
        seed1


{-| `if (x === 0) x = jiggle(random), l += x * x;` and the same for `y`.
-}
separate : Float -> Float -> Float -> Int -> Near
separate x y l seed =
    let
        seed1 =
            if x == 0 then
                lcg seed

            else
                seed

        x1 =
            if x == 0 then
                jiggle seed1

            else
                x

        l1 =
            if x == 0 then
                l + x1 * x1

            else
                l
    in
    if y == 0 then
        let
            seed2 =
                lcg seed1

            y2 =
                jiggle seed2
        in
        Near x1 y2 (l1 + y2 * y2) seed2

    else
        Near x1 y l1 seed1


{-| A link with its ends resolved and the values d3 keeps in arrays beside the links.
-}
type alias Link =
    { index : Int, source : Int, target : Int, strength : Float, distance : Float, bias : Float }


{-| Fails if a link names no node, where d3 throws.
-}
link : { distance : Float, iterations : Int } -> List { source : Int, target : Int } -> Array Node -> Result String Force
link options ids nodes =
    let
        nodeById =
            Array.foldl (\node dict -> Dict.insert node.index node dict) Dict.empty nodes

        find id =
            case Dict.get id nodeById of
                Just node ->
                    Ok node.index

                Nothing ->
                    Err ("node not found: " ++ String.fromInt id)

        resolve pending index done =
            case pending of
                [] ->
                    Ok (List.reverse done)

                { source, target } :: rest ->
                    case ( find source, find target ) of
                        ( Ok s, Ok t ) ->
                            resolve rest (index + 1) ({ index = index, source = s, target = t } :: done)

                        ( Err message, _ ) ->
                            Err message

                        ( _, Err message ) ->
                            Err message

        initialize links =
            let
                count =
                    List.foldl (\l counts -> counts |> increment l.source |> increment l.target)
                        (Array.repeat (Array.length nodes) 0)
                        links

                valued l =
                    let
                        source =
                            at l.source count

                        target =
                            at l.target count
                    in
                    { index = l.index
                    , source = l.source
                    , target = l.target
                    , strength = 1 / min source target
                    , distance = options.distance
                    , bias = source / (source + target)
                    }
            in
            iterate options.iterations (List.map valued links)
    in
    Result.map initialize (resolve ids 0 [])


increment : Int -> Array Float -> Array Float
increment i counts =
    Array.set i (at i counts + 1) counts


iterate : Int -> List Link -> Force
iterate iterations links alpha world =
    if iterations <= 0 then
        world

    else
        iterate (iterations - 1) links alpha (pull alpha links world.nodes world.seed)


pull : Float -> List Link -> Array Node -> Int -> World
pull alpha links nodes seed =
    case links of
        [] ->
            { nodes = nodes, seed = seed }

        l :: rest ->
            case Array.get l.source nodes of
                Nothing ->
                    pull alpha rest nodes seed

                Just source ->
                    case Array.get l.target nodes of
                        Nothing ->
                            pull alpha rest nodes seed

                        Just target ->
                            let
                                dx =
                                    target.x + target.vx - source.x - source.vx

                                xIsRandom =
                                    dx == 0 || isNaN dx

                                seed1 =
                                    if xIsRandom then
                                        lcg seed

                                    else
                                        seed

                                x =
                                    if xIsRandom then
                                        jiggle seed1

                                    else
                                        dx

                                dy =
                                    target.y + target.vy - source.y - source.vy

                                yIsRandom =
                                    dy == 0 || isNaN dy

                                seed2 =
                                    if yIsRandom then
                                        lcg seed1

                                    else
                                        seed1

                                y =
                                    if yIsRandom then
                                        jiggle seed2

                                    else
                                        dy

                                length =
                                    sqrt (x * x + y * y)

                                scale =
                                    (length - l.distance) / length * alpha * l.strength

                                mx =
                                    x * scale

                                my =
                                    y * scale

                                b =
                                    l.bias

                                pulled =
                                    { index = target.index, x = target.x, y = target.y, vx = target.vx - mx * b, vy = target.vy - my * b }

                                -- A link from a node to itself reads its own write.
                                from =
                                    if l.source - l.target == 0 then
                                        pulled

                                    else
                                        source

                                c =
                                    1 - b
                            in
                            pull alpha
                                rest
                                (nodes
                                    |> Array.set l.target pulled
                                    |> Array.set l.source { index = from.index, x = from.x, y = from.y, vx = from.vx + mx * c, vy = from.vy + my * c }
                                )
                                seed2


{-| The state of a visit of `collide`: every node as the visit leaves it, except the velocity of the
node being visited, which is held apart, and the random source.
-}
type Contact
    = Contact (Array Node) Float Float Int


collide : { radius : Float, iterations : Int } -> Array Node -> Force
collide options initial =
    let
        radii =
            Array.map (\_ -> options.radius) initial

        leafRadius data _ =
            at data.index radii

        repeat iterations world =
            if iterations <= 0 then
                world

            else
                let
                    tree =
                        quadtree (\d -> d.x + d.vx) (\d -> d.y + d.vy) world.nodes |> visitAfter leafRadius largestRadius
                in
                repeat (iterations - 1) (collideFrom 0 radii tree world.nodes world.seed)
    in
    \_ world -> repeat options.iterations world


{-| The largest radius of the child quadrants.
-}
largestRadius : Quad Float -> Quad Float -> Quad Float -> Quad Float -> Float
largestRadius c0 c1 c2 c3 =
    0 |> largerRadius c0 |> largerRadius c1 |> largerRadius c2 |> largerRadius c3


largerRadius : Quad Float -> Float -> Float
largerRadius quad r =
    case quad of
        Empty ->
            r

        Leaf own _ _ ->
            if own - r > 0 then
                own

            else
                r

        Internal own _ _ _ _ ->
            if own - r > 0 then
                own

            else
                r


collideFrom : Int -> Array Float -> Quadtree.Quadtree Float -> Array Node -> Int -> World
collideFrom i radii tree nodes seed =
    case Array.get i nodes of
        Nothing ->
            { nodes = nodes, seed = seed }

        Just node ->
            let
                (Contact others vx vy nextSeed) =
                    visit (touch node.index (at node.index radii) (node.x + node.vx) (node.y + node.vy))
                        tree
                        (Contact nodes node.vx node.vy seed)
            in
            collideFrom (i + 1)
                radii
                tree
                (if vx - node.vx == 0 && vy - node.vy == 0 then
                    others

                 else
                    Array.set i { index = node.index, x = node.x, y = node.y, vx = vx, vy = vy } others
                )
                nextSeed


{-| The visitor of `force`: d3's inner `apply`, with what it captures before the arguments it is
called with.
-}
touch : Int -> Float -> Float -> Float -> Quad Float -> Float -> Float -> Float -> Float -> Contact -> Step Contact
touch index ri xi yi =
    let
        ri2 =
            ri * ri
    in
    \quad x0 y0 x1 y1 contact ->
        case quad of
            Leaf rj snapshot _ ->
                if snapshot.index - index > 0 then
                    Skip (push index ri2 (ri + rj) rj xi yi snapshot.index contact)

                else
                    Skip contact

            Internal rj _ _ _ _ ->
                let
                    r =
                        ri + rj
                in
                if x0 - (xi + r) > 0 || x1 - (xi - r) < 0 || y0 - (yi + r) > 0 || y1 - (yi - r) < 0 then
                    Skip contact

                else
                    Descend contact

            Empty ->
                Skip contact


{-| Pushes two overlapping nodes apart.
-}
push : Int -> Float -> Float -> Float -> Float -> Float -> Int -> Contact -> Contact
push index ri2 r rj xi yi other ((Contact nodes vx vy seed) as contact) =
    case Array.get other nodes of
        Nothing ->
            contact

        Just data ->
            let
                dx =
                    xi - data.x - data.vx

                dy =
                    yi - data.y - data.vy

                l0 =
                    dx * dx + dy * dy
            in
            if l0 - r * r < 0 then
                let
                    (Near x y l1 nextSeed) =
                        separate dx dy l0 seed

                    length =
                        sqrt l1

                    scale =
                        (r - length) / length * 1

                    mx =
                        x * scale

                    my =
                        y * scale

                    rj2 =
                        rj * rj

                    share =
                        rj2 / (ri2 + rj2)

                    rest =
                        1 - share
                in
                Contact
                    (Array.set other { index = data.index, x = data.x, y = data.y, vx = data.vx - mx * rest, vy = data.vy - my * rest } nodes)
                    (vx + mx * share)
                    (vy + my * share)
                    nextSeed

            else
                contact


positionX : Float -> Float -> Array Node -> Force
positionX x strength initial =
    let
        xz =
            Array.map (\_ -> x) initial

        strengths =
            Array.map (usable strength) xz
    in
    \alpha world ->
        { nodes =
            Array.indexedMap
                (\i node ->
                    { index = node.index
                    , x = node.x
                    , y = node.y
                    , vx = node.vx + (at i xz - node.x) * at i strengths * alpha
                    , vy = node.vy
                    }
                )
                world.nodes
        , seed = world.seed
        }


positionY : Float -> Float -> Array Node -> Force
positionY y strength initial =
    let
        yz =
            Array.map (\_ -> y) initial

        strengths =
            Array.map (usable strength) yz
    in
    \alpha world ->
        { nodes =
            Array.indexedMap
                (\i node ->
                    { index = node.index
                    , x = node.x
                    , y = node.y
                    , vx = node.vx
                    , vy = node.vy + (at i yz - node.y) * at i strengths * alpha
                    }
                )
                world.nodes
        , seed = world.seed
        }


{-| `isNaN(target) ? 0 : strength`
-}
usable : Float -> Float -> Float
usable strength target =
    if isNaN target then
        0

    else
        strength


center : Float -> Float -> Force
center x y _ world =
    let
        n =
            toFloat (Array.length world.nodes)

        sx =
            (Array.foldl (\node sum -> sum + node.x) 0 world.nodes / n - x) * 1

        sy =
            (Array.foldl (\node sum -> sum + node.y) 0 world.nodes / n - y) * 1
    in
    { nodes =
        Array.map
            (\node -> { index = node.index, x = node.x - sx, y = node.y - sy, vx = node.vx, vy = node.vy })
            world.nodes
    , seed = world.seed
    }
