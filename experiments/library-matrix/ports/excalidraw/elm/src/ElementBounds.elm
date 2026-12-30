module ElementBounds exposing (common, coords, curveBounds, of_, remember, rememberUnrotated, roughOptions, unrotated)

{-| element/bounds.ts: where an element is, with and without its rotation. The package keeps the bounds of each
version in weak maps. Here `remember` puts them in the element.
-}

import Bounds exposing (Bounds)
import Curve
import Element exposing (Element, Kind(..), Roundness(..), StrokeStyle(..))
import Number
import Point exposing (Point)
import Rough exposing (Op(..))


of_ : Element -> Bounds
of_ element =
    case element.bounds of
        Just bounds ->
            bounds

        Nothing ->
            calculate element.angle element


unrotated : Element -> Bounds
unrotated element =
    if element.angle == 0 then
        of_ element

    else
        case element.unrotatedBounds of
            Just bounds ->
                bounds

            Nothing ->
                calculate 0 element


remember : Element -> Element
remember element =
    if element.bounds == Nothing then
        { element | bounds = Just (calculate element.angle element) }

    else
        element


rememberUnrotated : Element -> Element
rememberUnrotated element =
    if element.angle == 0 then
        remember element

    else if element.unrotatedBounds == Nothing then
        { element | unrotatedBounds = Just (calculate 0 element) }

    else
        element


common : List Element -> Bounds
common elements =
    if List.isEmpty elements then
        { minX = 0, minY = 0, maxX = 0, maxY = 0 }

    else
        List.foldl (\element bounds -> Bounds.union bounds (of_ element)) Bounds.empty elements


{-| `getElementAbsoluteCoords`: the box before rotation.
-}
coords : Element -> Bounds
coords element =
    let
        { x, y, width, height } =
            element
    in
    if Element.hasPoints element then
        Bounds.translate (Element.position element) (Bounds.of_ element.points)

    else
        { minX = x, minY = y, maxX = x + width, maxY = y + height }


{-| The point that the element rotates around.
-}
pivotOf : Element -> Bounds -> Point
pivotOf element box =
    if Element.hasPoints element then
        Bounds.middle box

    else
        { x = element.x + element.width / 2, y = element.y + element.height / 2 }


roughOptions : Element -> Rough.Options
roughOptions element =
    let
        maxSize =
            max element.width element.height

        minSize =
            min element.width element.height

        roughness =
            toFloat element.roughness

        keeps =
            (minSize >= 20 && maxSize >= 50)
                || (minSize >= 15 && element.roundness /= Sharp && element.kind == Line)
                || (maxSize >= 50)
    in
    { seed = element.seed
    , roughness =
        -- Small elements get less roughness.
        if keeps then
            roughness

        else if maxSize < 10 then
            min (roughness / 3) 2.5

        else
            min (roughness / 2) 2.5
    , multiStroke = element.strokeStyle == Solid
    , preserveVertices = element.roughness < 2
    , fill = element.kind == Line && Rough.isLoop element.points && element.backgroundColor /= "transparent"
    }


{-| The bounds of the curves in a path.
-}
curveBounds : (Point -> Point) -> List Op -> Bounds
curveBounds transform ops =
    let
        include op ( current, bounds ) =
            case op of
                MoveTo point ->
                    ( point, bounds )

                LineTo _ ->
                    ( current, bounds )

                CurveTo control1 control2 end ->
                    ( end
                    , Bounds.union bounds
                        (Curve.bounds
                            { start = transform current
                            , control1 = transform control1
                            , control2 = transform control2
                            , end = transform end
                            }
                        )
                    )
    in
    Tuple.second (List.foldl include ( Point.origin, Bounds.empty ) ops)


linear : Point -> Float -> Element -> Bounds
linear pivot angle element =
    let
        options =
            roughOptions element

        drawing =
            if element.roundness /= Sharp then
                Rough.curve options element.points

            else if options.fill then
                Rough.polygon options element.points

            else
                Rough.linearPath options element.points

        position =
            Element.position element
    in
    curveBounds (Point.add position >> Point.rotate pivot angle) (Rough.outline drawing)


calculate : Float -> Element -> Bounds
calculate angle element =
    let
        box =
            coords element

        { minX, minY, maxX, maxY } =
            box

        pivot =
            pivotOf element box

        ofCorners corners =
            Bounds.of_ (List.map (Point.rotate pivot angle) corners)

        ofBox =
            [ Point minX minY, Point minX maxY, Point maxX maxY, Point maxX minY ]
    in
    case element.kind of
        Freedraw ->
            let
                position =
                    Element.position element
            in
            List.map (Point.rotate (Point.subtract pivot position) angle) element.points
                |> Bounds.of_
                |> Bounds.translate position

        Line ->
            linear pivot angle element

        Arrow ->
            linear pivot angle element

        Diamond ->
            ofCorners [ Point pivot.x minY, Point pivot.x maxY, Point minX pivot.y, Point maxX pivot.y ]

        Ellipse ->
            let
                w =
                    (maxX - minX) / 2

                h =
                    (maxY - minY) / 2

                halfWidth =
                    Number.hypot (w * cos angle) (h * sin angle)

                halfHeight =
                    Number.hypot (h * cos angle) (w * sin angle)
            in
            { minX = pivot.x - halfWidth
            , minY = pivot.y - halfHeight
            , maxX = pivot.x + halfWidth
            , maxY = pivot.y + halfHeight
            }

        Rectangle ->
            ofCorners ofBox

        Marquee ->
            ofCorners ofBox
