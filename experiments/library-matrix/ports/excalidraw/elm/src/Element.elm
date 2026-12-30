module Element exposing (Element, Kind(..), Properties, Roundness(..), StrokeStyle(..), Update, hasPoints, isLinear, isTransparent, mutate, new, none, position, roundnessCode, sizeOf, updated)

{-| Elements, and the two ways to change one: `mutateElement`, and `newElementWith` for a new version. Both give a
new record here.
-}

import Bounds exposing (Bounds)
import Point exposing (Point)
import Random exposing (Random)


type Kind
    = Rectangle
    | Diamond
    | Ellipse
    | Line
    | Arrow
    | Freedraw
    | Marquee


type StrokeStyle
    = Solid
    | Dashed
    | Dotted


{-| The package's roundness types. `Sharp` is its null.
-}
type Roundness
    = Sharp
    | Proportional
    | Adaptive


roundnessCode : Roundness -> Int
roundnessCode roundness =
    case roundness of
        Sharp ->
            0

        Proportional ->
            2

        Adaptive ->
            3


{-| The points are relative to the position, and there are none for boxes. The bounds are there when they were
computed for this version (see ElementBounds).
-}
type alias Element =
    { id : String
    , kind : Kind
    , x : Float
    , y : Float
    , width : Float
    , height : Float
    , angle : Float
    , strokeColor : String
    , backgroundColor : String
    , fillStyle : String
    , strokeWidth : Int
    , strokeStyle : StrokeStyle
    , roughness : Int
    , opacity : Int
    , roundness : Roundness
    , groupIds : List String
    , index : Maybe String
    , seed : Int
    , version : Int
    , versionNonce : Int
    , isDeleted : Bool
    , points : List Point
    , bounds : Maybe Bounds
    , unrotatedBounds : Maybe Bounds
    }


type alias Properties =
    { x : Float
    , y : Float
    , width : Float
    , height : Float
    , angle : Float
    , backgroundColor : String
    , strokeWidth : Int
    , strokeStyle : StrokeStyle
    , roughness : Int
    , roundness : Roundness
    , points : List Point
    }


new : String -> Kind -> Properties -> Random Element
new id kind properties =
    Random.nonce
        |> Random.map
            (\seed ->
                { id = id
                , kind = kind
                , x = properties.x
                , y = properties.y
                , width = properties.width
                , height = properties.height
                , angle = properties.angle
                , strokeColor = "#1e1e1e"
                , backgroundColor = properties.backgroundColor
                , fillStyle = "solid"
                , strokeWidth = properties.strokeWidth
                , strokeStyle = properties.strokeStyle
                , roughness = properties.roughness
                , opacity = 100
                , roundness = properties.roundness
                , groupIds = []
                , index = Nothing
                , seed = seed
                , version = 1
                , versionNonce = 0
                , isDeleted = False
                , points = properties.points
                , bounds = Nothing
                , unrotatedBounds = Nothing
                }
            )


position : Element -> Point
position { x, y } =
    { x = x, y = y }


isLinear : Element -> Bool
isLinear { kind } =
    kind == Line || kind == Arrow


hasPoints : Element -> Bool
hasPoints element =
    isLinear element || element.kind == Freedraw


isTransparent : Element -> Bool
isTransparent { backgroundColor } =
    case String.length backgroundColor of
        5 ->
            String.endsWith "0" backgroundColor

        9 ->
            String.endsWith "00" backgroundColor

        _ ->
            backgroundColor == "transparent"


{-| Some properties of an element: a change to it, or one side of a delta.
-}
type alias Update =
    { x : Maybe Float
    , y : Maybe Float
    , width : Maybe Float
    , height : Maybe Float
    , angle : Maybe Float
    , points : Maybe (List Point)
    , backgroundColor : Maybe String
    , strokeWidth : Maybe Int
    , roundness : Maybe Roundness
    , groupIds : Maybe (List String)
    , index : Maybe String
    , isDeleted : Maybe Bool
    , version : Maybe Int
    , versionNonce : Maybe Int
    }


none : Update
none =
    { x = Nothing
    , y = Nothing
    , width = Nothing
    , height = Nothing
    , angle = Nothing
    , points = Nothing
    , backgroundColor = Nothing
    , strokeWidth = Nothing
    , roundness = Nothing
    , groupIds = Nothing
    , index = Nothing
    , isDeleted = Nothing
    , version = Nothing
    , versionNonce = Nothing
    }


differs : Maybe a -> a -> Bool
differs value current =
    case value of
        Just next ->
            next /= current

        Nothing ->
            False


{-| `mutateElement`: a new version only if anything is different. Only gestures and the order use it, and they change
nothing but geometry and the index.
-}
mutate : Update -> Element -> Random Element
mutate update element =
    let
        size =
            Maybe.map sizeOf update.points

        width =
            orElse (Maybe.map Tuple.first size) update.width

        height =
            orElse (Maybe.map Tuple.second size) update.height

        hasNewPoints =
            case update.points of
                Just points ->
                    not (samePoints points element.points)

                Nothing ->
                    False

        hasNewIndex =
            update.index /= Nothing && update.index /= element.index

        -- An equal value is not assigned, because it could change 0 to -0.
        next value current =
            if differs value current then
                Maybe.withDefault current value

            else
                current
    in
    if
        differs update.x element.x
            || differs update.y element.y
            || differs width element.width
            || differs height element.height
            || differs update.angle element.angle
            || hasNewPoints
            || hasNewIndex
    then
        Random.nonce
            |> Random.map
                (\nonce ->
                    { element
                        | x = next update.x element.x
                        , y = next update.y element.y
                        , width = next width element.width
                        , height = next height element.height
                        , angle = next update.angle element.angle
                        , points =
                            if hasNewPoints then
                                Maybe.withDefault element.points update.points

                            else
                                element.points
                        , index = orElse element.index update.index
                        , version = element.version + 1
                        , versionNonce = nonce
                        , bounds = Nothing
                        , unrotatedBounds = Nothing
                    }
                )

    else
        Random.succeed element


{-| `newElementWith`: a new version of the element, or the element itself without a change.
-}
updated : Update -> Element -> Random Element
updated update element =
    if changes update element then
        Maybe.withDefault Random.nonce (Maybe.map Random.succeed update.versionNonce)
            |> Random.map
                (\nonce ->
                    { element
                        | x = Maybe.withDefault element.x update.x
                        , y = Maybe.withDefault element.y update.y
                        , width = Maybe.withDefault element.width update.width
                        , height = Maybe.withDefault element.height update.height
                        , angle = Maybe.withDefault element.angle update.angle
                        , points = Maybe.withDefault element.points update.points
                        , backgroundColor = Maybe.withDefault element.backgroundColor update.backgroundColor
                        , strokeWidth = Maybe.withDefault element.strokeWidth update.strokeWidth
                        , roundness = Maybe.withDefault element.roundness update.roundness
                        , groupIds = Maybe.withDefault element.groupIds update.groupIds
                        , index = orElse element.index update.index
                        , isDeleted = Maybe.withDefault element.isDeleted update.isDeleted
                        , version = Maybe.withDefault (element.version + 1) update.version
                        , versionNonce = nonce
                        , bounds = Nothing
                        , unrotatedBounds = Nothing
                    }
                )

    else
        Random.succeed element


{-| Lists and a roundness count as a change even when they are equal, as objects do in the package.
-}
changes : Update -> Element -> Bool
changes update element =
    differs update.x element.x
        || differs update.y element.y
        || differs update.width element.width
        || differs update.height element.height
        || differs update.angle element.angle
        || (update.points /= Nothing)
        || differs update.backgroundColor element.backgroundColor
        || differs update.strokeWidth element.strokeWidth
        || (update.roundness /= Nothing && (update.roundness /= Just Sharp || element.roundness /= Sharp))
        || (update.groupIds /= Nothing)
        || (update.index /= Nothing && update.index /= element.index)
        || differs update.isDeleted element.isDeleted
        || differs update.version element.version
        || differs update.versionNonce element.versionNonce


orElse : Maybe a -> Maybe a -> Maybe a
orElse default value =
    if value == Nothing then
        default

    else
        value


{-| Like the package, never looks at the first point.
-}
samePoints : List Point -> List Point -> Bool
samePoints a b =
    case ( a, b ) of
        ( _ :: restA, _ :: restB ) ->
            restA == restB

        _ ->
            a == b


{-| The width and the height of the box around the points.
-}
sizeOf : List Point -> ( Float, Float )
sizeOf points =
    let
        bounds =
            Bounds.of_ points
    in
    ( Bounds.width bounds, Bounds.height bounds )
