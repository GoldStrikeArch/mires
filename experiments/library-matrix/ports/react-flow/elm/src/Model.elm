module Model exposing (..)

{-| The types of @xyflow/system that the rendering core uses, for flat graphs.
-}

import Dict exposing (Dict)
import Json.Encode as Encode


type Position
    = Top
    | Right
    | Bottom
    | Left


type HandleType
    = Source
    | Target


type ZIndexMode
    = Auto
    | Basic
    | Manual


type ConnectionMode
    = Strict
    | Loose


type alias XY =
    { x : Float, y : Float }


type alias Dimensions =
    { width : Float, height : Float }


type alias Measured =
    { width : Maybe Float, height : Maybe Float }


type alias CoordinateExtent =
    { minX : Float, minY : Float, maxX : Float, maxY : Float }


type Extent
    = Parent
    | Bounds CoordinateExtent


type alias Transform =
    { x : Float, y : Float, zoom : Float }


type alias Viewport =
    { transform : Transform, width : Float, height : Float }


type alias Handle =
    { id : Maybe String
    , handleType : HandleType
    , position : Position
    , x : Float
    , y : Float
    , width : Maybe Float
    , height : Maybe Float
    }


type alias HandleBound =
    { id : Maybe String
    , width : Float
    , height : Float
    , nodeId : String
    , x : Float
    , y : Float
    , position : Position
    , handleType : HandleType
    }


type alias HandleBounds =
    { source : List HandleBound, target : List HandleBound }


{-| Elm cannot compare references. `revision` stands for a node's identity: every changed copy gets
the number of the change set that made it, so two versions of a node never share one.
-}
type alias Node =
    { id : String
    , revision : Int
    , position : XY
    , label : String
    , width : Maybe Float
    , height : Maybe Float
    , handles : Maybe (List Handle)
    , selected : Maybe Bool
    , dragging : Maybe Bool
    , draggable : Maybe Bool
    , selectable : Maybe Bool
    , connectable : Maybe Bool
    , focusable : Maybe Bool
    , hidden : Maybe Bool
    , zIndex : Maybe Float
    , initialWidth : Maybe Float
    , initialHeight : Maybe Float
    , origin : Maybe XY
    , extent : Maybe Extent
    , parentId : Maybe String
    , measured : Maybe Measured
    }


type alias Internals =
    { positionAbsolute : XY
    , handleBounds : Maybe HandleBounds
    , z : Float
    , userNode : Node
    , isParent : Bool
    }


{-| `value` is the node as the host's components see it, encoded once when the internal node is made.
Sending the same value again keeps an unchanged node identical for React.
-}
type alias InternalNode =
    { id : String
    , position : XY
    , label : String
    , width : Maybe Float
    , height : Maybe Float
    , handles : Maybe (List Handle)
    , selected : Maybe Bool
    , dragging : Maybe Bool
    , draggable : Maybe Bool
    , selectable : Maybe Bool
    , connectable : Maybe Bool
    , focusable : Maybe Bool
    , hidden : Maybe Bool
    , zIndex : Maybe Float
    , initialWidth : Maybe Float
    , initialHeight : Maybe Float
    , origin : Maybe XY
    , extent : Maybe Extent
    , parentId : Maybe String
    , measured : Measured
    , internals : Internals
    , value : Encode.Value
    }


type alias Edge =
    { id : String
    , revision : Int
    , source : String
    , target : String
    , sourceHandle : Maybe String
    , targetHandle : Maybe String
    , selected : Maybe Bool
    , selectable : Maybe Bool
    , focusable : Maybe Bool
    , zIndex : Maybe Float
    , interactionWidth : Maybe Float
    , value : Encode.Value
    }


type alias Connection =
    { edgeId : String
    , source : String
    , target : String
    , sourceHandle : Maybe String
    , targetHandle : Maybe String
    }


{-| A JS Map from ids to elements: a dictionary, and the elements in insertion order. Ids are unique
and a lookup is only ever cleared and refilled, so the order needs no more than a list.
-}
type alias Lookup element =
    { byId : Dict String element, inOrder : List element }


emptyLookup : Lookup element
emptyLookup =
    { byId = Dict.empty, inOrder = [] }


type alias ConnectionLookup =
    Dict String (Dict String Connection)


optional : String -> (a -> Encode.Value) -> Maybe a -> List ( String, Encode.Value ) -> List ( String, Encode.Value )
optional name encode field fields =
    case field of
        Just content ->
            ( name, encode content ) :: fields

        Nothing ->
            fields


encodeEdge : Edge -> Encode.Value
encodeEdge edge =
    Encode.object
        (( "id", Encode.string edge.id )
            :: ( "source", Encode.string edge.source )
            :: ( "target", Encode.string edge.target )
            :: ([]
                    |> optional "interactionWidth" Encode.float edge.interactionWidth
                    |> optional "focusable" Encode.bool edge.focusable
                    |> optional "selectable" Encode.bool edge.selectable
                    |> optional "selected" Encode.bool edge.selected
               )
        )


positionName : Position -> String
positionName position =
    case position of
        Top ->
            "top"

        Right ->
            "right"

        Bottom ->
            "bottom"

        Left ->
            "left"
