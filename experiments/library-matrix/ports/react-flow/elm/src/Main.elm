port module Main exposing (main)

{-| The data of React Flow's stores, its system functions, the application's nodes and edges, and
the choices of the driver in libraries/react-flow/reference.mjs. The JS host (js/index.js) holds the
React components, their subscriptions and the DOM. It asks one question at a time and gets the
answer before `send` returns.
-}

import Adopt
import Changeset exposing (Change(..), Changeset)
import Connections
import Dict exposing (Dict)
import Geometry exposing (EdgePosition)
import Json.Decode as Decode exposing (Decoder)
import Json.Encode as Encode
import Model exposing (..)
import Random
import Set


port request : (Decode.Value -> msg) -> Sub msg


port reply : Encode.Value -> Cmd msg


type alias Model =
    { driver : Driver
    , app : App
    , store : Store
    }


type alias Driver =
    { random : Int
    , content : Int
    , columns : Int
    , nodeCount : Int
    , edgeCount : Int
    , hash : Int
    , items : List DragItem
    }


type alias DragItem =
    { id : String, position : XY }


{-| The application's controlled state. `changes` counts the change sets, and the two `pending`
fields are what the next state updater of the host applies.
-}
type alias App =
    { nodes : List Node
    , edges : List Edge
    , changes : Int
    , pendingNodes : Changeset Node
    , pendingEdges : EdgeUpdate
    }


type EdgeUpdate
    = Changes (Changeset Edge)
    | Concat (List Edge)
    | Without String


type alias Store =
    { viewport : Viewport
    , nodes : List Node
    , nodeLookup : Lookup InternalNode
    , nodesInitialized : Bool
    , edges : List Edge
    , edgeLookup : Lookup Edge
    , connectionLookup : ConnectionLookup
    }


type alias Input =
    { seed : Int, salt : Int, nodes : Int, extraEdges : Int, width : Float, height : Float }


type Msg
    = Start Input
      -- the application and the stores' actions
    | ApplyNodeChanges
    | UpdateEdges
    | SetNodes
    | SetEdges
    | UpdateNodePositions Bool
    | AddSelectedNodes (List String)
    | AddSelectedEdges (List String)
      -- selectors and geometry
    | NodeIds (Maybe Viewport)
    | EdgeIds (Maybe Viewport)
    | NodeDimensions String
    | EdgeGeometry String
    | BezierPath EdgePosition
      -- the driver
    | Pick Int
    | DragSelected Int
    | DragNode String
    | MoveItems
    | Pan
    | Zoom
    | Rename
    | AddFive
    | RemoveOne
    | Row RowInput
    | Invalid


main : Program () Model Msg
main =
    Platform.worker
        { init = \_ -> ( start (Input 0 0 0 0 0 0), Cmd.none )
        , update = update
        , subscriptions = \_ -> request (Decode.decodeValue message >> Result.withDefault Invalid)
        }


update : Msg -> Model -> ( Model, Cmd Msg )
update msg model =
    case msg of
        Start input ->
            let
                started =
                    start input
            in
            ( started, reply (encodeViewport started.store.viewport) )

        ApplyNodeChanges ->
            let
                app =
                    model.app

                nodes =
                    Changeset.applyToNodes (app.changes + 1) app.pendingNodes app.nodes
            in
            ( { model | app = { app | nodes = nodes, changes = app.changes + 1 } }, reply (token (app.changes + 1)) )

        UpdateEdges ->
            let
                app =
                    model.app

                edges =
                    case app.pendingEdges of
                        Changes changeset ->
                            Changeset.applyToEdges (app.changes + 1) changeset app.edges

                        Concat added ->
                            app.edges ++ added

                        Without id ->
                            List.filter (\edge -> edge.source /= id && edge.target /= id) app.edges
            in
            ( { model | app = { app | edges = edges, changes = app.changes + 1 } }, reply (token (app.changes + 1)) )

        SetNodes ->
            let
                store =
                    model.store

                adopted =
                    Adopt.adoptUserNodes model.app.nodes store.nodeLookup
            in
            ( { model
                | store =
                    { store
                        | nodes = model.app.nodes
                        , nodeLookup = adopted.nodeLookup
                        , nodesInitialized = adopted.nodesInitialized
                    }
              }
            , reply
                (Encode.object
                    [ ( "hasSubflows", Encode.bool adopted.hasSubflows )
                    , ( "updated", encodeUpdated adopted.nodeLookup.byId adopted.updatedNodes )
                    ]
                )
            )

        SetEdges ->
            let
                store =
                    model.store

                updated =
                    Connections.updateConnectionLookup store.connectionLookup store.edgeLookup model.app.edges
            in
            ( { model
                | store =
                    { store
                        | edges = model.app.edges
                        , edgeLookup = updated.edgeLookup
                        , connectionLookup = updated.connectionLookup
                    }
              }
            , reply (Encode.object [ ( "updated", encodeUpdated updated.edgeLookup.byId updated.updatedEdges ) ])
            )

        UpdateNodePositions dragging ->
            emit
                (List.map (\item -> Position item.id (Just item.position) (Just dragging)) model.driver.items)
                []
                model

        AddSelectedNodes ids ->
            emit
                (Changeset.getSelectionChanges model.store.nodeLookup.inOrder (Set.fromList ids))
                (Changeset.getSelectionChanges model.store.edgeLookup.inOrder Set.empty)
                model

        AddSelectedEdges ids ->
            emit
                (Changeset.getSelectionChanges model.store.nodeLookup.inOrder Set.empty)
                (Changeset.getSelectionChanges model.store.edgeLookup.inOrder (Set.fromList ids))
                model

        NodeIds viewport ->
            ( model, reply (Encode.list Encode.string (nodeIds viewport model.store)) )

        EdgeIds viewport ->
            ( model, reply (Encode.list Encode.string (edgeIds viewport model.store)) )

        NodeDimensions id ->
            ( model, reply (nodeDimensions id model.store) )

        EdgeGeometry id ->
            ( model, reply (edgeGeometry id model.store) )

        BezierPath position ->
            ( model, reply (Encode.string (Geometry.getBezierPath position 0.25).path) )

        Pick count ->
            let
                driver =
                    advance model.driver
            in
            ( { model | driver = driver }, reply (Encode.int (Random.int (toFloat count) driver.random)) )

        DragSelected nodeTotal ->
            dragSelected nodeTotal model

        DragNode id ->
            ( withItems
                (case Dict.get id model.store.nodeLookup.byId of
                    Just node ->
                        [ { id = id, position = node.position } ]

                    Nothing ->
                        []
                )
                model
            , reply Encode.null
            )

        MoveItems ->
            ( { model | driver = moveItems model.driver }, reply Encode.null )

        Pan ->
            let
                first =
                    Random.advance model.driver.random

                second =
                    Random.advance first

                { x, y, zoom } =
                    model.store.viewport.transform
            in
            setTransform second
                { x = x - toFloat (Random.int 60 first) + 20
                , y = y - toFloat (Random.int 40 second) + 12
                , zoom = zoom
                }
                model

        Zoom ->
            let
                first =
                    Random.advance model.driver.random

                second =
                    Random.advance first

                third =
                    Random.advance second

                zoom =
                    case Random.int 4 first of
                        0 ->
                            0.5

                        1 ->
                            0.75

                        2 ->
                            1

                        _ ->
                            1.25

                span =
                    toFloat (model.driver.columns * 130) * zoom
            in
            setTransform third
                { x = -(toFloat (Random.int span second)), y = -(toFloat (Random.int span third)), zoom = zoom }
                model

        Rename ->
            rename model

        AddFive ->
            addFive model

        RemoveOne ->
            removeOne model

        Row input ->
            let
                driver =
                    model.driver

                hash =
                    driver.hash |> Random.hashString input.nodeTransform |> Random.hashString input.edgePath
            in
            ( { model | driver = { driver | hash = hash } }, reply (encodeRow input hash model.store) )

        Invalid ->
            ( model, Cmd.none )


{-| A new object for each new array: what stands for the array's identity in React's state.
-}
token : Int -> Encode.Value
token changes =
    Encode.object [ ( "changes", Encode.int changes ) ]


encodeUpdated : Dict String { a | value : Encode.Value } -> List String -> Encode.Value
encodeUpdated byId ids =
    Encode.list
        (\id ->
            Encode.object
                [ ( "id", Encode.string id )
                , ( "value"
                  , case Dict.get id byId of
                        Just element ->
                            element.value

                        Nothing ->
                            Encode.null
                  )
                ]
        )
        ids



-- STORE


{-| The changes for the application's two callbacks; an empty batch is not sent.
-}
emit : List (Change Node) -> List (Change Edge) -> Model -> ( Model, Cmd Msg )
emit nodeChanges edgeChanges model =
    let
        app =
            model.app
    in
    ( { model
        | app =
            { app
                | pendingNodes = Changeset.fromList nodeChanges
                , pendingEdges = Changes (Changeset.fromList edgeChanges)
            }
      }
    , reply
        (Encode.object
            [ ( "nodes", Encode.bool (not (List.isEmpty nodeChanges)) )
            , ( "edges", Encode.bool (not (List.isEmpty edgeChanges)) )
            ]
        )
    )


nodeIds : Maybe Viewport -> Store -> List String
nodeIds viewport store =
    case viewport of
        Just pane ->
            List.map .id (Geometry.getNodesInside pane store.nodeLookup.inOrder)

        Nothing ->
            List.map .id store.nodeLookup.inOrder


edgeIds : Maybe Viewport -> Store -> List String
edgeIds viewport store =
    case viewport of
        Just pane ->
            visibleEdgeIds pane store.nodeLookup.byId store.edges []

        Nothing ->
            List.map .id store.edges


visibleEdgeIds : Viewport -> Dict String InternalNode -> List Edge -> List String -> List String
visibleEdgeIds pane nodes edges ids =
    case edges of
        [] ->
            List.reverse ids

        edge :: rest ->
            visibleEdgeIds pane
                nodes
                rest
                (case Dict.get edge.source nodes of
                    Just source ->
                        case Dict.get edge.target nodes of
                            Just target ->
                                if Geometry.isEdgeVisible source target pane then
                                    edge.id :: ids

                                else
                                    ids

                            Nothing ->
                                ids

                    Nothing ->
                        ids
                )


nodeDimensions : String -> Store -> Encode.Value
nodeDimensions id store =
    case Dict.get id store.nodeLookup.byId of
        Nothing ->
            Encode.null

        Just node ->
            let
                dimensions =
                    Geometry.getNodeDimensions node.measured node
            in
            Encode.object
                [ ( "width", Encode.float dimensions.width )
                , ( "height", Encode.float dimensions.height )
                , ( "hasDimensions", Encode.bool (Geometry.nodeHasDimensions node.measured node) )
                ]


edgeGeometry : String -> Store -> Encode.Value
edgeGeometry id store =
    case Dict.get id store.edgeLookup.byId of
        Nothing ->
            Encode.null

        Just edge ->
            case ( Dict.get edge.source store.nodeLookup.byId, Dict.get edge.target store.nodeLookup.byId ) of
                ( Just source, Just target ) ->
                    let
                        zIndex =
                            Geometry.getElevatedEdgeZIndex edge source target True Basic
                    in
                    case Geometry.getEdgePosition source target Nothing Nothing Strict of
                        Just position ->
                            Encode.object
                                [ ( "sourceX", Encode.float position.sourceX )
                                , ( "sourceY", Encode.float position.sourceY )
                                , ( "targetX", Encode.float position.targetX )
                                , ( "targetY", Encode.float position.targetY )
                                , ( "sourcePosition", Encode.string (positionName position.sourcePosition) )
                                , ( "targetPosition", Encode.string (positionName position.targetPosition) )
                                , ( "zIndex", Encode.float zIndex )
                                ]

                        Nothing ->
                            Encode.null

                _ ->
                    Encode.null


encodeViewport : Viewport -> Encode.Value
encodeViewport { transform, width, height } =
    Encode.object
        [ ( "transform", Encode.list Encode.float [ transform.x, transform.y, transform.zoom ] )
        , ( "width", Encode.float width )
        , ( "height", Encode.float height )
        ]


setTransform : Int -> Transform -> Model -> ( Model, Cmd Msg )
setTransform random transform model =
    let
        driver =
            model.driver

        store =
            model.store

        viewport =
            { transform = transform, width = store.viewport.width, height = store.viewport.height }
    in
    ( { model | driver = { driver | random = random }, store = { store | viewport = viewport } }
    , reply (encodeViewport viewport)
    )



-- DRIVER


advance : Driver -> Driver
advance driver =
    { driver | random = Random.advance driver.random }


type alias Made a =
    { made : a, content : Int }


makeNode : Int -> Int -> Int -> Made Node
makeNode columns i content =
    let
        first =
            Random.advance content

        second =
            Random.advance first

        third =
            Random.advance second

        fourth =
            Random.advance third

        width =
            toFloat (100 + Random.int 80 first)

        height =
            toFloat (36 + Random.int 20 second)

        handle handleType position y =
            { id = Nothing
            , handleType = handleType
            , position = position
            , x = width / 2 - 3
            , y = y
            , width = Just 6
            , height = Just 6
            }
    in
    { made =
        { id = "n" ++ String.fromInt i
        , revision = 0
        , position =
            { x = toFloat (remainderBy columns i * 220 + Random.int 40 third)
            , y = toFloat ((i // columns) * 130 + Random.int 40 fourth)
            }
        , label = "Node " ++ String.fromInt i
        , width = Just width
        , height = Just height
        , handles = Just [ handle Target Top -3, handle Source Bottom (height - 3) ]
        , selected = Nothing
        , dragging = Nothing
        , draggable = Nothing
        , selectable = Nothing
        , connectable = Nothing
        , focusable = Nothing
        , hidden = Nothing
        , zIndex = Nothing
        , initialWidth = Nothing
        , initialHeight = Nothing
        , origin = Nothing
        , extent = Nothing
        , parentId = Nothing
        , measured = Nothing
        }
    , content = fourth
    }


makeEdge : Int -> String -> String -> Edge
makeEdge i source target =
    let
        edge =
            { id = "e" ++ String.fromInt i
            , revision = 0
            , source = source
            , target = target
            , sourceHandle = Nothing
            , targetHandle = Nothing
            , selected = Nothing
            , selectable = Nothing
            , focusable = Nothing
            , zIndex = Nothing
            , interactionWidth = Nothing
            , value = Encode.null
            }
    in
    { edge | value = encodeEdge edge }


start : Input -> Model
start input =
    let
        columns =
            ceiling (sqrt (toFloat input.nodes))

        nodes =
            makeNodes columns input.nodes 0 (input.seed + input.salt) []

        edges =
            makeEdges input columns 1 0 input.seed []
    in
    { driver =
        { random = edges.content
        , content = nodes.content
        , columns = columns
        , nodeCount = input.nodes
        , edgeCount = List.length edges.made
        , hash = 0
        , items = []
        }
    , app =
        { nodes = nodes.made
        , edges = edges.made
        , changes = 0
        , pendingNodes = Changeset.empty
        , pendingEdges = Concat []
        }
    , store =
        { viewport = { transform = { x = 0, y = 0, zoom = 1 }, width = input.width, height = input.height }
        , nodes = []
        , nodeLookup = emptyLookup
        , nodesInitialized = False
        , edges = []
        , edgeLookup = emptyLookup
        , connectionLookup = Dict.empty
        }
    }


makeNodes : Int -> Int -> Int -> Int -> List Node -> Made (List Node)
makeNodes columns count i content nodes =
    if count - i <= 0 then
        { made = List.reverse nodes, content = content }

    else
        let
            node =
                makeNode columns i content
        in
        makeNodes columns count (i + 1) node.content (node.made :: nodes)


makeEdges : Input -> Int -> Int -> Int -> Int -> List Edge -> Made (List Edge)
makeEdges input columns i count random edges =
    if input.nodes - i <= 0 then
        { made = List.reverse edges, content = random }

    else
        let
            first =
                Random.advance random

            second =
                Random.advance first

            parent =
                i - 1 - Random.int (toFloat (columns + 1)) first

            tree =
                makeEdge count
                    (nodeId
                        (if parent < 0 then
                            0

                         else
                            parent
                        )
                    )
                    (nodeId i)
        in
        if Random.int 100 second - input.extraEdges < 0 then
            let
                third =
                    Random.advance second

                extra =
                    makeEdge (count + 1) (nodeId (Random.int (toFloat i) third)) (nodeId i)
            in
            makeEdges input columns (i + 1) (count + 2) third (extra :: tree :: edges)

        else
            makeEdges input columns (i + 1) (count + 1) second (tree :: edges)


nodeId : Int -> String
nodeId i =
    "n" ++ String.fromInt i


{-| The id of a random node of a list that has `count` elements.
-}
pickId : List Node -> Int -> Int -> String
pickId nodes count random =
    case List.drop (Random.int (toFloat count) random) nodes of
        node :: _ ->
            node.id

        [] ->
            ""


withItems : List DragItem -> Model -> Model
withItems items model =
    let
        driver =
            model.driver
    in
    { model | driver = { driver | items = items } }


{-| The selected nodes follow the pointer. Without any, the answer is the index of a visible node.
-}
dragSelected : Int -> Model -> ( Model, Cmd Msg )
dragSelected nodeTotal model =
    let
        selected =
            model.store.nodeLookup.inOrder
                |> List.filter (\node -> Maybe.withDefault False node.selected)
                |> List.map (\node -> { id = node.id, position = node.position })

        dragging =
            withItems selected model
    in
    if List.isEmpty selected && nodeTotal > 0 then
        let
            driver =
                advance dragging.driver
        in
        ( { dragging | driver = driver }, reply (Encode.int (Random.int (toFloat nodeTotal) driver.random)) )

    else
        ( dragging, reply Encode.null )


moveItems : Driver -> Driver
moveItems driver =
    let
        first =
            Random.advance driver.random

        second =
            Random.advance first

        dx =
            toFloat (Random.int 21 first - 8)

        dy =
            toFloat (Random.int 17 second - 6)
    in
    { driver
        | random = second
        , items =
            List.map (\item -> { id = item.id, position = { x = item.position.x + dx, y = item.position.y + dy } }) driver.items
    }


rename : Model -> ( Model, Cmd Msg )
rename model =
    let
        count =
            List.length model.app.nodes
    in
    if count > 0 then
        renameHelp 5 count [] model

    else
        renameHelp 0 count [] model


renameHelp : Int -> Int -> List (Change Node) -> Model -> ( Model, Cmd Msg )
renameHelp left count changes model =
    if left <= 0 then
        ( pendNodes (List.reverse changes) model, reply Encode.null )

    else
        let
            driver =
                model.driver

            random =
                Random.advance driver.random

            content =
                Random.advance driver.content

            id =
                pickId model.app.nodes count random

            label =
                "Renamed " ++ id ++ " " ++ String.fromInt (Random.int 1000 content)
        in
        renameHelp (left - 1)
            count
            (Label id (Just label) :: changes)
            { model | driver = { driver | random = random, content = content } }


pendNodes : List (Change Node) -> Model -> Model
pendNodes changes model =
    let
        app =
            model.app
    in
    { model | app = { app | pendingNodes = Changeset.fromList changes } }


pendEdges : EdgeUpdate -> Model -> Model
pendEdges edges model =
    let
        app =
            model.app
    in
    { model | app = { app | pendingEdges = edges } }


addFive : Model -> ( Model, Cmd Msg )
addFive model =
    addHelp 5 (List.length model.app.nodes) [] [] model


addHelp : Int -> Int -> List (Change Node) -> List Edge -> Model -> ( Model, Cmd Msg )
addHelp left count added edges model =
    if left <= 0 then
        ( model |> pendNodes (List.reverse added) |> pendEdges (Concat (List.reverse edges)), reply Encode.null )

    else
        let
            driver =
                model.driver

            node =
                makeNode driver.columns driver.nodeCount driver.content

            random =
                if count > 0 then
                    Random.advance driver.random

                else
                    driver.random

            source =
                if count > 0 then
                    pickId model.app.nodes count random

                else
                    node.made.id
        in
        addHelp (left - 1)
            count
            (Add node.made.id node.made :: added)
            (makeEdge driver.edgeCount source node.made.id :: edges)
            { model
                | driver =
                    { driver
                        | random = random
                        , content = node.content
                        , nodeCount = driver.nodeCount + 1
                        , edgeCount = driver.edgeCount + 1
                    }
            }


removeOne : Model -> ( Model, Cmd Msg )
removeOne model =
    let
        count =
            List.length model.app.nodes
    in
    if count > 1 then
        let
            driver =
                advance model.driver

            id =
                pickId model.app.nodes count driver.random
        in
        ( { model | driver = driver } |> pendNodes [ Remove id ] |> pendEdges (Without id), reply (Encode.bool True) )

    else
        ( model, reply (Encode.bool False) )


type alias RowInput =
    { op : String
    , nodeTotal : Int
    , edgeTotal : Int
    , transform : String
    , nodeTransform : String
    , edgePath : String
    }


encodeRow : RowInput -> Int -> Store -> Encode.Value
encodeRow input hash store =
    Encode.list identity
        [ Encode.string input.op
        , Encode.int (List.length store.nodes)
        , Encode.int (Dict.size store.nodeLookup.byId)
        , Encode.int (List.length store.edges)
        , Encode.int (Dict.size store.connectionLookup)
        , Encode.int input.nodeTotal
        , Encode.int input.edgeTotal
        , Encode.string input.transform
        , Encode.int hash
        ]



-- REQUESTS


message : Decoder Msg
message =
    Decode.andThen decoderOf (Decode.field "type" Decode.string)


decoderOf : String -> Decoder Msg
decoderOf kind =
    case kind of
        "start" ->
            startDecoder

        "applyNodeChanges" ->
            Decode.succeed ApplyNodeChanges

        "updateEdges" ->
            Decode.succeed UpdateEdges

        "setNodes" ->
            Decode.succeed SetNodes

        "setEdges" ->
            Decode.succeed SetEdges

        "updateNodePositions" ->
            Decode.map UpdateNodePositions (Decode.field "dragging" Decode.bool)

        "addSelectedNodes" ->
            Decode.map AddSelectedNodes idsDecoder

        "addSelectedEdges" ->
            Decode.map AddSelectedEdges idsDecoder

        "nodeIds" ->
            Decode.map NodeIds viewportDecoder

        "edgeIds" ->
            Decode.map EdgeIds viewportDecoder

        "nodeDimensions" ->
            Decode.map NodeDimensions (Decode.field "id" Decode.string)

        "edgeGeometry" ->
            Decode.map EdgeGeometry (Decode.field "id" Decode.string)

        "bezierPath" ->
            pathDecoder

        "pick" ->
            Decode.map Pick (Decode.field "count" Decode.int)

        "dragSelected" ->
            Decode.map DragSelected (Decode.field "count" Decode.int)

        "dragNode" ->
            Decode.map DragNode (Decode.field "id" Decode.string)

        "moveItems" ->
            Decode.succeed MoveItems

        "pan" ->
            Decode.succeed Pan

        "zoom" ->
            Decode.succeed Zoom

        "label" ->
            Decode.succeed Rename

        "add" ->
            Decode.succeed AddFive

        "remove" ->
            Decode.succeed RemoveOne

        "row" ->
            rowDecoder

        _ ->
            Decode.fail kind


startDecoder : Decoder Msg
startDecoder =
    Decode.map Start
        (Decode.map6 Input
            (Decode.field "seed" Decode.int)
            (Decode.field "salt" Decode.int)
            (Decode.field "nodes" Decode.int)
            (Decode.field "extraEdges" Decode.int)
            (Decode.field "width" Decode.float)
            (Decode.field "height" Decode.float)
        )


idsDecoder : Decoder (List String)
idsDecoder =
    Decode.field "ids" (Decode.list Decode.string)


viewportDecoder : Decoder (Maybe Viewport)
viewportDecoder =
    Decode.field "viewport"
        (Decode.nullable
            (Decode.map3 Viewport
                (Decode.field "transform"
                    (Decode.map3 Transform
                        (Decode.index 0 Decode.float)
                        (Decode.index 1 Decode.float)
                        (Decode.index 2 Decode.float)
                    )
                )
                (Decode.field "width" Decode.float)
                (Decode.field "height" Decode.float)
            )
        )


pathDecoder : Decoder Msg
pathDecoder =
    Decode.map BezierPath
        (Decode.map6 EdgePosition
            (Decode.field "sourceX" Decode.float)
            (Decode.field "sourceY" Decode.float)
            (Decode.field "targetX" Decode.float)
            (Decode.field "targetY" Decode.float)
            (Decode.field "sourcePosition" positionDecoder)
            (Decode.field "targetPosition" positionDecoder)
        )


positionDecoder : Decoder Position
positionDecoder =
    Decode.map
        (\name ->
            case name of
                "top" ->
                    Top

                "right" ->
                    Right

                "bottom" ->
                    Bottom

                _ ->
                    Left
        )
        Decode.string


rowDecoder : Decoder Msg
rowDecoder =
    Decode.map Row
        (Decode.map6 RowInput
            (Decode.field "op" Decode.string)
            (Decode.field "nodeTotal" Decode.int)
            (Decode.field "edgeTotal" Decode.int)
            (Decode.field "transform" Decode.string)
            (Decode.field "nodeTransform" Decode.string)
            (Decode.field "edgePath" Decode.string)
        )
