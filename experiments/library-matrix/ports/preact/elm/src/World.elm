module World exposing
    ( Callback(..), Commit, Context, Class(..), Dep(..), Dom, Effect, Event, Hook(..), Instance, Listener, Methods
    , Namespace(..), Node, Op(..), Self, World
    , detached, domSibling, emit, firstChildDom, firstDom, init, methods, namespaceOf, noContext, updateScheduler, updateComponent, updateDom, updateNode
    )

{-| Everything that Preact keeps in vnodes, component instances, DOM nodes and module variables.

`c`, `v` and `msg` are as in VNode.elm; `env` is the state of the app outside its components.

-}

import Arena exposing (Arena)
import Array exposing (Array)
import Dict exposing (Dict)
import Job exposing (Job)
import Queue exposing (Queue)
import Set exposing (Set)
import VNode exposing (Child, Component, Handler, HookId, Primitive, Ref, Script, VNode)


type alias World c v msg env =
    { define : c -> Class c v msg env
    , env : env
    , journal : List String
    , canMove : Bool
    , nodes : Arena (Node c v msg)
    , components : Arena (Instance c v msg env)
    , doms : Arena (Dom msg)
    , refs : Dict HookId Int
    , ops : List Op
    , lastOriginal : Int
    , current : HookId
    , commit : Commit
    , scheduler : Scheduler
    , eventClock : Int
    }


{-| Components by number that wait for a render or for their effects. An unmounted one leaves its
passive cleanups with the component that gets their errors.
-}
type alias Scheduler =
    { renderQueue : Queue Int
    , renderCount : Int
    , isRenderScheduled : Bool
    , afterPaintEffects : Queue Int
    , unmountCleanups : Queue { cleanup : Script, survivor : Maybe Int }
    , areEffectsScheduled : Bool
    }


{-| A vnode in the tree. `original` is 0 after a failed diff; `props` stays the same as long as the
props do. `index` is the position among the siblings.
-}
type alias Node c v msg =
    { vnode : VNode c v msg
    , original : Int
    , props : Int
    , children : Maybe (Array (Maybe Int))
    , parent : Maybe Int
    , depth : Int
    , index : Int
    , dom : Maybe Int
    , component : Maybe Int
    }


{-| The components of one context, by the number of the context.
-}
type alias Context =
    Dict Int Int


noContext : Context
noContext =
    Dict.empty


type alias Instance c v msg env =
    { component : Component c v
    , children : Child c v msg
    , props : Int
    , state : Maybe v
    , nextState : Maybe v
    , context : Context
    , globalContext : Context
    , node : Int
    , parentDom : Maybe Int
    , isProcessingException : Bool
    , hasPendingError : Bool
    , isForced : Bool
    , isDirty : Bool
    , renderCallbacks : List (Callback c v)
    , stateCallbacks : List Script
    , hooks : Array (Hook c v msg env)
    , pendingEffects : List Int
    , providers : List Int
    , subscribers : Set Int
    }


{-| Runs after the commit: the layout effect of a hook, a script, or componentDidUpdate with the old
props and state.
-}
type Callback c v
    = LayoutEffect Int
    | Call Script
    | DidUpdate c (Maybe v)


{-| What a component sees of itself in a render.
-}
type alias Self c v msg =
    { id : Int, state : Maybe v, children : Child c v msg }


type alias Event =
    { value : String }


{-| A component with its current props. `name` is the identity of its type. The lifecycle methods are
absent where the component does not define them.
-}
type Class c v msg env
    = Class (Methods c v msg env)


type alias Methods c v msg env =
    { name : String
    , render : Self c v msg -> Job (World c v msg env) (Child c v msg)
    , initialState : Maybe v
    , update : Event -> msg -> v -> v
    , shouldUpdate : Maybe (c -> Bool)
    , didMount : Maybe Script
    , didUpdate : Maybe (c -> Maybe v -> Maybe v -> Script)
    , willUnmount : Maybe Script
    , stateFromError : Maybe (String -> v)
    , didCatch : Maybe (String -> Script)
    }


{-| A component without state and lifecycle methods.
-}
methods : String -> (Self c v msg -> Job (World c v msg env) (Child c v msg)) -> Methods c v msg env
methods name render =
    { name = name
    , render = render
    , initialState = Nothing
    , update = \_ _ state -> state
    , shouldUpdate = Nothing
    , didMount = Nothing
    , didUpdate = Nothing
    , willUnmount = Nothing
    , stateFromError = Nothing
    , didCatch = Nothing
    }


type Dep
    = IntDep Int
    | StringDep String
    | BoolDep Bool


type alias Effect =
    { run : Script, cleanup : Maybe Script }


type Hook c v msg env
    = ReducerHook
        { value : v
        , next : Maybe v
        , reduce : msg -> v -> env -> ( v, env )
        , isSame : v -> v -> Bool
        }
    | EffectHook
        { isPassive : Bool
        , effect : Effect
        , cleanup : Maybe Script
        , deps : Maybe (List Dep)
        , pendingDeps : Maybe (List Dep)
        }
    | MemoHook (List Dep) v
    | ChildHook (List Dep) (Child c v msg)
    | HandlerHook (List Dep) (Handler msg)
    | RefHook
    | ContextHook Bool


{-| What is left to do once the whole tree is in place, newest first.
-}
type alias Commit =
    { components : List Int
    , refs : List { ref : Ref, dom : Maybe Int, node : Int }
    }


type Namespace
    = Html
    | Svg


type alias Listener msg =
    { name : String, handler : Maybe (Handler msg), attached : Int }


{-| A DOM node that the renderer made, and its place. The renderer cannot ask the DOM itself, so it
keeps the links that it needs. `attachment` is what a callback ref left on the element.
-}
type alias Dom msg =
    { namespace : Namespace
    , parent : Maybe Int
    , previous : Maybe Int
    , next : Maybe Int
    , firstChild : Maybe Int
    , lastChild : Maybe Int
    , listeners : List (Listener msg)
    , attachment : Maybe { cleanup : Maybe Script }
    }


{-| An operation for the host, on DOM nodes by their numbers. The last value of `Assign` is the
attribute to set, or to remove, when the element has no such property.
-}
type Op
    = CreateText Int Int String
    | CreateElement Int Int Namespace String
    | InsertBefore Int Int (Maybe Int)
    | MoveBefore Int Int (Maybe Int)
    | Remove Int
    | SetData Int String
    | Assign Int String Primitive (Maybe Primitive)
    | SetAttribute Int String Primitive
    | RemoveAttribute Int String
    | SetCssText Int String
    | SetCustomStyle Int String String
    | AssignStyle Int String String
    | SyncValue Int String
    | SyncChecked Int Bool
    | AddListener Int String String Bool
    | RemoveListener Int String String Bool
    | Title Int String
    | StampEvent Int


{-| A world whose only DOM node, 0, is the container.
-}
init : (c -> Class c v msg env) -> env -> Bool -> World c v msg env
init define env canMove =
    { define = define
    , env = env
    , journal = []
    , canMove = canMove
    , nodes = Arena.empty
    , components = Arena.empty
    , doms = Arena.add (detached Html) Arena.empty |> Tuple.second
    , refs = Dict.empty
    , ops = []
    , lastOriginal = 0
    , current = ( -1, 0 )
    , commit = Commit [] []
    , scheduler = Scheduler Queue.empty 0 False Queue.empty Queue.empty False
    , eventClock = 0
    }


detached : Namespace -> Dom msg
detached namespace =
    { namespace = namespace
    , parent = Nothing
    , previous = Nothing
    , next = Nothing
    , firstChild = Nothing
    , lastChild = Nothing
    , listeners = []
    , attachment = Nothing
    }


emit : Op -> World c v msg env -> World c v msg env
emit op world =
    { world | ops = op :: world.ops }


updateScheduler : (Scheduler -> Scheduler) -> World c v msg env -> World c v msg env
updateScheduler change world =
    { world | scheduler = change world.scheduler }


updateNode : Int -> (Node c v msg -> Node c v msg) -> World c v msg env -> World c v msg env
updateNode id change world =
    { world | nodes = Arena.update id change world.nodes }


updateComponent : Int -> (Instance c v msg env -> Instance c v msg env) -> World c v msg env -> World c v msg env
updateComponent id change world =
    { world | components = Arena.update id change world.components }


updateDom : Int -> (Dom msg -> Dom msg) -> World c v msg env -> World c v msg env
updateDom id change world =
    { world | doms = Arena.update id change world.doms }


namespaceOf : Int -> World c v msg env -> Namespace
namespaceOf dom world =
    Arena.get dom world.doms |> Maybe.map .namespace |> Maybe.withDefault Html


{-| getDomSibling: the first DOM node of the children from `start` on, or of what follows the
component.
-}
firstDom : Int -> Node c v msg -> Arena (Node c v msg) -> Maybe Int
firstDom start node nodes =
    case firstDomOf start (Maybe.withDefault Array.empty node.children) nodes of
        Just dom ->
            Just dom

        Nothing ->
            if VNode.isDom node.vnode then
                Nothing

            else
                domSibling node nodes


firstChildDom : Node c v msg -> Arena (Node c v msg) -> Maybe Int
firstChildDom node =
    firstDomOf 0 (Maybe.withDefault Array.empty node.children)


firstDomOf : Int -> Array (Maybe Int) -> Arena (Node c v msg) -> Maybe Int
firstDomOf index children nodes =
    case Array.get index children of
        Nothing ->
            Nothing

        Just child ->
            case child |> Maybe.andThen (\id -> Arena.get id nodes) |> Maybe.andThen .dom of
                Nothing ->
                    firstDomOf (index + 1) children nodes

                dom ->
                    dom


domSibling : Node c v msg -> Arena (Node c v msg) -> Maybe Int
domSibling node nodes =
    node.parent
        |> Maybe.andThen (\id -> Arena.get id nodes)
        |> Maybe.andThen (\parent -> firstDom (node.index + 1) parent nodes)
