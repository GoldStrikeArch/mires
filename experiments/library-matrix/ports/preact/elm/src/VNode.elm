module VNode exposing
    ( Attribute, Child(..), Component(..), Handler, HookId, Kind(..), Primitive(..), Ref(..), RefCallback, Script, Step(..)
    , Update(..), VNode, Value(..)
    , attr, component, componentWith, flag, fragment, h, isDom, keyed, maybeAttr, number, on, stamp, stampVNode, style, withRef
    )

{-| What components render: createElement and the types of internal.d.ts. Descriptions are immutable;
World.elm has the nodes that they become.

The app supplies the types of its components with their props (`c`), of its state (`v`) and of its
messages (`msg`).

-}


type Child c v msg
    = Hole
    | Text String
    | Many (List (Child c v msg))
    | Node (VNode c v msg)


{-| `original` tells whether two uses are of one vnode; it is 0 until the vnode is used or kept.
-}
type alias VNode c v msg =
    { kind : Kind c v msg
    , key : Maybe String
    , ref : Maybe Ref
    , original : Int
    }


type Kind c v msg
    = TextKind String
    | ElementKind String (List (Attribute msg)) (Child c v msg)
    | ComponentKind (Component c v) (Child c v msg)


type Component c v
    = Custom c
    | Fragment
    | Provider Int v


type alias Attribute msg =
    { name : String, value : Maybe (Value msg) }


type Value msg
    = PlainValue Primitive
    | StyleValue (List ( String, Maybe String ))
    | ListenerValue (Handler msg)


type Primitive
    = String String
    | Int Int
    | Bool Bool


{-| The hook of a component, by their numbers.
-}
type alias HookId =
    ( Int, Int )


{-| What a listener does, as data.
-}
type alias Handler msg =
    List (Update msg)


{-| `SetState` and `ForceUpdate` go to a class component and take the callback to run after it.
-}
type Update msg
    = Dispatch HookId msg
    | SetState Int msg Script
    | ForceUpdate Int Script


{-| What an effect, a lifecycle method or a ref does, as data. `Fail` throws.
-}
type alias Script =
    List Step


type Step
    = Log String
    | SetTitle HookId String
    | Fail String


{-| Preact compares callback refs by identity: a `CallbackRef` is a function made by the render, a
`ConstantRef` one that has a name.
-}
type Ref
    = ObjectRef HookId
    | CallbackRef RefCallback
    | ConstantRef String RefCallback


{-| `detach` is the call with null, for a callback that returned no cleanup.
-}
type alias RefCallback =
    { attach : Script, cleanup : Maybe Script, detach : Script }


isDom : VNode c v msg -> Bool
isDom vnode =
    case vnode.kind of
        ComponentKind _ _ ->
            False

        _ ->
            True


create : Kind c v msg -> Child c v msg
create kind =
    Node { kind = kind, key = Nothing, ref = Nothing, original = 0 }


h : String -> List (Attribute msg) -> List (Child c v msg) -> Child c v msg
h tag attributes children =
    create (ElementKind tag attributes (only children))


component : c -> Child c v msg
component props =
    create (ComponentKind (Custom props) Hole)


componentWith : c -> List (Child c v msg) -> Child c v msg
componentWith props children =
    create (ComponentKind (Custom props) (only children))


fragment : List (Child c v msg) -> Child c v msg
fragment children =
    create (ComponentKind Fragment (only children))


{-| A single child stands for itself, as in Preact's `props.children`.
-}
only : List (Child c v msg) -> Child c v msg
only children =
    case children of
        [] ->
            Hole

        [ child ] ->
            child

        _ ->
            Many children


keyed : String -> Child c v msg -> Child c v msg
keyed key child =
    case child of
        Node vnode ->
            Node { vnode | key = Just key }

        _ ->
            child


withRef : Ref -> Child c v msg -> Child c v msg
withRef ref child =
    case child of
        Node vnode ->
            Node { vnode | ref = Just ref }

        _ ->
            child


attr : String -> String -> Attribute msg
attr name value =
    Attribute name (Just (PlainValue (String value)))


maybeAttr : String -> Maybe String -> Attribute msg
maybeAttr name value =
    Attribute name (Maybe.map (String >> PlainValue) value)


number : String -> Int -> Attribute msg
number name value =
    Attribute name (Just (PlainValue (Int value)))


flag : String -> Bool -> Attribute msg
flag name value =
    Attribute name (Just (PlainValue (Bool value)))


style : List ( String, Maybe String ) -> Attribute msg
style properties =
    Attribute "style" (Just (StyleValue properties))


on : String -> Handler msg -> Attribute msg
on name handler =
    Attribute name (Just (ListenerValue handler))


{-| Numbers the vnodes of a child that outlives a render, so that a later use is known to be of the
same vnodes. Preact numbers every vnode when it is created.
-}
stamp : Child c v msg -> Int -> ( Child c v msg, Int )
stamp child last =
    case child of
        Many items ->
            stampAll items [] last

        Node vnode ->
            if vnode.original > 0 then
                ( child, last )

            else
                stampKind vnode.kind (last + 1)
                    |> Tuple.mapFirst (\kind -> Node { vnode | kind = kind, original = last + 1 })

        _ ->
            ( child, last )


{-| Numbers a vnode that comes into use, and the children that its component can return again when it
renders on its own.
-}
stampVNode : VNode c v msg -> Int -> ( VNode c v msg, Int )
stampVNode vnode last =
    if vnode.original > 0 then
        ( vnode, last )

    else
        case vnode.kind of
            ComponentKind (Custom _) _ ->
                stampKind vnode.kind (last + 1)
                    |> Tuple.mapFirst (\kind -> { vnode | kind = kind, original = last + 1 })

            _ ->
                ( { vnode | original = last + 1 }, last + 1 )


stampAll : List (Child c v msg) -> List (Child c v msg) -> Int -> ( Child c v msg, Int )
stampAll items stamped last =
    case items of
        [] ->
            ( Many (List.reverse stamped), last )

        item :: rest ->
            let
                ( child, next ) =
                    stamp item last
            in
            stampAll rest (child :: stamped) next


stampKind : Kind c v msg -> Int -> ( Kind c v msg, Int )
stampKind kind last =
    case kind of
        TextKind _ ->
            ( kind, last )

        ElementKind tag attributes children ->
            stamp children last |> Tuple.mapFirst (ElementKind tag attributes)

        ComponentKind type_ children ->
            stamp children last |> Tuple.mapFirst (ComponentKind type_)
