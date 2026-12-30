module Job exposing (Job, andThen, attempt, fail, forEach, get, map, modify, next, succeed, when)

{-| Preact changes its state while it renders and throws errors. A job is such a step on an immutable
world: it returns the next world and a value or an error. An error keeps the changes made before it.
-}


type alias Job world a =
    world -> ( Result String a, world )


succeed : a -> Job world a
succeed value world =
    ( Ok value, world )


fail : String -> Job world a
fail error world =
    ( Err error, world )


get : (world -> a) -> Job world a
get read world =
    ( Ok (read world), world )


modify : (world -> world) -> Job world ()
modify change world =
    ( Ok (), change world )


map : (a -> b) -> Job world a -> Job world b
map transform job world =
    let
        ( result, after ) =
            job world
    in
    ( Result.map transform result, after )


andThen : (a -> Job world b) -> Job world a -> Job world b
andThen continue job world =
    case job world of
        ( Ok value, after ) ->
            continue value after

        ( Err error, after ) ->
            ( Err error, after )


{-| Runs the second job after the first one.
-}
next : Job world b -> Job world a -> Job world b
next second =
    andThen (\_ -> second)


{-| `try … catch`
-}
attempt : (String -> Job world a) -> Job world a -> Job world a
attempt recover job world =
    case job world of
        ( Err error, after ) ->
            recover error after

        done ->
            done


when : Bool -> Job world () -> Job world ()
when condition job =
    if condition then
        job

    else
        succeed ()


forEach : (a -> Job world ()) -> List a -> Job world ()
forEach run items world =
    case items of
        [] ->
            ( Ok (), world )

        item :: rest ->
            case run item world of
                ( Ok (), after ) ->
                    forEach run rest after

                failed ->
                    failed
