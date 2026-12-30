module Mark exposing (addToSet, check, create, encode, hasType, removeFromSet, sort)

{-| Marks, and the sets of them that nodes have. A set is an array in the order of the schema.
-}

import Array exposing (Array)
import Arrays
import Attributes
import Error exposing (Error)
import Json.Encode as Encode
import Model exposing (Mark, MarkType)
import Named
import Value exposing (Attrs)


{-| Without attributes, a mark gets the defaults.
-}
create : Maybe Attrs -> MarkType -> Result Error Mark
create attrs type_ =
    case ( attrs, type_.defaultAttrs ) of
        ( Nothing, Just defaults ) ->
            Ok { type_ = type_, attrs = defaults }

        _ ->
            Attributes.compute type_.name type_.attributes attrs
                |> Result.map (\computed -> { type_ = type_, attrs = computed })


excludes : Mark -> Mark -> Bool
excludes other mark =
    Arrays.member other.type_.rank mark.type_.excluded


{-| Adds a mark to a set in its place, without the marks that it excludes. The set stays as it is when
it has the mark already, or one that excludes it.
-}
addToSet : Array Mark -> Mark -> Array Mark
addToSet set mark =
    let
        add index placed result =
            case Array.get index set of
                Just other ->
                    if other == mark then
                        set

                    else if excludes other mark then
                        add (index + 1) placed result

                    else if excludes mark other then
                        set

                    else if not placed && other.type_.rank > mark.type_.rank then
                        add (index + 1) True (Array.push other (Array.push mark result))

                    else
                        add (index + 1) placed (Array.push other result)

                Nothing ->
                    if placed then
                        result

                    else
                        Array.push mark result
    in
    add 0 False Array.empty


removeFromSet : Array Mark -> Mark -> Array Mark
removeFromSet set mark =
    case Arrays.findIndex ((==) mark) set of
        Just index ->
            Array.append (Array.slice 0 index set) (Array.slice (index + 1) (Array.length set) set)

        Nothing ->
            set


hasType : MarkType -> Array Mark -> Bool
hasType type_ set =
    Arrays.any (\mark -> mark.type_.rank == type_.rank) set


sort : Array Mark -> Array Mark
sort marks =
    Array.fromList (List.sortBy (\mark -> mark.type_.rank) (Array.toList marks))


check : Mark -> Result Error ()
check mark =
    Attributes.check "mark" mark.type_.name mark.type_.attributes mark.attrs


encode : Mark -> Encode.Value
encode mark =
    Encode.object
        (( "type", Encode.string mark.type_.name )
            :: (if Named.isEmpty mark.attrs then
                    []

                else
                    [ ( "attrs", Value.encodeAttrs mark.attrs ) ]
               )
        )
