module Types exposing
    ( BranchProps, Definition, Element, FormState, Fuse(..), Msg(..), Press, Props(..), Render, RowProps, Self, Theme(..)
    , ToolbarProps, Value(..)
    )

{-| The components of the app with their props, the types of their state, and their messages.
-}

import Array exposing (Array)
import Store exposing (Action, Env, Row, Table)
import UseHooks
import VNode exposing (Handler, HookId)
import World


type Props
    = App { size : Int, depth : Int, breadth : Int, hint : String }
    | Button { id : String, press : Press }
    | Toolbar ToolbarProps
    | Row RowProps
    | Stats { count : Int, selected : Int }
    | Ghost
    | Groups
    | Branch BranchProps
    | Form { hint : String }
    | Boundary
    | Fused Fuse


type alias ToolbarProps =
    { size : Int, dispatch : HookId, toggleTheme : Press }


type alias RowProps =
    { item : Row, selected : Bool, dispatch : HookId }


type alias BranchProps =
    { path : String, depth : Int, breadth : Int }


type alias FormState =
    { text : String, checked : Bool, edits : Int }


type Theme
    = Light
    | Dark


type Fuse
    = RenderFuse
    | LayoutFuse
    | EffectFuse


type Value
    = ThemeValue Theme
    | TableValue Table
    | OrderValue (Array Int)
    | OpenValue Bool
    | CountValue Int
    | LabelValue String
    | HeatValue Int
    | FormValue FormState
    | ErrorValue (Maybe String)


type Msg
    = ToggleTheme
    | Act Action
    | Mix
    | ToggleOpen
    | Add Int
    | Heat
    | Typed
    | Edited
    | ToggleChecked
    | Retry


type alias Press =
    Handler Msg


type alias Element =
    VNode.Child Props Value Msg


type alias Self =
    World.Self Props Value Msg


type alias Definition =
    World.Class Props Value Msg Env


type alias Render a =
    UseHooks.Render Props Value Msg Env a
