// create-context.js
open Vnode

type props<'a> = {value: 'a, content: array<child>}
type t<'a> = {id: string, default: 'a, props: Witness.t<props<'a>>, componentType: componentType}

let nextId = ref(0)

let valueOf = (context, provider: component) => context.props.project(provider.props).value

// The provider's instance hands itself to the subtree and forces its subscribers when `value`
// changes.
let install = (props: Witness.t<props<'a>>, id, component) => {
  let subscribers = Set.make()
  component.childContext = Some(Dict.fromArray([(id, component)]))
  component.shouldUpdate = Some(
    (this, nextProps, _) => {
      if props.project(this.props).value !== props.project(nextProps).value {
        subscribers->Set.forEach(subscriber => {
          subscriber.bits = subscriber.bits ||| force
          Component.enqueueRender(subscriber)
        })
      }
      true
    },
  )
  component.subscribe = Some(
    subscriber => {
      subscribers->Set.add(subscriber)
      let old = subscriber.willUnmount
      subscriber.willUnmount = Some(
        this => {
          subscribers->Set.delete(subscriber)->ignore
          old->Option.forEach(old => old(this))
        },
      )
    },
  )
}

let make = default => {
  let id = `__cC${Int.toString(nextId.contents)}`
  nextId := nextId.contents + 1
  let props = Witness.make()
  let componentType = {
    ...Diff.fragmentType,
    initialState: _ => Component.noState.inject(),
    render: this => {
      if this.childContext === None {
        install(props, id, this)
      }
      List(props.project(this.props).content)
    },
  }
  {id, default, props, componentType}
}

let provider = (context, ~value, content) =>
  Node(
    createVnode(
      Component({component: context.componentType, props: context.props.inject({value, content})}),
    ),
  )
