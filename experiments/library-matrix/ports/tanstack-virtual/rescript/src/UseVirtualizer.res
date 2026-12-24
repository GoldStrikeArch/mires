// `useVirtualizer` of @tanstack/react-virtual. Direct DOM updates are off, as by default.
type direct = {mutable enabled: bool}

exception DirectDomUpdates

let applyDirectStyles = (direct: React.ref<direct>) =>
  if direct.current.enabled {
    throw(DirectDomUpdates)
  }

let useVirtualizer = (
  ~useFlushSync=true,
  ~directDomUpdates=false,
  config: Virtualizer.config,
) => {
  let (_, dispatch) = React.useReducer((renders, ()) => renders + 1, 0)
  let rerender = React.useRef(dispatch).current
  let direct = React.useRef({enabled: directDomUpdates})
  direct.current.enabled = directDomUpdates
  let measuringFromRef = React.useRef(false)
  let resolved = {
    ...config,
    onChange: Some(
      (instance, sync) => {
        applyDirectStyles(direct)
        if useFlushSync && sync && !measuringFromRef.current {
          Page.flushSync(rerender)
        } else {
          rerender()
        }
        switch config.onChange {
        | Some(onChange) => onChange(instance, sync)
        | None => ()
        }
      },
    ),
  }
  let (instance, _) = React.useState(() => Virtualizer.make(resolved))
  instance->Virtualizer.setOptions(resolved)
  React.useLayoutEffect0(() => Some(() => instance->Virtualizer.didMount()))
  React.useLayoutEffectOnEveryRender(() => {
    applyDirectStyles(direct)
    instance->Virtualizer.willUpdate
    None
  })
  React.useLayoutEffectOnEveryRender(() => {
    applyDirectStyles(direct)
    None
  })
  instance
}
