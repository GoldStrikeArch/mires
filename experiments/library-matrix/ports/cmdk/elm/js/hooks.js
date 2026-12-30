import { createContext, useContext, useLayoutEffect, useRef, useSyncExternalStore } from 'react'

export const MenuContext = createContext(undefined)
export const StoreContext = createContext(undefined)
export const GroupContext = createContext(undefined)

export const useMenu = () => useContext(MenuContext)
export const useStore = () => useContext(StoreContext)

export const useAsRef = (data) => {
  const ref = useRef(data)
  useLayoutEffect(() => {
    ref.current = data
  })
  return ref
}

export const useLazyRef = (create) => {
  const ref = useRef()
  if (ref.current === undefined) ref.current = create()
  return ref
}

export const useCommandState = (selector) => {
  const store = useStore()
  const read = () => selector(store.snapshot())
  return useSyncExternalStore(store.subscribe, read, read)
}
