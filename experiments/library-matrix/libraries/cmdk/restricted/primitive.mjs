// @radix-ui/react-primitive without `asChild` and forwarded refs, @radix-ui/react-id, @radix-ui/react-compose-refs
import { React, JsxRuntime } from '../../../node_modules/react-dom/matrix-entry.mjs'

const { jsx } = JsxRuntime

const createPrimitive = (node) => (props) => jsx(node, { ...props })
export const Primitive = { div: createPrimitive('div'), input: createPrimitive('input') }

export const useId = () => `radix-${React.useId()}`

export const composeRefs = (...refs) => (node) => {
  for (const ref of refs) ref.current = node
}
