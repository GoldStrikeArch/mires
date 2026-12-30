import { useId as useReactId } from 'react'
import { jsx } from 'react/jsx-runtime'

const createPrimitive = (node) => (props) => jsx(node, { ...props })

export const Primitive = { div: createPrimitive('div'), input: createPrimitive('input') }

export const useId = () => `radix-${useReactId()}`
