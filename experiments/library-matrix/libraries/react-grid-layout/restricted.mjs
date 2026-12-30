// The same package without cross-grid transfer, dropping from outside, touch gestures and the
// text-selection styles: the features the ports leave out. The layout core is the published one; the
// React layer is the published source with only those parts removed (MIT, see the package's LICENSE).
import {
  absoluteStrategy, aspectRatio, containerBounds, createScaledStrategy, defaultConstraints, getCompactor,
  gridBounds, minMaxSize, snapToGrid, transformStrategy,
} from '../../node_modules/react-grid-layout/dist/chunk-UACNJJSA.mjs'
import { GridLayout } from './restricted/grid-layout.mjs'
import { createRun } from './program.mjs'

export const run = createRun({
  GridLayout, absoluteStrategy, aspectRatio, containerBounds, createScaledStrategy, defaultConstraints, getCompactor,
  gridBounds, minMaxSize, snapToGrid, transformStrategy,
})
