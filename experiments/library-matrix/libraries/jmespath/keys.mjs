// Secondary JS control for Elm's stable sort. Preserve the original comparator
// and its index tie-breaker while moving evaluation and type checks to decoration.
import { createHash } from 'node:crypto'

export function precomputeKeys(source) {
  if (createHash('sha256').update(source).digest('hex') !== 'd4d7c7c417af3b1a540833047cb797e1dfa792cfc487ab537b5eb0123c05d395') {
    throw Error('Review the sort control against the installed jmespath facade')
  }
  const start = source.indexOf('        var requiredType =', source.indexOf('_functionSortBy: function'))
  const end = source.indexOf('          if (exprA > exprB)', start)
  if (start < 0 || end <= start) throw Error('Unexpected sort_by implementation')
  return source.slice(0, start) + `        var decorated = [];
        var requiredType;
        for (var i = 0; i < sortedArray.length; i++) {
          var key = interpreter.visit(exprefNode, sortedArray[i]);
          var type = this._getTypeName(key);
          if (i === 0) {
            if (type !== TYPE_NUMBER && type !== TYPE_STRING) throw new Error("TypeError");
            requiredType = type;
          } else if (type !== requiredType) {
            throw new Error("TypeError");
          }
          decorated.push([i, sortedArray[i], key]);
        }
        decorated.sort(function(a, b) {
          var exprA = a[2];
          var exprB = b[2];
` + source.slice(end)
}
