// The published `zod`, limited to the exports the program uses. It installs its English messages,
// its generated object parsers and its memoizer for recursive schemas itself.
export {
  any, array, boolean, coerce, config, discriminatedUnion, email, endsWith, flattenError, gt, gte, includes, int, intersection,
  lazy, length, literal, looseObject, lt, lte, maxLength, minLength, multipleOf, never, nullable, number, object, optional, pipe,
  record, refine, regex, safeParse, startsWith, strictObject, string, superRefine, toLowerCase, transform, trim, tuple, undefined,
  union, unknown, url, uuid, null, enum, catch, _default,
} from 'zod'
// The factory behind `safeParse`, for restricted.mjs.
export { _safeParse } from 'zod/v4/core'
